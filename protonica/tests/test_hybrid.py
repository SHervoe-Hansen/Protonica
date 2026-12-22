"""
Tests for the hybrid explicit/implicit-solvent titration engine (protonica.hybrid).

The GB side is checked against AMBER itself: the ``tests/amber`` prmtops carry the mbondi2 radii
tleap assigns, and the cpin files every state's charges, so a GB solute built by Protonica from
the constant-pH XML must reproduce OpenMM's GB energy of the AMBER prmtop, state by state. The
move side is checked for what makes it the Amber scheme: an attempt never touches the explicit
Context, a rejection has nothing to undo, and an acceptance switches the charges and relaxes the
solvent with the solute held fixed.
"""
import math
import os

import numpy as np
import pytest
import openmm as mm
import openmm.app as app
from openmm import unit as u

from protonica.calibration import (CalibrationProtocol, build_solvated_model_compound,
                                   calibrate_site, hybrid_charging_free_energy)
from protonica.cphforcefield import CpHForceField
from protonica.cphsimulation import CpHSimulation
from protonica.hybrid import (GB_GROUP, NONBONDED_GROUP, GBSoluteModel, HybridGBMove,
                              HybridGBOptions, debyeKappa, resolveGBModel, selectGBSoluteAtoms)
from protonica.integrator import createCpHMDIntegrator
from protonica.moves import Proposal, Scheduler
from protonica.protonationbuilder import ProtonationBuilder, bindNonbondedExceptions
from protonica.tests._amber_inputs import AMBER_DIR, amber_input
from protonica.tests.test_charge_states import parse_cpin

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
XML = os.path.join(_ROOT, "protonica", "data", "amber10-constph.xml")
HDEF = os.path.join(_ROOT, "protonica", "data", "carboxylprotons.xml")

RESIDUES = ["AS4", "GL4", "CYS", "LYS", "TYR", "HIP"]
REFERENCE = mm.Platform.getPlatformByName("Reference")


def _vacuum_compound(res):
    """ACE-<res>-NME from the AMBER golden files, parameterized from the XML (no solvent)."""
    ff = CpHForceField(XML)
    builder = ProtonationBuilder(amber_input(res), ff, hydrodef_xml=HDEF)
    sites = builder.initializeTitrationSites([1], add_hydrogen=False, auto_fix_h=False,
                                             relax_hydrogens=False)
    topology = builder.getTopology()
    system = ff.createSystem(topology, nonbondedMethod=app.NoCutoff)
    nonbonded = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    bindNonbondedExceptions(nonbonded, topology, sites)
    return system, topology, builder.getPositions(), sites


def _cpinutil_radii(prmtop, gb_force, radius_nm):
    """Apply Amber cpinutil.py's ``change RADII :AS4,GL4,PRN@OD=,OE=,O1=,O2= 1.3`` to a GB force
    built from the raw tleap prmtop (ParmEd is not a test dependency): the intrinsic radius moves,
    the screening factor stays."""
    for atom in prmtop.topology.atoms():
        if atom.residue.name in ("AS4", "GL4", "PRN") and atom.name.startswith(
                ("OD", "OE", "O1", "O2")):
            params = list(gb_force.getParticleParameters(atom.index))
            if isinstance(gb_force, mm.GBSAOBCForce):          # (charge, radius, scale)
                gb_force.setParticleParameters(atom.index, params[0], radius_nm, params[2])
            else:                                               # (charge, or, sr): offset radii
                offset_radius = radius_nm - 0.009
                screen = params[2] / params[1]
                gb_force.setParticleParameters(
                    atom.index, [params[0], offset_radius, screen * offset_radius])


def _amber_gb_context(res, implicit, salt_M, carboxylate_radius_nm=None):
    """OpenMM's GB energy of the AMBER prmtop, the GB force alone in force group 1, with
    cpinutil.py's carboxylate radius applied when given."""
    prmtop = app.AmberPrmtopFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.parm7"))
    inpcrd = app.AmberInpcrdFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.rst7"))
    system = prmtop.createSystem(nonbondedMethod=app.NoCutoff, implicitSolvent=implicit,
                                 implicitSolventSaltConc=salt_M * u.molar,
                                 temperature=298.15 * u.kelvin, gbsaModel=None)
    gb_force = None
    for force in system.getForces():
        is_gb = isinstance(force, (mm.CustomGBForce, mm.GBSAOBCForce))
        force.setForceGroup(1 if is_gb else 0)      # SWIG proxies: compare by type, not identity
        if is_gb:
            gb_force = force
    if carboxylate_radius_nm is not None:
        _cpinutil_radii(prmtop, gb_force, carboxylate_radius_nm)
    context = mm.Context(system, mm.VerletIntegrator(1e-3), REFERENCE)
    context.setPositions(inpcrd.positions)
    return context, gb_force


def _set_amber_charges(context, gb_force, first_atom, charges):
    for j, charge in enumerate(charges):
        params = list(gb_force.getParticleParameters(first_atom + j))
        params[0] = charge
        if isinstance(gb_force, mm.GBSAOBCForce):
            gb_force.setParticleParameters(first_atom + j, *params)
        else:
            gb_force.setParticleParameters(first_atom + j, params)
    gb_force.updateParametersInContext(context)


# ---------------------------------------------------------------------------
# Options and helpers
# ---------------------------------------------------------------------------

def test_gb_model_names_resolve_case_insensitively():
    assert resolveGBModel("obc1") == "OBC1"
    assert resolveGBModel("gbn2") == "GBn2"
    with pytest.raises(ValueError):
        resolveGBModel("igb2")


def test_options_defaults_are_ambers_explicit_solvent_setup():
    opts = HybridGBOptions()
    assert opts.gb_model == "OBC1"                          # igb=2
    assert opts.salt_concentration_M == 0.1                 # saltcon=0.1
    assert opts.carboxylate_radius_nm == 0.13               # cpinutil.py -op
    assert (opts.solute_dielectric, opts.solvent_dielectric) == (1.0, 78.5)
    assert opts.reference_model == "hybrid_obc1"
    driver = opts.relaxationDriver()
    assert driver.n_segments == 1                           # one instantaneous segment
    assert driver.propagation_kernel.steps_per_segment == opts.relaxation_steps


@pytest.mark.parametrize("kwargs", [{"relaxation_steps": -1}, {"salt_concentration_M": -0.1},
                                    {"solvent_dielectric": 0.0}, {"gb_model": "PB"}])
def test_options_reject_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        HybridGBOptions(**kwargs)


def test_debye_kappa_matches_openmm_prmtop_convention():
    # AmberPrmtopFile: 50.33355 sqrt(I/(eps T)) per angstrom, x 0.73 ion exclusion, x 10 -> 1/nm.
    kappa = debyeKappa(0.15, 78.5, 300.0 * u.kelvin)
    assert kappa == pytest.approx(50.33355 * math.sqrt(0.15 / 78.5 / 300.0) * 7.3)
    assert debyeKappa(0.0, 78.5, 300.0 * u.kelvin) == 0.0


def test_solute_selection_strips_water_and_monatomic_ions():
    topology = app.Topology()
    chain = topology.addChain()
    ace = topology.addResidue("ACE", chain)
    c = topology.addAtom("C", app.element.carbon, ace)
    o = topology.addAtom("O", app.element.oxygen, ace)
    topology.addBond(c, o)
    wat = topology.addResidue("HOH", chain)
    for name, element in (("O", app.element.oxygen), ("H1", app.element.hydrogen),
                          ("H2", app.element.hydrogen)):
        topology.addAtom(name, element, wat)
    ion = topology.addResidue("NA", chain)
    topology.addAtom("NA", app.element.sodium, ion)
    assert selectGBSoluteAtoms(topology) == [0, 1]


# ---------------------------------------------------------------------------
# The GB solute against AMBER
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("res", RESIDUES)
@pytest.mark.parametrize("model,implicit", [("OBC1", app.OBC1), ("OBC2", app.OBC2)])
@pytest.mark.parametrize("salt_M", [0.0, 0.15])
@pytest.mark.parametrize("carboxylate_radius_nm", [0.13, None])
def test_gb_energy_matches_amber_prmtop_in_every_state(res, model, implicit, salt_M,
                                                       carboxylate_radius_nm):
    # The prmtop carries tleap's mbondi2 radii (the OBC standard set) and the cpin every state's
    # charges; with cpinutil.py's carboxylate radius applied (or not, for None), Protonica's solute,
    # built from the XML alone, must give the same GB energy.
    system, topology, positions, sites = _vacuum_compound(res)
    gb = GBSoluteModel(system, topology, sites,
                       HybridGBOptions(gb_model=model, salt_concentration_M=salt_M,
                                       carboxylate_radius_nm=carboxylate_radius_nm),
                       temperature=298.15 * u.kelvin, platform=REFERENCE)
    gb.setPositions(positions)
    amber_context, amber_gb = _amber_gb_context(res, implicit, salt_M, carboxylate_radius_nm)

    cpin = parse_cpin(os.path.join(AMBER_DIR, f"ACE-{res}-NME.cpin"))
    first = cpin["first_atom"] - 1
    names = [a.name for a in list(topology.atoms())[first:first + cpin["num_atoms"]]]
    for state_index, state in enumerate(sites[0].protonation_states):
        charges = {atom.name: atom.nonbonded_params.charge for atom in state.atoms}
        ours = np.array([charges[name] for name in names])
        matches = [k for k in range(cpin["num_states"])
                   if np.allclose(ours, cpin["charges"][k], atol=1e-6)]
        assert matches, f"{res} state {state_index} has no cpin counterpart"

        _set_amber_charges(amber_context, amber_gb, first, cpin["charges"][matches[0]])
        expected = amber_context.getState(getEnergy=True, groups={1}).getPotentialEnergy()
        gb.setStates([state_index])
        assert gb.energy(groups={GB_GROUP}) == pytest.approx(
            expected.value_in_unit(u.kilojoule_per_mole), abs=1e-3)


@pytest.mark.parametrize("res", RESIDUES)
def test_solute_nonbonded_energy_matches_explicit_parameters_in_every_state(res):
    # The GB solute's NonbondedForce (its own parameter offsets, exceptions remapped) must carry
    # exactly the Coulomb + LJ of the CpHSimulation it was built from, in every state.
    system, topology, positions, sites = _vacuum_compound(res)
    for force in system.getForces():
        force.setForceGroup(1 if isinstance(force, mm.NonbondedForce) else 0)
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE)
    sim.context.setPositions(positions)
    gb = GBSoluteModel(sim.system, topology, sites, HybridGBOptions(), platform=REFERENCE)
    gb.setPositions(positions)
    for state_index in range(len(sites[0].protonation_states)):
        sim.protonation.setStateVector([state_index])
        expected = sim.context.getState(getEnergy=True, groups={1}).getPotentialEnergy()
        gb.setStates([state_index])
        assert gb.energy(groups={NONBONDED_GROUP}) == pytest.approx(
            expected.value_in_unit(u.kilojoule_per_mole), abs=1e-6)


@pytest.mark.parametrize("res,changed", [("AS4", {"OD1", "OD2"}), ("GL4", {"OE1", "OE2"}),
                                         ("CYS", set()), ("HIP", set())])
def test_carboxylate_radius_applies_to_titratable_carboxylate_oxygens_only(res, changed):
    system, topology, _positions, sites = _vacuum_compound(res)
    standard = GBSoluteModel(system, topology, sites, HybridGBOptions(carboxylate_radius_nm=None),
                             platform=REFERENCE).radii_nm
    amber = GBSoluteModel(system, topology, sites, HybridGBOptions(),
                          platform=REFERENCE).radii_nm
    names = [atom.name for atom in topology.atoms()]
    residues = [atom.residue.name for atom in topology.atoms()]
    moved = {(residues[i], names[i]) for i in np.flatnonzero(standard != amber)}
    assert moved == {(res, name) for name in changed}
    assert all(amber[i] == pytest.approx(0.13) for i in np.flatnonzero(standard != amber))
    assert all(standard[i] == pytest.approx(0.15) for i in np.flatnonzero(standard != amber))


def test_switch_energy_is_the_state_difference_and_resyncs():
    system, topology, positions, sites = _vacuum_compound("AS4")
    gb = GBSoluteModel(system, topology, sites, HybridGBOptions(), platform=REFERENCE)
    gb.setPositions(positions)
    energies = []
    for state_index in range(len(sites[0].protonation_states)):
        gb.setStates([state_index])
        energies.append(gb.energy())
    delta = gb.switchEnergy(positions, None, [0], [(0, 3)])
    assert delta == pytest.approx(energies[3] - energies[0], abs=1e-9)
    assert gb.states == [3]                               # left in the after state ...
    assert gb.switchEnergy(positions, None, [2], [(0, 1)]) == pytest.approx(
        energies[1] - energies[2], abs=1e-9)              # ... and resynced by the next call


def test_titratable_atoms_must_be_in_the_solute():
    system, topology, _positions, sites = _vacuum_compound("AS4")
    for residue in topology.residues():
        if residue.name == "AS4":
            residue.name = "HOH"                          # would be stripped as water
    with pytest.raises(ValueError, match="not in the GB solute"):
        GBSoluteModel(system, topology, sites, HybridGBOptions(), platform=REFERENCE)


# ---------------------------------------------------------------------------
# Periodic imaging
# ---------------------------------------------------------------------------

def _two_molecule_solute():
    """ACE-AS4-NME and a copy of it, in a periodic box, parameterized from the XML."""
    ff = CpHForceField(XML)
    builder = ProtonationBuilder(amber_input("AS4"), ff, hydrodef_xml=HDEF)
    sites = builder.initializeTitrationSites([1], add_hydrogen=False, auto_fix_h=False,
                                             relax_hydrogens=False)
    modeller = app.Modeller(builder.getTopology(), builder.getPositions())
    shifted = [p + mm.Vec3(0.9, 0.0, 0.0) * u.nanometer for p in builder.getPositions()]
    modeller.add(builder.getTopology(), shifted)
    box = np.diag([3.0, 3.0, 3.0])
    modeller.topology.setPeriodicBoxVectors(box * u.nanometer)
    system = ff.createSystem(modeller.topology, nonbondedMethod=app.CutoffPeriodic,
                             nonbondedCutoff=1.2 * u.nanometer)
    nonbonded = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    bindNonbondedExceptions(nonbonded, modeller.topology, sites)
    positions = np.array(modeller.positions.value_in_unit(u.nanometer))
    return system, modeller.topology, positions, box, sites


def test_solute_split_across_the_box_is_reassembled():
    system, topology, positions, box, sites = _two_molecule_solute()
    gb = GBSoluteModel(system, topology, sites, HybridGBOptions(), platform=REFERENCE)
    gb.setPositions(positions, box)
    whole = gb.energy()

    n = positions.shape[0] // 2
    wrapped = positions.copy()
    wrapped[n:] += box[0]                                  # second molecule one image over
    wrapped[3] -= box[1]                                   # one atom of the first split off
    wrapped[n + 5] += 2 * box[2]                           # ... and one of the second
    gb.setPositions(wrapped, box)
    assert gb.energy() == pytest.approx(whole, abs=1e-6)


# ---------------------------------------------------------------------------
# The move, on a solvated model compound
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def solvated_hybrid():
    sim = build_solvated_model_compound(
        amber_input("AS4"), CpHForceField(XML), hydrodef_xml=HDEF,
        extra_forcefield_files=["tip3p.xml"], padding_nm=0.8, nonbonded_cutoff_nm=0.7,
        minimize_iterations=50, hybrid=HybridGBOptions(relaxation_steps=5),
        platform=REFERENCE,
    )
    return sim


def _snapshot(sim):
    state = sim.context.getState(getPositions=True, getVelocities=True)
    return (np.array(state.getPositions(asNumpy=True).value_in_unit(u.nanometer)),
            np.array(state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)))


def test_hybrid_simulation_wires_the_hybrid_move(solvated_hybrid):
    sim = solvated_hybrid
    move = sim.titration.move
    assert isinstance(move, HybridGBMove)
    assert move.relaxation is sim.titration.ncmc_move
    assert move.driver.n_segments == 1
    n_solute = len(move.gb_model.solute_atoms)
    assert 0 < n_solute < sim.system.getNumParticles()   # the water is stripped
    assert sim.titration.reference_model == "hybrid_obc1"


def test_hybrid_run_leaves_the_explicit_context_untouched(solvated_hybrid):
    sim = solvated_hybrid
    sim.protonation.setStateVector([0])
    before_x, before_v = _snapshot(sim)
    before_params = {name: sim.context.getParameter(name) for name in sim._lambdas.names()}

    work, cached = sim.titration.move.run(Proposal(sites=[0], old_states=[0], new_states=[2]))
    assert cached is None
    assert math.isfinite(work.value_in_unit(u.kilojoule_per_mole))

    after_x, after_v = _snapshot(sim)
    assert np.array_equal(before_x, after_x) and np.array_equal(before_v, after_v)
    assert {name: sim.context.getParameter(name) for name in sim._lambdas.names()} == before_params
    sim.titration.move.reject(cached)                     # nothing to undo
    assert np.array_equal(_snapshot(sim)[1], before_v)    # no momentum flip either


def test_hybrid_accept_switches_charges_and_relaxes_only_the_solvent(solvated_hybrid):
    sim = solvated_hybrid
    sim.protonation.setStateVector([0])
    before_x, _ = _snapshot(sim)
    proposal = Proposal(sites=[0], old_states=[0], new_states=[1])

    sim.titration.move.accept(proposal, None)
    sim.titration._applyProposal(proposal)

    after_x, _ = _snapshot(sim)
    frozen = sorted(sim.frozen_atoms)
    mobile = sorted(set(range(sim.system.getNumParticles())) - sim.frozen_atoms)
    assert np.array_equal(before_x[frozen], after_x[frozen])         # solute held fixed
    assert not np.allclose(before_x[mobile], after_x[mobile])        # solvent relaxed
    vertex = sim._lambdas.vertex(0, 1)
    assert {n: sim.context.getParameter(n) for n in vertex} == vertex  # charges switched
    assert sim.protonation.getStateVector() == [1]
    sim.protonation.setStateVector([0])


def test_hybrid_work_is_the_gb_energy_change(solvated_hybrid):
    sim = solvated_hybrid
    sim.protonation.setStateVector([0])
    gb = sim.titration.move.gb_model
    state = sim.context.getState(getPositions=True)
    gb.setPositions(state.getPositions(asNumpy=True), state.getPeriodicBoxVectors(asNumpy=True))
    gb.setStates([0])
    e0 = gb.energy()
    gb.setStates([4])
    e4 = gb.energy()
    work, _ = sim.titration.move.run(Proposal(sites=[0], old_states=[0], new_states=[4]))
    assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx(e4 - e0, abs=1e-9)
    # Protonating the carboxylate costs GB energy of the order of AMBER's AS4 reference
    # (STATENE 26.9 kcal/mol = 112.5 kJ/mol), which the reference energy then cancels.
    assert 60.0 < e4 - e0 < 180.0


@pytest.mark.stochastic
def test_hybrid_runCpHMD_follows_the_reference_energy(solvated_hybrid):
    # A reference energy far larger than the GB energy change drives the site to one side and
    # holds it there; SingleSiteMove may propose null stays, so sweep until it has moved.
    sim = solvated_hybrid
    site = sim.titrationSites[0]
    sim.setpH(4.0)
    # dG_ref enters as +nu*dG_ref, the correction that cancels the force field's own protonation
    # energy, so a large negative value favors protonation and a large positive one disfavors it.
    for dg_ref, protons in ((-1.0e4, 1), (1.0e4, 0)):
        sim.titration.gref_map["residues"]["AS4"] = {"default": dg_ref}
        sim.resetAcceptanceCounts()
        for _ in range(60):
            sim.runCpHMD(1, 1, record=False)
            if site.protonation_states[site.current_state].proton_count == protons:
                break
        assert site.protonation_states[site.current_state].proton_count == protons
        assert sim.titration.n_accepted >= 1
        sim.runCpHMD(10, 1, record=False)                 # and it stays there
        assert site.protonation_states[site.current_state].proton_count == protons
    sim.protonation.setStateVector([0])


def test_hybrid_calibration_estimator_runs(solvated_hybrid):
    sim = solvated_hybrid
    protocol = CalibrationProtocol(equilibration_steps=2, production_steps=6, sample_interval=2,
                                   n_bootstrap=5, seed=1)
    dg, std = hybrid_charging_free_energy(sim, 1, 0, protocol)
    # G(A-) - G(AH): deprotonating costs minus the GB protonation energy.
    assert -180.0 < dg < -60.0
    assert math.isfinite(std)
    assert sim.protonation.getStateVector() == [0]         # the site is put back

    result = calibrate_site(sim, CalibrationProtocol(equilibration_steps=0, production_steps=2,
                                                     sample_interval=2, n_bootstrap=0))
    assert set(result) == {"default"} and -180.0 < result["default"][0] < -60.0


def test_an_interrupt_while_an_accepted_move_is_carried_out_undoes_it(solvated_hybrid, monkeypatch):
    """The accepted move reaches the explicit system through a relaxation switch. An interrupt at
    its end leaves neither the new charges nor the relaxed solvent behind."""
    sim = solvated_hybrid
    sim.protonation.setStateVector([0])
    before_x, before_v = _snapshot(sim)
    monkeypatch.setattr(sim.titration, "_acceptMove", lambda *args, **kwargs: True)

    def interrupted(*args, **kwargs):
        # The relaxation has run: the Context holds the new charges and a solvent that moved.
        assert sim.protonation.getContextStateVector() == [1]
        assert not np.array_equal(_snapshot(sim)[0], before_x)
        raise KeyboardInterrupt

    monkeypatch.setattr(sim.titration.move.relaxation, "accept", interrupted)
    with pytest.raises(KeyboardInterrupt):
        sim.titration._run_proposal(Proposal(sites=[0], old_states=[0], new_states=[1]))
    after_x, after_v = _snapshot(sim)
    assert np.array_equal(after_x, before_x) and np.array_equal(after_v, before_v)
    assert sim.protonation.getStateVector() == sim.protonation.getContextStateVector() == [0]


def test_an_interrupt_after_an_accepted_move_was_carried_out_keeps_it(solvated_hybrid, monkeypatch):
    """Once the charges are switched and the solvent is relaxed, the move is decided. An interrupt
    in the bookkeeping that follows must not put the old state back on the relaxed solvent."""
    sim = solvated_hybrid
    sim.protonation.setStateVector([0])
    before_x, _ = _snapshot(sim)
    monkeypatch.setattr(sim.titration, "_acceptMove", lambda *args, **kwargs: True)
    apply, calls = sim.titration._applyProposal, []

    def interrupted(proposal):
        calls.append(proposal)
        if len(calls) == 1:
            raise KeyboardInterrupt
        apply(proposal)

    monkeypatch.setattr(sim.titration, "_applyProposal", interrupted)
    with pytest.raises(KeyboardInterrupt):
        sim.titration._run_proposal(Proposal(sites=[0], old_states=[0], new_states=[1]))
    assert sim.protonation.getStateVector() == sim.protonation.getContextStateVector() == [1]
    assert not np.array_equal(_snapshot(sim)[0], before_x)             # the relaxed solvent
    sim.protonation.setStateVector([0])


# ---------------------------------------------------------------------------
# Construction guards
# ---------------------------------------------------------------------------

def test_hybrid_rejects_switching_protocol_arguments():
    system, topology, _positions, sites = _vacuum_compound("AS4")
    with pytest.raises(ValueError, match="no switching protocol"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                      hybrid=HybridGBOptions(), perturbation_steps=10)


def test_hybrid_defaults_load_the_shipped_obc1_calibration():
    system, topology, _positions, sites = _vacuum_compound("CYS")       # no carboxylate radius
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        hybrid=HybridGBOptions())
    metadata = sim.titration.gref_map["metadata"]
    assert metadata["model"] == "hybrid_obc1"
    assert metadata["conditions"]["ionic_strength"] == pytest.approx(0.1)   # saltcon of the default
    assert set(sim.titration.gref_map["residues"]) == {"AS4", "GL4", "HIP", "LYS", "TYR", "CYS"}
    assert metadata["gb"]["carboxylate_radius_nm"] == pytest.approx(0.13)  # matches the default
    system, topology, _positions, sites = _vacuum_compound("AS4")      # so Asp titrates by default
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                  hybrid=HybridGBOptions())


def test_hybrid_without_calibrated_reference_energies_is_refused():
    system, topology, _positions, sites = _vacuum_compound("AS4")
    with pytest.raises(NotImplementedError, match="hybrid"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                      hybrid=HybridGBOptions(gb_model="OBC2"))         # no hybrid_obc2.json


def test_in_memory_reference_energies_replace_the_file():
    system, topology, _positions, sites = _vacuum_compound("AS4")
    table = {"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": 1.5}}}
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        reference_energies=table)
    assert sim.titration.gref_map["residues"]["AS4"]["default"] == 1.5
    table["residues"]["AS4"]["default"] = 9.9
    assert sim.titration.gref_map["residues"]["AS4"]["default"] == 1.5   # copied, not aliased


# ---------------------------------------------------------------------------
# The relaxation thermostat
# ---------------------------------------------------------------------------

def _mobile_temperature(sim):
    """Kinetic temperature of the atoms the freeze mask leaves mobile (rigid waters: 6 DOF each)."""
    state = sim.context.getState(getVelocities=True)
    v = state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    mobile = sorted(set(range(sim.system.getNumParticles())) - sim.frozen_atoms)
    masses = np.array([sim.system.getParticleMass(i).value_in_unit(u.dalton) for i in mobile])
    kinetic = 0.5 * np.sum(masses[:, None] * v[mobile] ** 2)                  # kJ/mol
    n_dof = 6 * len(mobile) // 3                                              # rigid TIP3P
    return 2.0 * kinetic / (n_dof * u.MOLAR_GAS_CONSTANT_R.value_in_unit(
        u.kilojoule_per_mole / u.kelvin))


@pytest.mark.parametrize("thermostat", [True, False])
def test_relaxation_propagator_is_langevin_only_when_asked(thermostat):
    system, topology, _positions, sites = _vacuum_compound("AS4")
    table = {"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": -120.0}}}
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        hybrid=HybridGBOptions(relaxation_thermostat=thermostat),
                        reference_energies=table)
    propagator = sim.compoundIntegrator.getIntegrator(1)
    names = {propagator.getGlobalVariableName(i) for i in range(propagator.getNumGlobalVariables())}
    assert ("ncmc_friction" in names) is thermostat
    if thermostat:
        assert propagator.getGlobalVariableByName("ncmc_friction") == pytest.approx(
            sim.compoundIntegrator.getIntegrator(0).getFriction().value_in_unit(u.picosecond ** -1))
    # The NCMC engine never gets one: its switch must stay deterministic.
    system, topology, _positions, sites = _vacuum_compound("AS4")
    ncmc = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE)
    propagator = ncmc.compoundIntegrator.getIntegrator(1)
    assert "ncmc_friction" not in {propagator.getGlobalVariableName(i)
                                   for i in range(propagator.getNumGlobalVariables())}


@pytest.mark.stochastic
def test_thermostatted_relaxation_brings_hot_solvent_to_temperature():
    # Strong friction so a short relaxation thermalizes: water started at 1000 K must come down
    # to ~298 K (velocity Verlet would keep it hot), and the solute must not move.
    sim = build_solvated_model_compound(
        amber_input("AS4"), CpHForceField(XML), hydrodef_xml=HDEF,
        extra_forcefield_files=["tip3p.xml"], padding_nm=0.8, nonbonded_cutoff_nm=0.7,
        minimize_iterations=50, friction=100.0 / u.picosecond,
        hybrid=HybridGBOptions(relaxation_steps=200), platform=REFERENCE,
    )
    sim.context.setVelocitiesToTemperature(1000.0 * u.kelvin)
    assert _mobile_temperature(sim) > 700.0
    before_x, before_v = _snapshot(sim)
    sim.titration.move.accept(Proposal(sites=[0], old_states=[0], new_states=[1]), None)
    after_x, after_v = _snapshot(sim)
    frozen = sorted(sim.frozen_atoms)
    assert np.array_equal(before_x[frozen], after_x[frozen])
    assert np.array_equal(before_v[frozen], after_v[frozen])       # frozen DOFs keep velocities
    assert 220.0 < _mobile_temperature(sim) < 380.0


def test_a_velocity_verlet_relaxation_hands_back_half_step_velocities():
    # relaxation_thermostat=False: the relaxation propagates with velocity Verlet, so the move starts it
    # from the synchronous velocity u + dt F/2m and the accepted move hands the end point back as
    # v - dt F/2m. A frozen atom outside every constraint keeps its synchronous velocity through the
    # relaxation, so it comes back as u0 + dt (F0 - F1)/2m, with the forces before and after.
    from protonica.ncmc import leapfrog_kick
    sim = build_solvated_model_compound(
        amber_input("AS4"), CpHForceField(XML), hydrodef_xml=HDEF,
        extra_forcefield_files=["tip3p.xml"], padding_nm=0.8, nonbonded_cutoff_nm=0.7,
        minimize_iterations=50, hybrid=HybridGBOptions(relaxation_steps=20, relaxation_thermostat=False),
        platform=REFERENCE,
    )
    sim.context.setVelocitiesToTemperature(300.0 * u.kelvin, 3)
    md = sim.compoundIntegrator.getIntegrator(0)
    def kick():
        return leapfrog_kick(sim.context, md.getStepSize(), groups=md.getIntegrationForceGroups())
    _, u0 = _snapshot(sim)
    k0 = kick()
    sim.titration.move.accept(Proposal(sites=[0], old_states=[0], new_states=[1]), None)
    _, u1 = _snapshot(sim)
    k1 = kick()
    constrained = {p for c in range(sim.system.getNumConstraints()) for p in sim.system.getConstraintParameters(c)[:2]}
    free = [i for i in sorted(sim.frozen_atoms) if i not in constrained]
    assert free and np.abs(k0[free] - k1[free]).max() > 1e-6           # the state change moved their forces
    assert np.allclose(u1[free], u0[free] + 0.5 * (k0[free] - k1[free]), rtol=0, atol=1e-10)


def test_hybrid_refuses_a_reference_file_calibrated_at_another_salt(tmp_path, monkeypatch):
    # The file name does not carry the GB salt, so the recorded ionic strength is checked.
    import json
    import protonica.titration as titration
    folder = tmp_path / "data" / "reference_energies" / "amber10_tip3p"
    folder.mkdir(parents=True)
    table = {"metadata": {"units": "kJ/mol", "conditions": {"ionic_strength": 0.0}},
             "residues": {"AS4": {"default": -120.0}}}
    (folder / "hybrid_obc1.json").write_text(json.dumps(table))
    real = os.path.join(_ROOT, "protonica", "data", "pKa.json")
    (tmp_path / "data" / "pKa.json").write_text(open(real).read())
    monkeypatch.setattr(titration, "__file__", str(tmp_path / "titration.py"))
    system, topology, _positions, sites = _vacuum_compound("AS4")
    with pytest.raises(ValueError, match="calibrated at a GB salt of 0.0 M"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                      hybrid=HybridGBOptions())
    system, topology, _positions, sites = _vacuum_compound("AS4")
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        hybrid=HybridGBOptions(salt_concentration_M=0.0,
                                               carboxylate_radius_nm=None))
    assert sim.titration.gref_map["residues"]["AS4"]["default"] == -120.0


@pytest.mark.parametrize("recorded,wanted,res,refused", [
    (None, 0.13, "AS4", True),        # a standard-radius file under Amber's radius
    (0.13, None, "GL4", True),
    (0.13, 0.13, "AS4", False),
    (None, None, "AS4", False),
    (None, 0.13, "CYS", False),       # no carboxylate titrates: the radius cannot matter
])
def test_hybrid_checks_the_carboxylate_radius_only_where_it_matters(tmp_path, monkeypatch,
                                                                    recorded, wanted, res, refused):
    import json
    import protonica.titration as titration
    folder = tmp_path / "data" / "reference_energies" / "amber10_tip3p"
    folder.mkdir(parents=True)
    metadata = {"units": "kJ/mol", "conditions": {"ionic_strength": 0.1}}
    if recorded is not None:
        metadata["gb"] = {"carboxylate_radius_nm": recorded}
    table = {"metadata": metadata, "residues": {r: {"default": 0.0} for r in ("AS4", "GL4", "CYS")}}
    (folder / "hybrid_obc1.json").write_text(json.dumps(table))
    real = os.path.join(_ROOT, "protonica", "data", "pKa.json")
    (tmp_path / "data" / "pKa.json").write_text(open(real).read())
    monkeypatch.setattr(titration, "__file__", str(tmp_path / "titration.py"))
    system, topology, _positions, sites = _vacuum_compound(res)
    build = lambda: CpHSimulation(topology, system, createCpHMDIntegrator(), sites,  # noqa: E731
                                  platform=REFERENCE,
                                  hybrid=HybridGBOptions(carboxylate_radius_nm=wanted))
    if refused:
        with pytest.raises(ValueError, match="carboxylate-oxygen GB radius"):
            build()
    else:
        build()


def test_hybrid_model_compound_titrates_with_the_shipped_reference_energies():
    # build_solvated_model_compound(hybrid=...) loads the shipped hybrid file like any simulation,
    # so a hybrid model compound runs out of the box (HIS: both channels must be there).
    sim = build_solvated_model_compound(
        amber_input("HIP"), CpHForceField(XML), hydrodef_xml=HDEF,
        extra_forcefield_files=["tip3p.xml"], padding_nm=0.8, nonbonded_cutoff_nm=0.7,
        minimize_iterations=20, hybrid=HybridGBOptions(relaxation_steps=2), platform=REFERENCE,
    )
    assert sim.titration.gref_map["metadata"]["model"] == "hybrid_obc1"
    assert set(sim.titration.gref_map["residues"]["HIP"]) == {"HD1", "HE2"}
    sim.setpH(6.4)
    sim.runCpHMD(3, 2, record=False)

"""
Tests of protonation states that switch more than their charges: the per-state atom types and
bonded terms of protonica.titration_data, their derivation by CpHForceField from a titration
XML loaded next to a plain force field, and protonica.stateterms, which carries the terms that
differ between states along the lambda globals. Amber ff19SB with ff19SB_titration.xml is the
worked example (histidine, lysine, cysteine).

Pinned here:
- the shipped force field has no state-dependent terms and the machinery leaves its systems alone,
- the ff19SB states are derived from the templates (types, dummies, net charges, which terms differ),
- every vertex of a site reproduces the plain ff19SB energy of that state's template at the same
  coordinates up to the constant terms of the dummy protons, in vacuum and in water under PME with
  constrained hydrogens, and for two lysines next to each other in every combination of states,
- the CMAP blend reproduces OpenMM's CMAPTorsionForce,
- the energy is continuous along a switch and the forces are its gradient, the work of an
  instantaneous switch is the energy jump and a symmetric switch an involution,
- bookkeeping stays consistent through accepted, rejected and pre-screen-stopped moves,
- the hybrid engine refuses such states before the System is touched,
- a titration file whose states keep their types stays a charge-only definition.
"""
import itertools
import math
import os
import random

import numpy as np
import pytest
import openmm as mm
from openmm import app
from openmm import unit as u

from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.moves import Proposal, Scheduler
from protonica.offsets import ProtonationLambdas
from protonica.protonationbuilder import ProtonationBuilder, bindNonbondedExceptions
from protonica.stateterms import attachStateDependentTerms
from protonica.titration_data import TitrationSite, has_state_dependent_terms, state_dependent_terms

REFERENCE = mm.Platform.getPlatformByName("Reference")
FF19SB = "amber19/protein.ff19SB.xml"
TITRATION_XML = os.path.join(str(DATA_DIR), "ff19SB_titration.xml")
CONSTPH_XML = os.path.join(str(DATA_DIR), "amber10-constph.xml")
PDB_OF = {"HIP": "HIS", "LYS": "LYS", "CYS": "CYS"}
TEMPLATES = {"HIP": [("HIP", 2), ("HID", 1), ("HIE", 1)], "LYS": [("LYS", 3), ("LYN", 2)], "CYS": [("CYS", 1), ("CYM", 0)]}
DUMMIES = {"HIP": [(), ("HE2",), ("HD1",)], "LYS": [(), ("HZ1",)], "CYS": [(), ("HG",)]}
SYSTEM_KWARGS = dict(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False, removeCMMotion=False)


@pytest.fixture(scope="module")
def ff():
    return CpHForceField(FF19SB, TITRATION_XML)


@pytest.fixture(scope="module")
def plain():
    return app.ForceField(FF19SB)


def _gref(kind):
    return {"metadata": {"units": "kJ/mol"}, "residues": {kind: {"default": 0.0}}}


def _build(ff, kind, source=None, indices=(1,), add_hydrogen=True, **kwargs):
    """The builder path on a shipped PDB (or a given structure): topology, positions, system, sites."""
    if source is None:
        source = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", f"ACE-{PDB_OF[kind]}-NME.pdb"))
    builder = ProtonationBuilder(source, ff)
    sites = builder.initializeTitrationSites(list(indices), add_hydrogen=add_hydrogen, auto_fix_h=False,
                                             relax_hydrogens=False, verbose=False)
    topology, positions = builder.getTopology(), builder.getPositions()
    system = ff.createSystem(topology, **(kwargs or SYSTEM_KWARGS))
    return topology, positions, system, sites


def _energy(system, positions, groups=None):
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    ctx.setPositions(positions)
    kwargs = {} if groups is None else {"groups": groups}
    e = ctx.getState(getEnergy=True, **kwargs).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    del ctx
    return e


def _bound_context(system, topology, sites):
    """The Context as CpHSimulation builds it: terms attached, exceptions bound, offsets registered."""
    replaced = attachStateDependentTerms(system, topology, sites)
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    bindNonbondedExceptions(nb, topology, sites)
    lambdas = ProtonationLambdas(sites)
    lambdas.register(nb)
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    lambdas.set_state_vector(ctx, [s.current_state for s in sites])
    return ctx, lambdas, replaced


def _plain_template_system(plain, topology, positions, residue_index, template, dummies, **kwargs):
    """The plain ff19SB system of one state's template: the dummies deleted and the residue renamed."""
    modeller = app.Modeller(topology, positions)
    residue = list(modeller.topology.residues())[residue_index]
    modeller.delete([a for a in residue.atoms() if a.name in dummies])
    list(modeller.topology.residues())[residue_index].name = template
    system = plain.createSystem(modeller.topology, **(kwargs or SYSTEM_KWARGS))
    return system, modeller.positions, modeller.topology


def _dummy_terms_energy(union_system, dummy_indices, positions):
    """Energy of the bonded terms of the untouched system that involve a dummy proton (a constant)."""
    sub = mm.System()
    for i in range(union_system.getNumParticles()):
        sub.addParticle(1.0)
    for force in union_system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            f = mm.HarmonicBondForce()
            for b in range(force.getNumBonds()):
                p = force.getBondParameters(b)
                if p[0] in dummy_indices or p[1] in dummy_indices:
                    f.addBond(*p)
            sub.addForce(f)
        elif isinstance(force, mm.HarmonicAngleForce):
            f = mm.HarmonicAngleForce()
            for a in range(force.getNumAngles()):
                p = force.getAngleParameters(a)
                if any(i in dummy_indices for i in p[:3]):
                    f.addAngle(*p)
            sub.addForce(f)
        elif isinstance(force, mm.PeriodicTorsionForce):
            f = mm.PeriodicTorsionForce()
            for t in range(force.getNumTorsions()):
                p = force.getTorsionParameters(t)
                if any(i in dummy_indices for i in p[:4]):
                    f.addTorsion(*p)
            sub.addForce(f)
    return _energy(sub, positions)


def _simulation(ff, kind, **kwargs):
    topology, positions, system, sites = _build(ff, kind)
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                        scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref(kind), **kwargs)
    sim.context.setPositions(positions)
    return sim, sites, positions


# ---------------------------------------------------------------------------
# The shipped force field is untouched
# ---------------------------------------------------------------------------

def test_shipped_force_field_has_charge_only_states_and_gets_no_custom_forces():
    constph = CpHForceField(CONSTPH_XML)
    for kind in ("HIP", "LYS", "AS4", "CYS", "TYR", "GL4"):
        states = constph.getResidueStates(kind)
        assert not constph.statesChangeAtomTypes(kind)
        assert all(not s.bonds and not s.angles and not s.torsions and s.cmap is None for s in states)
        assert not has_state_dependent_terms([TitrationSite(0, kind, states)])
    pdb = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", "ACE-ASP-NME.pdb"))
    builder = ProtonationBuilder(pdb, constph)
    sites = builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=True, relax_hydrogens=False,
                                             verbose=False)
    topology, positions = builder.getTopology(), builder.getPositions()
    system = constph.createSystem(topology, **SYSTEM_KWARGS)
    n_forces = system.getNumForces()
    replaced = attachStateDependentTerms(system, topology, sites)
    assert replaced.isEmpty() and system.getNumForces() == n_forces
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                  scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref("AS4"))
    assert system.getNumForces() == n_forces


# ---------------------------------------------------------------------------
# States derived from the ff19SB templates
# ---------------------------------------------------------------------------

EXPECTED_COUNTS = {"HIP": (5, 2, 14, False), "LYS": (0, 0, 0, False), "CYS": (0, 0, 2, True)}


@pytest.mark.parametrize("kind", ["HIP", "LYS", "CYS"])
def test_ff19sb_states_are_derived_from_the_templates(ff, plain, kind):
    states = ff.getResidueStates(kind)
    assert ff.statesChangeAtomTypes(kind)
    assert [s.proton_count for s in states] == [n for _, n in TEMPLATES[kind]]
    for s, (template, _), dummies in zip(states, TEMPLATES[kind], DUMMIES[kind]):
        plain_template = plain._templates[template]
        plain_atoms = {a.name: a for a in plain_template.atoms}
        net = sum(a.nonbonded_params.charge for a in s.atoms)
        assert net == pytest.approx(sum(float(a.parameters["charge"]) for a in plain_template.atoms), abs=1e-6)
        for atom in s.atoms:
            if atom.name in dummies:
                assert atom.nonbonded_params.charge == 0.0 and atom.nonbonded_params.epsilon == 0.0
                assert atom.name not in plain_atoms
            else:
                assert atom.atom_type == plain_atoms[atom.name].type
                assert atom.nonbonded_params.charge == pytest.approx(float(plain_atoms[atom.name].parameters["charge"]))
        assert s.bonds and s.angles and s.torsions and s.cmap is not None and s.cmap.size == 24
    keys = state_dependent_terms(TitrationSite(0, kind, states))
    n_bonds, n_angles, n_torsions, cmap_differs = EXPECTED_COUNTS[kind]
    assert (len(keys["bonds"]), len(keys["angles"]), len(keys["torsions"]), bool(keys["cmap"])) == \
        (n_bonds, n_angles, n_torsions, cmap_differs)
    # the dummies' own terms are the protonated template's in every state
    for s, dummies in zip(states, DUMMIES[kind]):
        for name in dummies:
            own = [t for t in s.bonds if name in t.atoms]
            assert own and own == [t for t in states[0].bonds if name in t.atoms]


def test_states_whose_types_do_not_change_stay_charge_only(tmp_path):
    # the same file with HIP's types in every state: a charge-only definition, no derivation
    import xml.etree.ElementTree as ET
    tree = ET.parse(TITRATION_XML)
    for residue in tree.getroot().iter("Residue"):
        types = {a.get("name"): a.get("type") for a in residue.findall("Atom")}
        for state in residue.find("Protons").findall("State"):
            for atom in state.findall("Atom"):
                atom.set("type", types[atom.get("name")])
    path = tmp_path / "charge_only.xml"
    tree.write(path)
    ff2 = CpHForceField(FF19SB, str(path))
    for kind in ("HIP", "LYS", "CYS"):
        assert not ff2.statesChangeAtomTypes(kind)
        states = ff2.getResidueStates(kind)
        assert all(not s.bonds and s.cmap is None for s in states)
        assert [s.proton_count for s in states] == [n for _, n in TEMPLATES[kind]]


# ---------------------------------------------------------------------------
# The alchemical system reproduces each template at its vertex
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["HIP", "LYS", "CYS"])
def test_vertices_reproduce_the_plain_ff19sb_templates(ff, plain, kind):
    topology, positions, system, sites = _build(ff, kind)
    union_system = ff.createSystem(topology, **SYSTEM_KWARGS)
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    site = sites[0]
    residue = list(topology.residues())[site.residue_index]
    index_of = {a.name: a.index for a in residue.atoms()}
    assert bool(replaced.forces[0]) == (kind != "LYS")
    for s, ((template, _), dummies) in enumerate(zip(TEMPLATES[kind], DUMMIES[kind])):
        lambdas.set_state(ctx, 0, s)
        e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        plain_system, plain_positions, _ = _plain_template_system(plain, topology, positions, site.residue_index,
                                                                  template, dummies)
        e_plain = _energy(plain_system, plain_positions)
        dummy_indices = {index_of[n] for n in dummies}
        e_dummy = _dummy_terms_energy(union_system, dummy_indices, positions) if dummy_indices else 0.0
        assert e_alch == pytest.approx(e_plain + e_dummy, abs=1e-6), (kind, template, e_alch, e_plain, e_dummy)


def test_cysteine_cmap_blend_matches_openmm_cmap_torsion_force(ff):
    topology, positions, system, sites = _build(ff, "CYS")
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    cmap_custom = next(f for f in replaced.forces[0] if isinstance(f, mm.CustomCompoundBondForce))
    cmap_custom.setForceGroup(9)
    ctx.reinitialize(preserveState=False)
    p1, p2, p3, p4, p5 = cmap_custom.getBondParameters(0)[0]
    states = sites[0].protonation_states
    rng = np.random.RandomState(3)
    base = np.array(positions.value_in_unit(u.nanometer))
    for s, state in enumerate(states):
        ref_system = mm.System()
        for _ in range(system.getNumParticles()):
            ref_system.addParticle(1.0)
        ref_force = mm.CMAPTorsionForce()
        ref_force.addMap(state.cmap.size, list(state.cmap.energies))
        ref_force.addTorsion(0, p1, p2, p3, p4, p2, p3, p4, p5)
        ref_system.addForce(ref_force)
        lambdas.set_state(ctx, 0, s)
        for trial in range(10):
            x = base + rng.normal(scale=0.03 if trial else 0.0, size=base.shape)
            ctx.setPositions(x * u.nanometer)
            e_custom = ctx.getState(getEnergy=True, groups={9}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            assert e_custom == pytest.approx(_energy(ref_system, x * u.nanometer), abs=1e-6)
    # mid-switch the blend is the blended map, forces included
    blended = [0.5 * (a + b) for a, b in zip(states[0].cmap.energies, states[1].cmap.energies)]
    ref_system = mm.System()
    for _ in range(system.getNumParticles()):
        ref_system.addParticle(1.0)
    ref_force = mm.CMAPTorsionForce()
    ref_force.addMap(states[0].cmap.size, blended)
    ref_force.addTorsion(0, p1, p2, p3, p4, p2, p3, p4, p5)
    ref_system.addForce(ref_force)
    for name, value in lambdas.interpolated(0, 0, 1, 0.5).items():
        ctx.setParameter(name, value)
    ref_ctx = mm.Context(ref_system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    for trial in range(5):
        x = base + rng.normal(scale=0.03, size=base.shape)
        ctx.setPositions(x * u.nanometer)
        ref_ctx.setPositions(x * u.nanometer)
        state_c = ctx.getState(getEnergy=True, getForces=True, groups={9})
        state_r = ref_ctx.getState(getEnergy=True, getForces=True)
        assert state_c.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) == pytest.approx(
            state_r.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), abs=1e-6)
        fc = state_c.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        fr = state_r.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        assert np.abs(fc - fr).max() < 1e-6


def test_energy_is_continuous_and_forces_are_its_gradient(ff):
    topology, positions, system, sites = _build(ff, "HIP")
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    x = np.array(positions.value_in_unit(u.nanometer))
    ctx.setPositions(x * u.nanometer)
    for from_state, to_state in ((0, 1), (1, 2)):                      # HIP -> HID, and the tautomer edge
        energies = []
        for lam in np.linspace(0.0, 1.0, 11):
            for name, value in lambdas.interpolated(0, from_state, to_state, lam).items():
                ctx.setParameter(name, value)
            energies.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        lambdas.set_state(ctx, 0, from_state)
        e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        lambdas.set_state(ctx, 0, to_state)
        e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        assert energies[0] == e0 and energies[-1] == e1 and np.all(np.isfinite(energies))
        assert np.abs(np.diff(energies)).max() < 0.5 * abs(e1 - e0) + 1.0
        for name, value in lambdas.interpolated(0, from_state, to_state, 0.5).items():
            ctx.setParameter(name, value)
        forces = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        h = 1e-5
        for atom in list(topology.residues())[1].atoms():
            i = atom.index
            for d in range(3):
                xp, xm = x.copy(), x.copy()
                xp[i, d] += h
                xm[i, d] -= h
                ctx.setPositions(xp * u.nanometer)
                ep = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                ctx.setPositions(xm * u.nanometer)
                em = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                numeric = -(ep - em) / (2 * h)
                assert forces[i, d] == pytest.approx(numeric, abs=0.05 + 1e-4 * abs(numeric)), (atom.name, d)
        ctx.setPositions(x * u.nanometer)


def test_adjacent_lysines_reproduce_every_combination(ff, plain):
    # two titratable residues next to each other: the backbone charges of both change, so the
    # shared 1-4 pairs carry a charge product that depends on both states
    topology = app.Topology()
    chain = topology.addChain("A")
    previous = None
    for name in ("ACE", "LYS", "LYS", "NME"):
        template = plain._templates[name]
        residue = topology.addResidue(name, chain)
        atoms = [topology.addAtom(a.name, plain._atomTypes[a.type].element, residue) for a in template.atoms]
        for i, j in template.bonds:
            topology.addBond(atoms[i], atoms[j])
        by_name = {a.name: a for a in atoms}
        if previous is not None:
            topology.addBond(previous["C"], by_name["N"])
        previous = by_name
    # coordinates: a random start minimized on the plain system
    seed_system = plain.createSystem(topology, **SYSTEM_KWARGS)
    rng = np.random.RandomState(0)
    n = topology.getNumAtoms()
    start = rng.uniform(-0.5, 0.5, size=(n, 3)) + np.arange(n)[:, None] * np.array([0.04, 0.0, 0.0])
    ctx0 = mm.Context(seed_system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    ctx0.setPositions(start * u.nanometer)
    mm.LocalEnergyMinimizer.minimize(ctx0, 1.0, 5000)
    positions = ctx0.getState(getPositions=True).getPositions(asNumpy=True)
    del ctx0
    source = app.Modeller(topology, positions)
    topology, positions, system, sites = _build(ff, "LYS", source=source, indices=(1, 2), add_hydrogen=False)
    union_system = ff.createSystem(topology, **SYSTEM_KWARGS)
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    assert len(replaced.cross_site_forces) == 1 and len(replaced.cross_site[(0, 1)]) == 10
    residues = list(topology.residues())
    index_of = {(r.index, a.name): a.index for r in residues for a in r.atoms()}
    for sa, sb in itertools.product(range(2), range(2)):
        lambdas.set_state(ctx, 0, sa)
        lambdas.set_state(ctx, 1, sb)
        e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        modeller = app.Modeller(topology, positions)
        res = list(modeller.topology.residues())
        modeller.delete([a for a in res[1].atoms() if a.name in DUMMIES["LYS"][sa]]
                        + [a for a in res[2].atoms() if a.name in DUMMIES["LYS"][sb]])
        res = list(modeller.topology.residues())
        res[1].name, res[2].name = TEMPLATES["LYS"][sa][0], TEMPLATES["LYS"][sb][0]
        e_plain = _energy(plain.createSystem(modeller.topology, **SYSTEM_KWARGS), modeller.positions)
        dummies = {index_of[(1, nm)] for nm in DUMMIES["LYS"][sa]} | {index_of[(2, nm)] for nm in DUMMIES["LYS"][sb]}
        e_dummy = _dummy_terms_energy(union_system, dummies, positions) if dummies else 0.0
        assert e_alch == pytest.approx(e_plain + e_dummy, abs=1e-3), (sa, sb, e_alch, e_plain, e_dummy)


def test_solvated_pme_vertices_match_the_templates(plain):
    ff_water = CpHForceField(FF19SB, "amber14/tip3p.xml", TITRATION_XML)
    plain_water = app.ForceField(FF19SB, "amber14/tip3p.xml")
    pdb = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", "ACE-HIS-NME.pdb"))
    builder = ProtonationBuilder(pdb, ff_water)
    sites = builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=False, relax_hydrogens=False, verbose=False)
    modeller = app.Modeller(builder.getTopology(), builder.getPositions())
    modeller.addSolvent(ff_water, model="tip3p", padding=0.7 * u.nanometer)
    kwargs = dict(nonbondedMethod=app.PME, nonbondedCutoff=0.8 * u.nanometer, constraints=app.HBonds, rigidWater=True)
    topology, positions = modeller.topology, modeller.positions
    system = ff_water.createSystem(topology, **kwargs)
    union_system = ff_water.createSystem(topology, **kwargs)
    platform = mm.Platform.getPlatformByName("CPU")
    replaced = attachStateDependentTerms(system, topology, sites)
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    bindNonbondedExceptions(nb, topology, sites)
    lambdas = ProtonationLambdas(sites)
    lambdas.register(nb)
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), platform)
    ctx.setPositions(positions)
    residue = list(topology.residues())[sites[0].residue_index]
    index_of = {a.name: a.index for a in residue.atoms()}

    def plain_energy(template, dummies, use_dispersion):
        plain_mod = app.Modeller(topology, positions)
        plain_res = list(plain_mod.topology.residues())[sites[0].residue_index]
        plain_mod.delete([a for a in plain_res.atoms() if a.name in dummies])
        list(plain_mod.topology.residues())[sites[0].residue_index].name = template
        sys_ = plain_water.createSystem(plain_mod.topology, **kwargs)
        next(f for f in sys_.getForces() if isinstance(f, mm.NonbondedForce)).setUseDispersionCorrection(use_dispersion)
        c = mm.Context(sys_, mm.VerletIntegrator(1.0 * u.femtosecond), platform)
        c.setPositions(plain_mod.positions)
        e = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        del c
        return e
    # OpenMM evaluates the dispersion correction once for the initial state (the protonated
    # template) and keeps it along a switch
    dispersion = {t: plain_energy(t, d, True) - plain_energy(t, d, False)
                  for (t, _), d in zip(TEMPLATES["HIP"], DUMMIES["HIP"])}
    initial = TEMPLATES["HIP"][sites[0].current_state][0]
    for s, ((template, _), dummies) in enumerate(zip(TEMPLATES["HIP"], DUMMIES["HIP"])):
        lambdas.set_state(ctx, 0, s)
        e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        e_plain = plain_energy(template, dummies, True)
        dummy_indices = {index_of[n] for n in dummies}
        e_dummy = _dummy_terms_energy(union_system, dummy_indices, positions) if dummy_indices else 0.0
        expected = e_plain + e_dummy + dispersion[initial] - dispersion[template]
        assert e_alch == pytest.approx(expected, abs=1e-3), (template, e_alch, expected)


# ---------------------------------------------------------------------------
# The switch of CpHSimulation with the extra forces, and the bookkeeping
# ---------------------------------------------------------------------------

def test_instantaneous_switch_work_is_the_energy_jump(ff):
    sim, sites, positions = _simulation(ff, "HIP", perturbation_steps=1, propagation_steps=0)
    ctx = sim.context
    energies = []
    for s in range(3):
        sim._lambdas.set_state(ctx, 0, s)
        energies.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    sim._lambdas.set_state(ctx, 0, 0)
    for target in (1, 2):
        work, cached = sim.titration.move.run(Proposal(sites=[0], old_states=[0], new_states=[target]))
        assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx(energies[target] - energies[0], abs=1e-6)
        sim.titration.move.reject(cached)
        sim._lambdas.set_state(ctx, 0, 0)


def test_symmetric_switch_is_an_involution_with_a_cmap_change(ff):
    sim, sites, positions = _simulation(ff, "CYS", perturbation_steps=4, propagation_steps=4)
    ctx = sim.context
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    x0 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    v0 = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    w_f, _ = sim.titration.move.run(Proposal(sites=[0], old_states=[0], new_states=[1]))
    v_end = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    ctx.setVelocities((-v_end) * u.nanometer / u.picosecond)
    w_b, _ = sim.titration.move.run(Proposal(sites=[0], old_states=[1], new_states=[0]))
    x2 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    v2 = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    assert np.abs(x2 - x0).max() < 1e-9 and np.abs(v2 + v0).max() < 1e-7
    assert (w_f + w_b).value_in_unit(u.kilojoule_per_mole) == pytest.approx(0.0, abs=1e-6)


def _assert_consistent(sim):
    lambdas = sim._lambdas
    sites = sim.titration.titration_data.titration_sites
    vector = sim.protonation.getStateVector()
    assert vector == [s.current_state for s in sites]
    for site_index, state in enumerate(vector):
        for name, value in lambdas.vertex(site_index, state).items():
            assert sim.context.getParameter(name) == value
    e = sim.context.getState(getEnergy=True).getPotentialEnergy()
    lambdas.set_state_vector(sim.context, vector)
    assert sim.context.getState(getEnergy=True).getPotentialEnergy() == e


@pytest.mark.parametrize("kind, prescreen", [("HIP", False), ("CYS", False), ("LYS", True)])
def test_bookkeeping_stays_consistent_through_the_moves(ff, kind, prescreen):
    from protonica.prescreen import InherentPKaPrescreen
    random.seed(20261218)
    sim, sites, positions = _simulation(ff, kind, perturbation_steps=1, propagation_steps=0,
                                        prescreen=InherentPKaPrescreen(leniency_kT=0.5) if prescreen else None)
    ctx = sim.context
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 2)
    _assert_consistent(sim)
    outcomes = set()
    for ph in (2.0, 7.0, 12.0):
        sim.setpH(ph)
        for _ in range(40):
            before = sim.protonation.getStateVector()
            attempts, accepted, switches = sim.titration.n_attempts, sim.titration.n_accepted, sim.titration.n_switches
            sim.runCpHMD(1, 2, record=False)
            after = sim.protonation.getStateVector()
            _assert_consistent(sim)
            if sim.titration.n_attempts > attempts:
                if sim.titration.n_accepted > accepted:
                    outcomes.add("accepted"); assert after != before
                elif sim.titration.n_switches > switches:
                    outcomes.add("rejected"); assert after == before
                else:
                    outcomes.add("stopped"); assert after == before
            else:
                assert after == before
    assert sim.titration.n_attempts > 0
    assert ("stopped" if prescreen else "rejected") in outcomes, outcomes


def test_the_hybrid_engine_refuses_these_states_before_touching_the_system(ff):
    from protonica.hybrid import HybridGBOptions
    topology, positions, system, sites = _build(ff, "HIP")
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    n_forces = system.getNumForces()
    with pytest.raises(NotImplementedError, match="hybrid engine"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE, hybrid=HybridGBOptions(),
                      reference_energies=_gref("HIP"))
    assert nb.getNumGlobalParameters() == 0 and system.getNumForces() == n_forces
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                  scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref("HIP"))


def test_the_builder_names_the_sites_for_the_pka_table(ff):
    topology, positions, system, sites = _build(ff, "HIP")
    assert sites[0].residue_name == "HIP" and list(topology.residues())[1].name == "HIP"
    assert {a.name for a in list(topology.residues())[1].atoms()} >= {"HD1", "HE2"}
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                        scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref("HIP"))
    site = sim.titration.titration_data.titration_sites[0]
    assert sorted(site.getTitratableHydrogens()) == ["HD1", "HE2"]
    assert len({s.macrostate for s in site.protonation_states}) == 3


# ---------------------------------------------------------------------------
# Two kinds next to each other, idempotency, constraints, reference energies
# ---------------------------------------------------------------------------

def _chain_from_templates(plain, names):
    topology = app.Topology()
    chain = topology.addChain("A")
    previous = None
    for name in names:
        template = plain._templates[name]
        residue = topology.addResidue(name, chain)
        atoms = [topology.addAtom(a.name, plain._atomTypes[a.type].element, residue) for a in template.atoms]
        for i, j in template.bonds:
            topology.addBond(atoms[i], atoms[j])
        by_name = {a.name: a for a in atoms}
        if previous is not None:
            topology.addBond(previous["C"], by_name["N"])
        previous = by_name
    system = plain.createSystem(topology, **SYSTEM_KWARGS)
    rng = np.random.RandomState(0)
    n = topology.getNumAtoms()
    start = rng.uniform(-0.5, 0.5, size=(n, 3)) + np.arange(n)[:, None] * np.array([0.04, 0.0, 0.0])
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    ctx.setPositions(start * u.nanometer)
    mm.LocalEnergyMinimizer.minimize(ctx, 1.0, 5000)
    positions = ctx.getState(getPositions=True).getPositions(asNumpy=True)
    del ctx
    return topology, positions


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_histidine_next_to_cysteine_reproduces_every_combination(ff, plain, order):
    # a three-state site next to a two-state one; the cysteine's N and H keep their charges, so
    # four of the shared pairs depend on both states
    topology, positions = _chain_from_templates(plain, ["ACE", "HIP", "CYS", "NME"])
    topology, positions, system, sites = _build(ff, "HIP", source=app.Modeller(topology, positions),
                                                indices=order, add_hydrogen=False)
    union_system = ff.createSystem(topology, **SYSTEM_KWARGS)
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    assert len(replaced.cross_site_forces) == 1 and len(replaced.cross_site[(0, 1)]) == 4
    hip, cys = (0, 1) if order == (1, 2) else (1, 0)
    index_of = {(r.index, a.name): a.index for r in topology.residues() for a in r.atoms()}
    for sh, sc in itertools.product(range(3), range(2)):
        lambdas.set_state(ctx, hip, sh)
        lambdas.set_state(ctx, cys, sc)
        e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        modeller = app.Modeller(topology, positions)
        res = list(modeller.topology.residues())
        modeller.delete([a for a in res[1].atoms() if a.name in DUMMIES["HIP"][sh]]
                        + [a for a in res[2].atoms() if a.name in DUMMIES["CYS"][sc]])
        res = list(modeller.topology.residues())
        res[1].name, res[2].name = TEMPLATES["HIP"][sh][0], TEMPLATES["CYS"][sc][0]
        e_plain = _energy(plain.createSystem(modeller.topology, **SYSTEM_KWARGS), modeller.positions)
        dummies = {index_of[(1, n)] for n in DUMMIES["HIP"][sh]} | {index_of[(2, n)] for n in DUMMIES["CYS"][sc]}
        e_dummy = _dummy_terms_energy(union_system, dummies, positions) if dummies else 0.0
        assert e_alch == pytest.approx(e_plain + e_dummy, abs=1e-6), (order, sh, sc, e_alch, e_plain, e_dummy)


def test_attaching_twice_is_refused(ff):
    topology, positions, system, sites = _build(ff, "HIP")
    attachStateDependentTerms(system, topology, sites)
    with pytest.raises(RuntimeError, match="already run"):
        attachStateDependentTerms(system, topology, sites)
    with pytest.raises(RuntimeError, match="already run"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                      scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref("HIP"))


def test_a_constrained_state_dependent_bond_is_refused(ff):
    topology, positions, system, sites = _build(ff, "HIP", nonbondedMethod=app.NoCutoff,
                                                constraints=app.AllBonds, rigidWater=False, removeCMMotion=False)
    with pytest.raises(ValueError, match="constrained"):
        attachStateDependentTerms(system, topology, sites)


def test_reference_energies_are_required_for_these_states(ff):
    topology, positions, system, sites = _build(ff, "HIP")
    with pytest.raises(ValueError, match="reference_energies"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                      scheduler=Scheduler(pair_probability=0.0))

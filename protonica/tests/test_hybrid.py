"""
Tests for the hybrid explicit/implicit-solvent titration engine (protonica.hybrid).

The GB part is checked against Amber itself. The prmtop files in ``tests/amber`` have the mbondi2
radii that tleap assigns, and the cpin files have the charges of every state. A GB solute built by
Protonica from the constant-pH XML must therefore give the OpenMM GB energy of the Amber prmtop,
state by state. The move is checked for what makes it the Amber scheme. An attempt never touches the
explicit Context, a rejection has nothing to undo, and an acceptance switches the charges and
relaxes the solvent with the solute held fixed.
"""
import itertools
import math
import os

import numpy as np
import pytest
import openmm as mm
import openmm.app as app
from openmm import unit as u

from protonica.calibration import (CalibrationProtocol, buildSolvatedModelCompound,
                                   calibrateSite, hybridChargingFreeEnergy)
from protonica.cphforcefield import CpHForceField
from protonica.cphsimulation import CpHSimulation
from protonica.hybrid import (GB_GROUP, NONBONDED_GROUP, _SoluteImager, _closestApproach, _nearestImage, GBSoluteModel,
                              HybridGBMove, HybridGBEngine, debyeKappa, resolveGBModel, selectGBSoluteAtoms)
from protonica.integrator import createCpHMDIntegrator
from protonica.modeller import CpHModeller
from protonica.moves import Proposal, MoveSet
from protonica.nonbondedexceptions import bindNonbondedExceptions
from protonica.referenceenergies import ReferenceEnergies
from protonica.tests._amber_inputs import AMBER_DIR, amber_input
from protonica.tests._one_water import addOneWater, bundledEnergies
from protonica.tests.test_charge_states import parse_cpin

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
XML = os.path.join(_ROOT, "protonica", "data", "amber10-constph.xml")

RESIDUES = ["AS4", "GL4", "CYS", "LYS", "TYR", "HIP"]
REFERENCE = mm.Platform.getPlatformByName("Reference")


def _vacuum_compound(res):
    """Return ACE-<res>-NME from the Amber golden files, parameterized from the XML, without
    solvent."""
    ff = CpHForceField(XML)
    source = amber_input(res)
    modeller = CpHModeller(source.topology, source.positions)
    modeller._addTitratableHydrogens(ff, [1], addHydrogens=False, fixOrientation=False, relax=False)
    sites = modeller.getTitrationSites()
    topology = modeller.topology
    system = ff.createSystem(topology, nonbondedMethod=app.NoCutoff)
    nonbonded = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    bindNonbondedExceptions(nonbonded, topology, sites)
    return system, topology, modeller.positions, sites


def _compound_beside_a_water(res):
    """Return the vacuum compound with one TIP3P water beside it.

    A simulation needs the water to recognize the water model, and so to find its table of reference
    energies."""
    system, topology, positions, sites = _vacuum_compound(res)
    return system, topology, addOneWater(topology, system, positions), sites


def _bundle(monkeypatch, tmp_path, metadata, residues, name="amber10_tip3p/hybrid_obc1.json"):
    """Point the bundled tables to a folder that contains this table and return its path.

    The table is described by its name and by the additional ``metadata``."""
    import json
    import protonica.referenceenergies as referenceenergies
    path = tmp_path / "reference_energies" / name
    path.parent.mkdir(parents=True)
    labels = {"forcefield": "amber10", "water_model": "tip3p", "model": "hybrid_obc1", "units": "kJ/mol"}
    path.write_text(json.dumps({"metadata": {**labels, **metadata}, "residues": residues}))
    monkeypatch.setattr(referenceenergies, "_bundledDirectory", lambda: str(tmp_path / "reference_energies"))
    return path


def _cpinutil_radii(prmtop, gb_force, radius_nm):
    """Apply the Amber cpinutil.py command ``change RADII :AS4,GL4,PRN@OD=,OE=,O1=,O2= 1.3`` to a GB
    force.

    The force is built from the raw tleap prmtop, because ParmEd is not a test dependency. The
    intrinsic radius changes and the screening factor stays."""
    for atom in prmtop.topology.atoms():
        if atom.residue.name in ("AS4", "GL4", "PRN") and atom.name.startswith(
                ("OD", "OE", "O1", "O2")):
            params = list(gb_force.getParticleParameters(atom.index))
            if isinstance(gb_force, mm.GBSAOBCForce):          # (charge, radius, scale)
                gb_force.setParticleParameters(atom.index, params[0], radius_nm, params[2])
            else:                                               # (charge, or, sr) with offset radii
                offset_radius = radius_nm - 0.009
                screen = params[2] / params[1]
                gb_force.setParticleParameters(
                    atom.index, [params[0], offset_radius, screen * offset_radius])


def _amber_gb_context(res, implicit, salt_M, carboxylateRadius=None):
    """Return the OpenMM GB energy context of the Amber prmtop, with the GB force alone in force
    group 1.

    The carboxylate radius of cpinutil.py is applied if given."""
    prmtop = app.AmberPrmtopFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.parm7"))
    inpcrd = app.AmberInpcrdFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.rst7"))
    system = prmtop.createSystem(nonbondedMethod=app.NoCutoff, implicitSolvent=implicit,
                                 implicitSolventSaltConc=salt_M * u.molar,
                                 temperature=298.15 * u.kelvin, gbsaModel=None)
    gb_force = None
    for force in system.getForces():
        is_gb = isinstance(force, (mm.CustomGBForce, mm.GBSAOBCForce))
        force.setForceGroup(1 if is_gb else 0)      # SWIG proxies, so compare types and not identity
        if is_gb:
            gb_force = force
    if carboxylateRadius is not None:
        _cpinutil_radii(prmtop, gb_force, carboxylateRadius)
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


def test_option_defaults_match_amber_explicit_solvent():
    opts = HybridGBEngine()
    assert opts.gbModel == "OBC1"                          # igb=2
    assert opts.saltConcentration == 0.1                 # saltcon=0.1
    assert opts.carboxylateRadius == 0.13               # cpinutil.py -op
    assert (opts.soluteDielectric, opts.solventDielectric) == (1.0, 78.5)
    assert opts.referenceModel == "hybrid_obc1"
    driver = opts.relaxationDriver()
    assert driver.numSegments == 1                           # one instantaneous segment
    assert driver.propagationKernel.stepsPerSegment == opts.relaxationSteps


@pytest.mark.parametrize("kwargs", [{"relaxationSteps": -1}, {"saltConcentration": -0.1},
                                    {"solventDielectric": 0.0}, {"gbModel": "PB"}])
def test_options_reject_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        HybridGBEngine(**kwargs)


def test_dielectric_constants_must_be_plain_numbers():
    # These values go into the record of a table of reference energies, which is written as JSON.
    opts = HybridGBEngine(soluteDielectric=np.int64(2), solventDielectric=np.float32(80.0))
    assert (opts.soluteDielectric, opts.solventDielectric) == (2.0, 80.0)
    assert type(opts.soluteDielectric) is type(opts.solventDielectric) is float
    for name in ("soluteDielectric", "solventDielectric"):
        for given, error in (("2", TypeError), (True, TypeError), (None, TypeError), (float("nan"), ValueError)):
            with pytest.raises(error, match=f"^{name} must be a"):
                HybridGBEngine(**{name: given})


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
# The GB solute against Amber
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("res", RESIDUES)
@pytest.mark.parametrize("model,implicit", [("OBC1", app.OBC1), ("OBC2", app.OBC2)])
@pytest.mark.parametrize("salt_M", [0.0, 0.15])
@pytest.mark.parametrize("carboxylateRadius", [0.13, None])
def test_gb_energy_matches_amber_prmtop_in_every_state(res, model, implicit, salt_M,
                                                       carboxylateRadius):
    # The prmtop has the mbondi2 radii of tleap (the standard OBC set) and the cpin file has the
    # charges of every state. With the carboxylate radius of cpinutil.py applied, or not for None,
    # the solute that Protonica builds from the XML alone must give the same GB energy.
    system, topology, positions, sites = _vacuum_compound(res)
    gb = GBSoluteModel(system, topology, sites,
                       HybridGBEngine(gbModel=model, saltConcentration=salt_M,
                                       carboxylateRadius=carboxylateRadius),
                       temperature=298.15 * u.kelvin, platform=REFERENCE)
    gb.setPositions(positions)
    amber_context, amber_gb = _amber_gb_context(res, implicit, salt_M, carboxylateRadius)

    cpin = parse_cpin(os.path.join(AMBER_DIR, f"ACE-{res}-NME.cpin"))
    first = cpin["first_atom"] - 1
    names = [a.name for a in list(topology.atoms())[first:first + cpin["num_atoms"]]]
    for stateIndex, state in enumerate(sites[0].protonationStates):
        charges = {atom.name: atom.nonbondedParams.charge for atom in state.atoms}
        ours = np.array([charges[name] for name in names])
        matches = [k for k in range(cpin["num_states"])
                   if np.allclose(ours, cpin["charges"][k], atol=1e-6)]
        assert matches, f"{res} state {stateIndex} has no cpin counterpart"

        _set_amber_charges(amber_context, amber_gb, first, cpin["charges"][matches[0]])
        expected = amber_context.getState(getEnergy=True, groups={1}).getPotentialEnergy()
        gb.setStates([stateIndex])
        assert gb.energy(groups={GB_GROUP}) == pytest.approx(
            expected.value_in_unit(u.kilojoule_per_mole), abs=1e-3)


@pytest.mark.parametrize("res", RESIDUES)
def test_solute_nonbonded_energy_matches_explicit_parameters_in_every_state(res):
    # The NonbondedForce of the GB solute has its own parameter offsets and remapped exceptions. It
    # must give exactly the Coulomb and LJ energy of the CpHSimulation it was built from, in every
    # state.
    system, topology, positions, sites = _vacuum_compound(res)
    for force in system.getForces():
        force.setForceGroup(1 if isinstance(force, mm.NonbondedForce) else 0)
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        referenceEnergies=bundledEnergies())
    sim.context.setPositions(positions)
    gb = GBSoluteModel(sim.system, topology, sites, HybridGBEngine(), platform=REFERENCE)
    gb.setPositions(positions)
    for stateIndex in range(len(sites[0].protonationStates)):
        sim.protonation.setStateVector([stateIndex])
        expected = sim.context.getState(getEnergy=True, groups={1}).getPotentialEnergy()
        gb.setStates([stateIndex])
        assert gb.energy(groups={NONBONDED_GROUP}) == pytest.approx(
            expected.value_in_unit(u.kilojoule_per_mole), abs=1e-6)


@pytest.mark.parametrize("res,changed", [("AS4", {"OD1", "OD2"}), ("GL4", {"OE1", "OE2"}),
                                         ("CYS", set()), ("HIP", set())])
def test_carboxylate_radius_applies_to_titratable_carboxylate_oxygens_only(res, changed):
    system, topology, _positions, sites = _vacuum_compound(res)
    standard = GBSoluteModel(system, topology, sites, HybridGBEngine(carboxylateRadius=None),
                             platform=REFERENCE).radii_nm
    amber = GBSoluteModel(system, topology, sites, HybridGBEngine(),
                          platform=REFERENCE).radii_nm
    names = [atom.name for atom in topology.atoms()]
    residues = [atom.residue.name for atom in topology.atoms()]
    moved = {(residues[i], names[i]) for i in np.flatnonzero(standard != amber)}
    assert moved == {(res, name) for name in changed}
    assert all(amber[i] == pytest.approx(0.13) for i in np.flatnonzero(standard != amber))
    assert all(standard[i] == pytest.approx(0.15) for i in np.flatnonzero(standard != amber))


def test_switch_energy_is_the_state_difference_and_resyncs():
    system, topology, positions, sites = _vacuum_compound("AS4")
    gb = GBSoluteModel(system, topology, sites, HybridGBEngine(), platform=REFERENCE)
    gb.setPositions(positions)
    energies = []
    for stateIndex in range(len(sites[0].protonationStates)):
        gb.setStates([stateIndex])
        energies.append(gb.energy())
    delta = gb.switchEnergy(positions, None, [0], [(0, 3)])
    assert delta == pytest.approx(energies[3] - energies[0], abs=1e-9)
    assert gb.states == [3]                               # left in the state after the move ...
    assert gb.switchEnergy(positions, None, [2], [(0, 1)]) == pytest.approx(
        energies[1] - energies[2], abs=1e-9)              # ... and synchronized again by the next call


def test_solute_after_water_has_same_energies_as_alone():
    # When water comes first in the system, the atoms of a site and its 1-4 exceptions have other
    # numbers there than in the solute.
    system, topology, positions, sites = _vacuum_compound("AS4")
    alone = GBSoluteModel(system, topology, sites, HybridGBEngine(), platform=REFERENCE)
    alone.setPositions(positions)

    water = app.Topology()
    residue = water.addResidue("HOH", water.addChain())
    oxygen, *hydrogens = [water.addAtom(name, element, residue) for name, element in (("O", app.element.oxygen), ("H1", app.element.hydrogen),
                                                                                      ("H2", app.element.hydrogen))]
    for hydrogen in hydrogens:
        water.addBond(oxygen, hydrogen)
    source, forcefield = amber_input("AS4"), CpHForceField(XML, "tip3p.xml")
    modeller = CpHModeller(water, [mm.Vec3(4.0, 0.0, 0.0), mm.Vec3(4.09572, 0.0, 0.0), mm.Vec3(3.976, 0.0927, 0.0)] * u.nanometer)
    modeller.add(source.topology, source.positions)
    modeller._addTitratableHydrogens(forcefield, [2], addHydrogens=False, fixOrientation=False, relax=False)
    sites = modeller.getTitrationSites()
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff)
    bindNonbondedExceptions(next(force for force in system.getForces() if isinstance(force, mm.NonbondedForce)), modeller.topology, sites)
    states, sites[0].currentState = list(sites[0].protonationStates), 3
    behind = GBSoluteModel(system, modeller.topology, sites, HybridGBEngine(), platform=REFERENCE)
    behind.setPositions(modeller.positions)
    # The solute numbers are kept in states that belong to the model, and the model starts in the
    # state of the site.
    assert all(a is b for a, b in zip(sites[0].protonationStates, states)) and behind.states == [3]
    alone.setStates([3])
    assert behind.energy() == pytest.approx(alone.energy(), abs=1e-6)
    assert behind.soluteAtoms.tolist() == list(range(3, 3 + len(alone.soluteAtoms))) and sites[0].protonationStates[1].exceptions
    for state in range(5):
        alone.setStates([state])
        behind.setStates([state])
        assert behind.energy() == pytest.approx(alone.energy(), abs=1e-6)


def test_titratable_atoms_must_be_in_the_solute():
    system, topology, _positions, sites = _vacuum_compound("AS4")
    for residue in topology.residues():
        if residue.name == "AS4":
            residue.name = "HOH"                          # would be stripped as water
    with pytest.raises(ValueError, match="not in the GB solute"):
        GBSoluteModel(system, topology, sites, HybridGBEngine(), platform=REFERENCE)


# ---------------------------------------------------------------------------
# Periodic imaging
# ---------------------------------------------------------------------------

def _two_molecule_solute():
    """ACE-AS4-NME and a copy of it, in a periodic box, parameterized from the XML."""
    ff = CpHForceField(XML)
    source = amber_input("AS4")
    modeller = CpHModeller(source.topology, source.positions)
    modeller._addTitratableHydrogens(ff, [1], addHydrogens=False, fixOrientation=False, relax=False)
    sites = modeller.getTitrationSites()                   # of the first molecule, which stays first
    shifted = [p + mm.Vec3(0.9, 0.0, 0.0) * u.nanometer for p in modeller.positions]
    modeller.add(modeller.topology, shifted)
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
    gb = GBSoluteModel(system, topology, sites, HybridGBEngine(), platform=REFERENCE)
    gb.setPositions(positions, box)
    whole = gb.energy()

    n = positions.shape[0] // 2
    wrapped = positions.copy()
    wrapped[n:] += box[0]                                  # second molecule one image over
    wrapped[3] -= box[1]                                   # one atom of the first split off
    wrapped[n + 5] += 2 * box[2]                           # ... and one of the second
    gb.setPositions(wrapped, box)
    assert gb.energy() == pytest.approx(whole, abs=1e-6)


# The box vectors of `addSolvent(boxShape=...)` for a box of length 1.
_BOXES = {"cube": np.eye(3),
          "octahedron": np.array([[1, 0, 0], [1 / 3, 2 * math.sqrt(2) / 3, 0],
                                  [-1 / 3, math.sqrt(2) / 3, math.sqrt(6) / 3]]),
          "dodecahedron": np.array([[1, 0, 0], [0, 1, 0], [0.5, 0.5, 0.5 * math.sqrt(2)]])}


@pytest.mark.parametrize("shape", sorted(_BOXES))
def test_nearest_image_is_shortest(shape):
    box = 5.0 * _BOXES[shape]
    delta = np.random.default_rng(4).uniform(-9.0, 9.0, (300, 3))
    cells = np.array(list(itertools.product(range(-6, 7), repeat=3)))
    shortest = np.linalg.norm(delta[:, None, :] + cells @ box, axis=2).min(axis=1)
    found = _nearestImage(delta, box)
    assert np.linalg.norm(found, axis=1) == pytest.approx(shortest)
    moved = (found - delta) @ np.linalg.inv(box)
    assert moved == pytest.approx(np.round(moved), abs=1e-9)          # by whole box vectors


@pytest.mark.parametrize("shape", sorted(_BOXES))
@pytest.mark.parametrize("sizes", [(20, 20), (20, 20, 20), (20, 24, 20), (30, 28, 4)], ids=str)
def test_complex_is_reassembled_in_any_box_shape(sizes, shape):
    """
    Check that straight molecules in a row are put back together.

    The molecules lie end to end in the box that ``addSolvent(padding=1 nm)`` gives them, turned in
    every direction, with every atom in some other cell. Neighbors are up to 0.45 box lengths apart,
    where wrapping by one box vector after another is not enough. The two ends of three molecules
    are more than half a box apart. The largest molecule, which is placed first, is at one end or in
    the middle. A short molecule at the end of the row can have its center closer to an image of the
    first than to its neighbor.
    """
    rng = np.random.default_rng(6)
    molecule = np.repeat(np.arange(len(sizes)), sizes)
    row = np.zeros((sum(sizes), 3))
    row[:, 0] = 0.15 * np.arange(sum(sizes)) + 0.15 * molecule
    row -= row.mean(axis=0)
    imager = _SoluteImager(len(row), [(i, i + 1) for i in range(len(row) - 1) if molecule[i] == molecule[i + 1]])
    box = (2 * np.linalg.norm(row, axis=1).max() + 1.0) * _BOXES[shape]
    for _ in range(100):
        turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        turned = row @ turn
        whole = imager(turned + rng.integers(-2, 3, size=row.shape) @ box, box)
        assert whole - whole[0] == pytest.approx(turned - turned[0], abs=1e-9)


def _compact(rng, radius, number):
    """Return a round molecule: atoms ordered from the middle outwards, each bonded to the nearest
    earlier one."""
    x = rng.normal(size=(number, 3))
    x *= radius * np.cbrt(np.sort(rng.random(number)))[:, None] / np.linalg.norm(x, axis=1)[:, None]
    return x, [(int(np.argmin(np.linalg.norm(x[:atom] - x[atom], axis=1))), atom) for atom in range(1, number)]


def _chains_with_arms(rng):
    """Return two round chains with arms of 3 nm side by side, so that the centers are farther apart
    than two images."""
    arm = np.linspace(1.6, 4.6, 24)[:, None] * [1.0, 0.0, 0.0] + [0.0, 0.25, 0.0]
    molecules = []
    for turn, at in (([1, 1, 1], [0.0, 0.0, 0.0]), ([-1, -1, 1], [6.2, 0.0, 0.0])):
        x, bonds = _compact(rng, 1.5, 200)
        nearest = int(np.argmin(np.linalg.norm(x - arm[0], axis=1)))
        molecules.append((np.concatenate([x, arm]) * turn + at,
                          bonds + [(nearest, 200)] + [(atom, atom + 1) for atom in range(200, 223)]))
    return molecules


def _chains_and_a_ligand(rng, atoms=200):
    """Return two round chains that touch and a small molecule on the second one, on a side that
    faces away from the first."""
    while True:
        side = rng.normal(size=3)
        side /= np.linalg.norm(side)
        if side[0] > 0.3:
            break
    first, second, ligand = _compact(rng, 1.7, atoms), _compact(rng, 1.6, atoms - 20), _compact(rng, 0.35, 20)
    second_at = np.array([3.4, 0.0, 0.0])
    return [first, (second[0] + second_at, second[1]), (ligand[0] + second_at + 2.0 * side, ligand[1])]


def _chains_that_a_third_holds_together(_rng):
    """Return two long chains side by side, 2.2 nm apart, with a short one between them near their
    ends.

    An image of the second chain can be closer to the first than 2.2 nm."""
    def straight(number, start, along):
        return (np.array(start) + 0.15 * np.arange(number)[:, None] * np.array(along),
                [(atom, atom + 1) for atom in range(number - 1)])
    return [straight(30, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), straight(28, [0.0, 2.2, 0.0], [1.0, 0.0, 0.0]),
            straight(13, [4.0, 0.2, 0.0], [0.0, 1.0, 0.0])]


@pytest.mark.parametrize("shape", sorted(_BOXES))
@pytest.mark.parametrize("molecules, turns", [(_chains_with_arms, 40), (_chains_and_a_ligand, 40),
                                              (_chains_that_a_third_holds_together, 40),
                                              (lambda rng: _chains_and_a_ligand(rng, atoms=1500), 10)],
                         ids=["arms", "ligand", "bridge", "many atoms"])
def test_molecule_is_imaged_next_to_its_contact(molecules, turns, shape):
    # Choosing the image with the nearest center would give another result in up to half of the
    # turns.
    rng = np.random.default_rng(3)
    for _ in range(turns):
        parts, bonds, x = molecules(rng), [], np.empty((0, 3))
        for own, own_bonds in parts:
            bonds += [(first + len(x), second + len(x)) for first, second in own_bonds]
            x = np.concatenate([x, own])
        turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        x = (x - 0.5 * (x.min(axis=0) + x.max(axis=0))) @ turn
        box = (2.0 * np.linalg.norm(x, axis=1).max() + 1.0) * _BOXES[shape]
        whole = _SoluteImager(len(x), bonds)(x + rng.integers(-2, 3, size=x.shape) @ box, box)
        assert whole - whole[0] == pytest.approx(x - x[0], abs=1e-9)


def test_unmoved_solute_is_not_reassembled(monkeypatch):
    system, topology, positions, box, sites = _two_molecule_solute()
    gb = GBSoluteModel(system, topology, sites, HybridGBEngine(), platform=REFERENCE)
    calls, imager = [], gb._imager
    monkeypatch.setattr(gb, "_imager", lambda x, vectors: calls.append(0) or imager(x, vectors))
    energies = []
    for shift, given, number in ((0.0, box, 1), (0.0, box, 1), (0.1, box, 2), (0.0, box, 3), (0.0, 1.01 * box, 4),
                                 (0.0, None, 4), (0.0, box, 5)):
        moved = positions.copy()
        moved[0, 0] += shift
        gb.setPositions(moved, given)
        energies.append(gb.energy())
        assert len(calls) == number
    assert energies[2] != pytest.approx(energies[0], abs=1e-3)
    assert [energies[number] for number in (1, 3, 4, 5, 6)] == pytest.approx([energies[0]] * 5)


@pytest.mark.parametrize("where", ["put together", "loaded"])
def test_a_solute_is_loaded_again_after_an_interruption(monkeypatch, where):
    # If setting the coordinates is interrupted, they must not count as loaded, or later energies
    # would still belong to the old coordinates.
    system, topology, positions, box, sites = _two_molecule_solute()
    gb = GBSoluteModel(system, topology, sites, HybridGBEngine(), platform=REFERENCE)
    moved = positions.copy()
    moved[0, 0] += 0.1
    right = []
    for own in (moved, positions):
        gb.setPositions(own, box)
        right.append(gb.energy())
    assert right[0] != pytest.approx(right[1], abs=1e-3)
    context = gb.context

    class Interrupted:
        def __getattr__(self, name):
            return getattr(context, name)

        def setPositions(self, x):
            context.setPositions(x)                 # Ctrl-C is noticed when a call returns
            raise KeyboardInterrupt

    def interrupted(x, vectors):
        raise KeyboardInterrupt

    for own, energy in ((moved, right[0]), (positions, right[1])):
        gb.setPositions(positions, box)
        with monkeypatch.context() as patch:
            patch.setattr(gb, *(("_imager", interrupted) if where == "put together" else ("context", Interrupted())))
            with pytest.raises(KeyboardInterrupt):
                gb.setPositions(moved, box)
        assert gb.energy() == pytest.approx(right[where == "put together"])           # matching the coordinates that the Context has
        gb.setPositions(own, box)
        for told in (gb.energy(), gb.energy({NONBONDED_GROUP, GB_GROUP})):          # (the second is not kept)
            assert told == pytest.approx(energy)


@pytest.mark.parametrize("before", [True, False], ids=["before", "after"])
@pytest.mark.parametrize("owner, call", [("_lambdas", "setState"), ("_gb_force", "updateParametersInContext")])
def test_states_are_set_again_after_interruption(monkeypatch, owner, call, before):
    # The states must not count as set when only the first of the two forces has them.
    system, topology, positions, box, sites = _two_molecule_solute()
    gb = GBSoluteModel(system, topology, sites, HybridGBEngine(), platform=REFERENCE)
    gb.setPositions(positions, box)
    old, new, groups = [0], [1], {NONBONDED_GROUP, GB_GROUP}                      # (the energies of groups are not kept)
    right = []
    for states in (new, old):
        gb.setStates(states)
        right.append(gb.energy(groups))
    assert right[0] != pytest.approx(right[1], abs=1.0)
    real = getattr(gb, owner)

    class Interrupted:
        def __getattr__(self, name):
            return interrupted if name == call else getattr(real, name)

    def interrupted(*arguments):
        if not before:
            getattr(real, call)(*arguments)
        raise KeyboardInterrupt

    for states, energy in zip((new, old), right):
        gb.setStates(old)
        with monkeypatch.context() as patch:
            patch.setattr(gb, owner, Interrupted())
            with pytest.raises(KeyboardInterrupt):
                gb.setStates(new)
        gb.setStates(states)
        assert gb.states == states and gb.energy(groups) == pytest.approx(energy)


@pytest.mark.parametrize("sizes, compared", [((10, 20), (10, 20)), ((30_000, 1), (15_000, 1)), ((1, 30_000), (1, 15_000)),
                                             ((290, 290), (145, 145)), ((1960, 14), (980, 14)), ((3000, 3000), (150, 150))])
def test_large_molecules_are_compared_by_atom_subsample(monkeypatch, sizes, compared):
    numbers = []
    monkeypatch.setattr("protonica.hybrid._minimumImage", lambda apart, box: numbers.append(len(apart)) or apart)
    rng = np.random.default_rng(4)
    one, other = (rng.normal(size=(size, 3)) for size in sizes)
    other[0] = one[0] + [0.0, 1e-4, 0.0]
    distance, shift = _closestApproach(one, other, np.eye(3))
    assert numbers == [compared[0] * compared[1]]
    assert distance == pytest.approx(1e-4) and not shift.any()


# ---------------------------------------------------------------------------
# The move, on a solvated model compound
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def solvated_hybrid():
    sim = buildSolvatedModelCompound(
        amber_input("AS4"), CpHForceField(XML),
        extraForcefieldFiles=["tip3p.xml"], padding=0.8, nonbondedCutoff=0.7,
        minimizeIterations=50, engine=HybridGBEngine(relaxationSteps=5),
        platform=REFERENCE,
    )
    return sim


def _snapshot(sim):
    state = sim.context.getState(getPositions=True, getVelocities=True)
    return (np.array(state.getPositions(asNumpy=True).value_in_unit(u.nanometer)),
            np.array(state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)))


def test_hybrid_simulation_uses_hybrid_move(solvated_hybrid):
    sim = solvated_hybrid
    move = sim.titration.move
    assert isinstance(move, HybridGBMove)
    assert move.relaxation is sim.titration.ncmcMove
    assert move.driver.numSegments == 1
    n_solute = len(move.gbModel.soluteAtoms)
    assert 0 < n_solute < sim.system.getNumParticles()   # the water is stripped
    assert sim.getReferenceEnergies().model == "hybrid_obc1"      # found from amber10, TIP3P and the model of the engine


def test_hybrid_run_leaves_the_explicit_context_untouched(solvated_hybrid):
    sim = solvated_hybrid
    sim.protonation.setStateVector([0])
    before_x, before_v = _snapshot(sim)
    before_params = {name: sim.context.getParameter(name) for name in sim._lambdas.names()}

    work, cached = sim.titration.move.run(Proposal(sites=[0], oldStates=[0], newStates=[2]))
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
    sim.context.applyConstraints(1e-6)          # OpenMM 8.4 minimizes to within 1e-4 of the constraints, and one step corrects that
    before_x, _ = _snapshot(sim)
    proposal = Proposal(sites=[0], oldStates=[0], newStates=[1])

    sim.titration.move.accept(proposal, None)
    sim.titration._applyProposal(proposal)

    after_x, _ = _snapshot(sim)
    frozen = sorted(sim.frozenAtoms)
    mobile = sorted(set(range(sim.system.getNumParticles())) - sim.frozenAtoms)
    assert np.array_equal(before_x[frozen], after_x[frozen])         # solute held fixed
    assert not np.allclose(before_x[mobile], after_x[mobile])        # solvent relaxed
    vertex = sim._lambdas.vertex(0, 1)
    assert {n: sim.context.getParameter(n) for n in vertex} == vertex  # charges switched
    assert sim.protonation.getStateVector() == [1]
    sim.protonation.setStateVector([0])


def test_hybrid_work_is_the_gb_energy_change(solvated_hybrid):
    sim = solvated_hybrid
    sim.protonation.setStateVector([0])
    gb = sim.titration.move.gbModel
    state = sim.context.getState(getPositions=True)
    gb.setPositions(state.getPositions(asNumpy=True), state.getPeriodicBoxVectors(asNumpy=True))
    gb.setStates([0])
    e0 = gb.energy()
    gb.setStates([4])
    e4 = gb.energy()
    work, _ = sim.titration.move.run(Proposal(sites=[0], oldStates=[0], newStates=[4]))
    assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx(e4 - e0, abs=1e-9)
    # Protonating the carboxylate costs a GB energy of the order of the AS4 reference of Amber
    # (STATENE 26.9 kcal/mol = 112.5 kJ/mol), which the reference energy then cancels.
    assert 60.0 < e4 - e0 < 180.0


def test_hybrid_sweeps_follow_the_reference_energy(solvated_hybrid):
    # A reference energy much larger than the change of the GB energy drives the site to one side
    # and keeps it there. SingleSiteMove may propose to keep the state, so sweep until the site has
    # moved.
    sim = solvated_hybrid
    sim.random.seed(1)
    site = sim.titrationSites[0]
    sim.pH = 4.0
    # dG_ref enters as +nu*dG_ref, the correction that cancels the protonation energy of the force
    # field itself. A large negative value therefore favors protonation and a large positive one
    # disfavors it.
    for dg_ref, protons in ((-1.0e4, 1), (1.0e4, 0)):
        sim.setReferenceEnergy("AS4", dg_ref)
        sim.resetTitrationStatistics()
        for _ in range(60):
            sim.step(1)
            sim.titrate()
            if site.protonationStates[site.currentState].protonCount == protons:
                break
        assert site.protonationStates[site.currentState].protonCount == protons
        assert sim.titration.numAccepted >= 1
        for _ in range(10):                               # and it stays there
            sim.step(1)
            sim.titrate()
        assert site.protonationStates[site.currentState].protonCount == protons
    sim.protonation.setStateVector([0])


def test_hybrid_calibration_estimator_runs(solvated_hybrid):
    sim = solvated_hybrid
    protocol = CalibrationProtocol(equilibrationSteps=2, productionSteps=6, sampleInterval=2,
                                   numBootstrap=5, seed=1)
    dg, std = hybridChargingFreeEnergy(sim, 1, 0, protocol)
    # G(A-) - G(AH), because deprotonation costs minus the GB protonation energy.
    assert -180.0 < dg < -60.0
    assert math.isfinite(std)
    assert sim.protonation.getStateVector() == [0]         # the site is put back

    result = calibrateSite(sim, CalibrationProtocol(equilibrationSteps=0, productionSteps=2,
                                                     sampleInterval=2, numBootstrap=0))
    assert set(result) == {"default"} and -180.0 < result["default"][0] < -60.0


def test_an_interrupt_while_an_accepted_move_is_carried_out_undoes_it(solvated_hybrid, monkeypatch):
    """Check that an interrupt while an accepted move is carried out undoes it.

    The accepted move reaches the explicit system through a relaxation switch. An interrupt at its
    end leaves neither the new charges nor the relaxed solvent behind."""
    sim = solvated_hybrid
    sim.protonation.setStateVector([0])
    before_x, before_v = _snapshot(sim)
    monkeypatch.setattr(sim.titration, "_acceptMove", lambda *args, **kwargs: True)

    def interrupted(*args, **kwargs):
        # The relaxation has run, so the Context has the new charges and a solvent that moved.
        assert sim.protonation.getContextStateVector() == [1]
        assert not np.array_equal(_snapshot(sim)[0], before_x)
        raise KeyboardInterrupt

    monkeypatch.setattr(sim.titration.move.relaxation, "accept", interrupted)
    with pytest.raises(KeyboardInterrupt):
        sim.titration._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    after_x, after_v = _snapshot(sim)
    assert np.array_equal(after_x, before_x) and np.array_equal(after_v, before_v)
    assert sim.protonation.getStateVector() == sim.protonation.getContextStateVector() == [0]


def test_an_interrupt_after_an_accepted_move_was_carried_out_keeps_it(solvated_hybrid, monkeypatch):
    """Check that an interrupt after an accepted move was carried out keeps it.

    Once the charges are switched and the solvent is relaxed, the move is decided. An interrupt in
    the bookkeeping that follows must not restore the old state on the relaxed solvent."""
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
        sim.titration._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    assert sim.protonation.getStateVector() == sim.protonation.getContextStateVector() == [1]
    assert not np.array_equal(_snapshot(sim)[0], before_x)             # the relaxed solvent
    sim.protonation.setStateVector([0])


# ---------------------------------------------------------------------------
# Construction guards
# ---------------------------------------------------------------------------

def test_hybrid_engine_refuses_switching_protocol_options():
    # A switch belongs to the NCMC engine. The hybrid engine replaces that engine, so a step count
    # or a driver cannot be passed together with it. It has no such arguments either.
    for argument in ("perturbationSteps", "propagationSteps", "driver", "rejectionVelocities"):
        with pytest.raises(TypeError, match=argument):
            HybridGBEngine(**{argument: 10})


def test_hybrid_defaults_find_the_shipped_obc1_calibration():
    system, topology, _positions, sites = _compound_beside_a_water("CYS")       # no carboxylate radius
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        engine=HybridGBEngine())
    table = sim.getReferenceEnergies()
    assert table == ReferenceEnergies.load("amber10_tip3p/hybrid_obc1.json")
    assert (table.forcefield, table.waterModel, table.model) == ("amber10", "tip3p", "hybrid_obc1")
    assert table.ionicStrength == pytest.approx(0.1)                        # saltcon of the default
    assert set(table.getResidues()) == {"AS4", "GL4", "HIP", "LYS", "TYR", "CYS"}
    assert table.asDict()["metadata"]["gb"]["carboxylate_radius_nm"] == pytest.approx(0.13)  # the default's
    system, topology, _positions, sites = _compound_beside_a_water("AS4")      # so Asp titrates by default
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                  engine=HybridGBEngine())


def test_hybrid_without_calibrated_reference_energies_is_refused():
    # A table of another GB model or of the NCMC engine does not replace the missing one, and the
    # System is left unchanged.
    system, topology, _positions, sites = _compound_beside_a_water("AS4")
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(ValueError, match=r"none is bundled for the force field amber10, the water tip3p and the model hybrid_obc2 of its engine "
                                         r"\(its name would be amber10_tip3p/hybrid_obc2\.json\)\. The reference energies of the hybrid engine "
                                         r"are GB charging free energies, which are only valid for one GB model.*The bundled tables are "
                                         r"amber10_tip3p/charge_accumulation\.json, amber10_tip3p/hybrid_obc1\.json"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                      engine=HybridGBEngine(gbModel="OBC2"))         # no hybrid_obc2.json
    assert mm.XmlSerializer.serialize(system) == untouched


def test_in_memory_reference_energies_replace_the_file():
    system, topology, _positions, sites = _vacuum_compound("AS4")
    table = ReferenceEnergies({"AS4": 1.5})
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        referenceEnergies=table)
    assert sim.getReferenceEnergy("AS4") == 1.5
    table.setReferenceEnergy("AS4", 9.9)
    assert sim.getReferenceEnergy("AS4") == 1.5   # copied, not aliased


# ---------------------------------------------------------------------------
# The relaxation thermostat
# ---------------------------------------------------------------------------

def _mobile_temperature(sim):
    """Return the kinetic temperature of the atoms that the freeze mask leaves mobile (rigid waters
    with 6 DOF each)."""
    state = sim.context.getState(getVelocities=True)
    v = state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    mobile = sorted(set(range(sim.system.getNumParticles())) - sim.frozenAtoms)
    masses = np.array([sim.system.getParticleMass(i).value_in_unit(u.dalton) for i in mobile])
    kinetic = 0.5 * np.sum(masses[:, None] * v[mobile] ** 2)                  # kJ/mol
    n_dof = 6 * len(mobile) // 3                                              # rigid TIP3P
    return 2.0 * kinetic / (n_dof * u.MOLAR_GAS_CONSTANT_R.value_in_unit(
        u.kilojoule_per_mole / u.kelvin))


@pytest.mark.parametrize("thermostat", [True, False])
def test_relaxation_propagator_is_langevin_only_when_asked(thermostat):
    system, topology, _positions, sites = _vacuum_compound("AS4")
    table = ReferenceEnergies({"AS4": -120.0})
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        engine=HybridGBEngine(relaxationThermostat=thermostat),
                        referenceEnergies=table)
    propagator = sim.compoundIntegrator.getIntegrator(1)
    names = {propagator.getGlobalVariableName(i) for i in range(propagator.getNumGlobalVariables())}
    assert ("ncmc_friction" in names) is thermostat
    if thermostat:
        assert propagator.getGlobalVariableByName("ncmc_friction") == pytest.approx(
            sim.compoundIntegrator.getIntegrator(0).getFriction().value_in_unit(u.picosecond ** -1))
    # The NCMC engine never gets one, because its switch must stay deterministic.
    system, topology, _positions, sites = _vacuum_compound("AS4")
    ncmc = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                         referenceEnergies=bundledEnergies())
    propagator = ncmc.compoundIntegrator.getIntegrator(1)
    assert "ncmc_friction" not in {propagator.getGlobalVariableName(i)
                                   for i in range(propagator.getNumGlobalVariables())}


def test_thermostatted_relaxation_brings_hot_solvent_to_temperature():
    # Strong friction, so that a short relaxation thermalizes. Water started at 1000 K must cool to
    # about 298 K, whereas velocity Verlet would keep it hot, and the solute must not move.
    sim = buildSolvatedModelCompound(
        amber_input("AS4"), CpHForceField(XML),
        extraForcefieldFiles=["tip3p.xml"], padding=0.8, nonbondedCutoff=0.7,
        minimizeIterations=50, friction=100.0 / u.picosecond,
        engine=HybridGBEngine(relaxationSteps=200), platform=REFERENCE, seed=1,
    )
    sim.context.applyConstraints(1e-6)          # (see above)
    sim.context.setVelocitiesToTemperature(1000.0 * u.kelvin, 1)
    assert _mobile_temperature(sim) > 700.0
    before_x, before_v = _snapshot(sim)
    sim.titration.move.accept(Proposal(sites=[0], oldStates=[0], newStates=[1]), None)
    after_x, after_v = _snapshot(sim)
    frozen = sorted(sim.frozenAtoms)
    assert np.array_equal(before_x[frozen], after_x[frozen])
    assert np.array_equal(before_v[frozen], after_v[frozen])       # frozen DOFs keep velocities
    assert 220.0 < _mobile_temperature(sim) < 380.0


def test_velocity_verlet_relaxation_returns_half_step_velocities():
    # With relaxationThermostat=False the relaxation uses velocity Verlet. The move therefore starts
    # it from the synchronous velocity u + dt F/2m, and the accepted move returns the end point as v
    # - dt F/2m. A frozen atom without constraints keeps its synchronous velocity during the
    # relaxation. It therefore comes back as u0 + dt (F0 - F1)/2m, with the forces before and after.
    from protonica.ncmc import leapfrogKick
    sim = buildSolvatedModelCompound(
        amber_input("AS4"), CpHForceField(XML),
        extraForcefieldFiles=["tip3p.xml"], padding=0.8, nonbondedCutoff=0.7,
        minimizeIterations=50, engine=HybridGBEngine(relaxationSteps=20, relaxationThermostat=False),
        platform=REFERENCE,
    )
    sim.context.setVelocitiesToTemperature(300.0 * u.kelvin, 3)
    md = sim.compoundIntegrator.getIntegrator(0)
    def kick():
        return leapfrogKick(sim.context, md.getStepSize(), groups=md.getIntegrationForceGroups())
    _, u0 = _snapshot(sim)
    k0 = kick()
    sim.titration.move.accept(Proposal(sites=[0], oldStates=[0], newStates=[1]), None)
    _, u1 = _snapshot(sim)
    k1 = kick()
    constrained = {p for c in range(sim.system.getNumConstraints()) for p in sim.system.getConstraintParameters(c)[:2]}
    free = [i for i in sorted(sim.frozenAtoms) if i not in constrained]
    assert free and np.abs(k0[free] - k1[free]).max() > 1e-6           # the state change altered their forces
    assert np.allclose(u1[free], u0[free] + 0.5 * (k0[free] - k1[free]), rtol=0, atol=1e-10)


def test_hybrid_refuses_a_bundled_table_calibrated_at_another_salt(tmp_path, monkeypatch):
    # The name of a table does not include the GB salt, so the recorded ionic strength is checked
    # before the System is touched.
    _bundle(monkeypatch, tmp_path, {"conditions": {"ionic_strength": 0.0}}, {"AS4": {"default": -120.0}})
    system, topology, _positions, sites = _compound_beside_a_water("AS4")
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(ValueError, match=r"The reference energies of the bundled table amber10_tip3p/hybrid_obc1\.json are not valid for this "
                                         r"engine, because they were calibrated with a GB salt concentration of 0\.0 M, but this run uses 0\.1 M"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                      engine=HybridGBEngine())
    assert mm.XmlSerializer.serialize(system) == untouched
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        engine=HybridGBEngine(saltConcentration=0.0,
                                               carboxylateRadius=None))
    assert sim.getReferenceEnergy("AS4") == -120.0


_SOLUTE = ("they were calibrated with a dielectric constant of 1.0 for the solute, but this run uses 2.0 "
           "(HybridGBEngine.soluteDielectric)")
_SOLVENT = ("they were calibrated with a dielectric constant of 78.5 for the solvent, but this run uses 80.0 "
            "(HybridGBEngine.solventDielectric)")


@pytest.mark.parametrize("recorded, settings, differs", [
    ({"solute_dielectric": 1.0, "solvent_dielectric": 78.5}, {}, []),
    ({"solute_dielectric": 1.0, "solvent_dielectric": 78.5}, {"soluteDielectric": 2.0}, [_SOLUTE]),
    ({"solute_dielectric": 1.0, "solvent_dielectric": 78.5}, {"solventDielectric": 80.0}, [_SOLVENT]),
    ({"solute_dielectric": 1.0, "solvent_dielectric": 78.5}, {"soluteDielectric": 2.0, "solventDielectric": 80.0},
     [_SOLUTE, _SOLVENT]),
    ({}, {"soluteDielectric": 2.0}, []),                    # a table without a record states nothing about it
])
def test_hybrid_table_with_other_dielectrics_is_refused(tmp_path, monkeypatch, recwarn, recorded, settings,
                                                               differs):
    path = _bundle(monkeypatch, tmp_path, {"conditions": {"ionic_strength": 0.1}, "gb": recorded},
                   {"CYS": {"default": -120.0}})
    system, topology, _positions, sites = _compound_beside_a_water("CYS")
    untouched = mm.XmlSerializer.serialize(system)
    engine = HybridGBEngine(**settings)
    # the table that is found automatically is refused before the System is touched
    if differs:
        with pytest.raises(ValueError) as refusal:
            CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE, engine=engine)
        assert f"are not valid for this engine, because {', and '.join(differs)}. Use the settings of the calibration" in str(refusal.value)
        assert mm.XmlSerializer.serialize(system) == untouched
    else:
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE, engine=engine)
        assert not recwarn.list
        system, topology, _positions, sites = _compound_beside_a_water("CYS")
    # and a table passed by the caller is used, with a warning
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE, engine=engine,
                  referenceEnergies=path)
    assert [str(w.message) for w in recwarn.list] == [
        f"The table passed as referenceEnergies= does not match this simulation, because "
        f"{', and '.join('its energies ' + sentence.removeprefix('they ') for sentence in differs)}. It is used anyway."] * bool(differs)


def test_the_shipped_table_is_refused_under_another_dielectric_constant():
    # With a solute dielectric of 2 instead of 1, the deprotonation energy of an aspartate differs
    # by more than 100 kJ/mol, so the shipped table must not be used silently.
    system, topology, _positions, sites = _compound_beside_a_water("AS4")
    with pytest.raises(ValueError, match=r"bundled table amber10_tip3p/hybrid_obc1\.json are not valid for this engine, because they were "
                                         r"calibrated with a dielectric constant of 1\.0 for the solute, but this run uses 2\.0"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                      engine=HybridGBEngine(soluteDielectric=2.0))


def test_small_salt_difference_is_refused(tmp_path, monkeypatch):
    _bundle(monkeypatch, tmp_path, {"conditions": {"ionic_strength": 0.1}}, {"CYS": {"default": -120.0}})
    system, topology, _positions, sites = _compound_beside_a_water("CYS")
    with pytest.raises(ValueError, match=r"with a GB salt concentration of 0\.1 M, but this run uses 0\.101 M"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                      engine=HybridGBEngine(saltConcentration=0.101))


def test_passed_table_with_other_salt_warns_and_is_used(tmp_path, monkeypatch, recwarn):
    # A mismatch is an error for the table that a simulation finds and a warning for a table passed
    # by the caller.
    path = _bundle(monkeypatch, tmp_path, {"conditions": {"ionic_strength": 0.0}}, {"AS4": {"default": -120.0}})
    system, topology, _positions, sites = _compound_beside_a_water("AS4")
    with pytest.warns(UserWarning, match=r"The table passed as referenceEnergies= does not match this simulation, because its energies "
                                         r"were calibrated with a GB salt concentration of 0\.0 M, but this run uses 0\.1 M "
                                         r"\(HybridGBEngine\.saltConcentration\)\. It is used anyway\."):
        sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                            engine=HybridGBEngine(carboxylateRadius=None), referenceEnergies=path)
    assert sim.getReferenceEnergy("AS4") == -120.0
    recwarn.clear()
    system, topology, _positions, sites = _compound_beside_a_water("AS4")
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                  engine=HybridGBEngine(saltConcentration=0.0, carboxylateRadius=None), referenceEnergies=path)
    assert not recwarn.list


def test_table_is_compared_only_with_its_own_engine(recwarn):
    # The ionic strength recorded in the table of the NCMC engine belongs to its explicit box and is
    # not a GB salt. For a table of another model the warning only names the model and nothing else
    # that the table records.
    system, topology, _positions, sites = _compound_beside_a_water("AS4")
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                  engine=HybridGBEngine(), referenceEnergies="amber10_tip3p/charge_accumulation.json")
    told = [str(w.message) for w in recwarn.list if issubclass(w.category, UserWarning)]
    assert told == ["The table passed as referenceEnergies= does not match this simulation, because it is for the "
                    "model 'charge_accumulation', but the model of the engine is 'hybrid_obc1' "
                    "(HybridGBEngine.referenceModel). It is used anyway."]
    recwarn.clear()
    # A table that names no model and records a salt is treated as a table of this engine.
    system, topology, _positions, sites = _compound_beside_a_water("AS4")
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                  engine=HybridGBEngine(), referenceEnergies=ReferenceEnergies({"AS4": -120.0}, ionicStrength=0.0))
    told = [str(w.message) for w in recwarn.list if issubclass(w.category, UserWarning)]
    assert len(told) == 1 and "because its energies were calibrated with a GB salt concentration of 0.0 M, but this " \
        "run uses 0.1 M" in told[0]
    recwarn.clear()
    # The NCMC engine has no salt of its own to compare with.
    system, topology, _positions, sites = _compound_beside_a_water("AS4")
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                  referenceEnergies=ReferenceEnergies({"AS4": -120.0}, ionicStrength=0.5))
    assert not [w for w in recwarn.list if issubclass(w.category, UserWarning)]


_RADII = [
    # The columns are the recorded value, the wanted radius, the residue and two flags. The recorded
    # value is "no record" or a radius, where None is the standard one. The flags say whether a
    # table that is found is refused and whether a table that is passed gets a warning
    ("no record", 0.13, "AS4", True, False),   # a table from before the option, calibrated at the standard radius
    (None, 0.13, "AS4", True, True),
    (0.13, None, "GL4", True, True),
    (0.13, 0.131, "AS4", True, True),
    (0.13, 0.13, "AS4", False, False),
    ("no record", None, "AS4", False, False),
    (None, None, "AS4", False, False),
    ("no record", 0.13, "CYS", False, False),  # no carboxylate is titrated, so the radius cannot matter
    (None, 0.13, "CYS", False, False),
    (0.13, None, "CYS", False, False),
]


def _radius_table(monkeypatch, tmp_path, recorded):
    metadata = {"conditions": {"ionic_strength": 0.1}}
    if recorded != "no record":
        metadata["gb"] = {"carboxylate_radius_nm": recorded}
    return _bundle(monkeypatch, tmp_path, metadata, {r: {"default": 0.0} for r in ("AS4", "GL4", "CYS")})


def _nm(radius):
    return "the standard value" if radius in (None, "no record") else f"{radius} nm"


@pytest.mark.parametrize("recorded,wanted,res,refused,warned", _RADII)
def test_hybrid_checks_the_carboxylate_radius_only_where_it_matters(tmp_path, monkeypatch,
                                                                    recorded, wanted, res, refused, warned):
    _radius_table(monkeypatch, tmp_path, recorded)
    system, topology, _positions, sites = _compound_beside_a_water(res)
    untouched = mm.XmlSerializer.serialize(system)
    build = lambda: CpHSimulation(topology, system, createCpHMDIntegrator(), sites,  # noqa: E731
                                  platform=REFERENCE,
                                  engine=HybridGBEngine(carboxylateRadius=wanted))
    if refused:
        with pytest.raises(ValueError, match=f"calibrated with {_nm(recorded)} as the GB radius of the carboxylate "
                                             f"oxygens, but this run uses {_nm(wanted)} "):
            build()
        assert mm.XmlSerializer.serialize(system) == untouched
    else:
        build()


@pytest.mark.parametrize("recorded,wanted,res,refused,warned", _RADII)
def test_passed_table_with_other_radius_warns(tmp_path, monkeypatch, recwarn,
                                                                 recorded, wanted, res, refused, warned):
    # A table that records no radius makes no claim about it, so there is no warning when it is
    # passed to a simulation.
    path = _radius_table(monkeypatch, tmp_path, recorded)
    system, topology, _positions, sites = _compound_beside_a_water(res)
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                  engine=HybridGBEngine(carboxylateRadius=wanted), referenceEnergies=path)
    told = [str(w.message) for w in recwarn.list if issubclass(w.category, UserWarning)]
    if warned:
        assert len(told) == 1
        assert (f"its energies were calibrated with {_nm(recorded)} as the GB radius of the carboxylate oxygens, but "
                f"this run uses {_nm(wanted)} (HybridGBEngine.carboxylateRadius) and titrates a carboxylate") in told[0]
    else:
        assert not told


def test_hybrid_model_compound_titrates_with_the_shipped_reference_energies():
    # buildSolvatedModelCompound(hybrid=...) loads the shipped hybrid file like any simulation, so a
    # hybrid model compound works without further setup. For HIS both channels must be present.
    sim = buildSolvatedModelCompound(
        amber_input("HIP"), CpHForceField(XML),
        extraForcefieldFiles=["tip3p.xml"], padding=0.8, nonbondedCutoff=0.7,
        minimizeIterations=20, engine=HybridGBEngine(relaxationSteps=2), platform=REFERENCE,
    )
    assert sim.getReferenceEnergies().model == "hybrid_obc1"
    assert set(sim.getReferenceEnergies().getChannels("HIP")) == {"HD1", "HE2"}
    sim.pH = 6.4
    for _ in range(3):
        sim.step(2)
        sim.titrate()

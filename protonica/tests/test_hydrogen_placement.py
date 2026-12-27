"""
Hydrogen-placement correctness tests for ``CpHModeller.addTitratableHydrogens``.

These validate that, across the matrix of the ``addHydrogens`` / ``fixOrientation`` stages
(which the private ``CpHModeller._addTitratableHydrogens`` can leave out), the modeller
produces *safe and correct* structures whose carboxyl dummy-proton geometry
matches the AMBER/tleap reference structures in ``tests/amber`` (bond lengths, C-O-H
angles, and cis/trans basin per named proton).

``Modeller.addHydrogens`` starts each hydrogen at a random place, so the tests that place
hydrogens do it once for each of ``SEEDS``. The proton-less inputs are derived from the AMBER reference by
stripping the titratable protons, so these checks compare the *internal* geometry (bond
lengths, C-O-H angles, cis/trans basin) of the newly placed protons against AMBER; the
exact-position round-trip is covered separately below.

Extending to more residues
--------------------------
Add an entry to ``CARBOXYL_RESIDUES`` with the leap reference, the standard (non-cpH)
residue name, the two dihedral-defining carbons, and each oxygen's (cis_proton,
trans_proton) pair; the proton-less input is derived automatically from the AMBER files.
The whole matrix below then runs for the new residue.
"""
import functools
import os
import math
import random
import warnings

import numpy as np
import pytest
import openmm as mm
from openmm import Vec3
from openmm.app import PDBFile
from openmm.unit import nanometer, angstrom, kelvin, kilojoule_per_mole

from protonica.cphforcefield import CpHForceField
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator, MD_INTEGRATOR_INDEX
from protonica.modeller import CpHModeller, _dihedral_deg, _norm180, _orientCarboxylProtons
from protonica.tests._amber_inputs import amber_input
from protonica.tests._one_water import bundledEnergies

# --------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
XML = os.path.join(_ROOT, "protonica", "data", "amber10-constph.xml")
AMBER_DIR = os.path.join(_HERE, "amber")
REFERENCE = mm.Platform.getPlatformByName("Reference")     # where the same seed gives the same structure, to the last bit

# Modeller.addHydrogens starts a hydrogen at a place drawn from Python's generator, and then minimizes for at most 50 steps.
# The tests below place the hydrogens once from each of these seeds, and name the one that fails. What OpenMM leaves is not
# yet right: on each carboxyl oxygen the two protons are the wrong way round for half of the seeds.
#
# With PLACEMENT_SEEDS="2000 3000" in the environment they take the seeds from 2000 to 2999 instead: for a search, when OpenMM
# or the placement has changed. The weekly run on GitHub takes five hundred new ones each time.
SEEDS = range(*map(int, (os.environ.get("PLACEMENT_SEEDS") or "0 50").split()))
# The bond of a cysteine's thiol is wrong more rarely, by more than 0.05 A for two or three seeds in a thousand. The first
# three of these leave it at 1.53, 1.57 and 1.50 A, where the force field has 1.34 A. The other two leave the proton where one
# more minimization gives up (found among 45 754 seeds). They do so with OpenMM 8.4.0, 8.5.2 and 8.6.1 alike.
STRAINED_THIOL_SEEDS = (863, 914, 1347, 5991, 9448)

# Tolerances for "essentially matches AMBER" (see module docstring / measured spread).
OH_TOL_A = 0.06      # O-H bond length, angstrom
ANGLE_TOL_DEG = 10.0  # C-O-H angle, degrees
DIH_TOL_DEG = 25.0   # cis/trans dihedral vs AMBER, degrees
# Per-atom position tolerance for the round-trip test. Heavy atoms / non-titratable H are
# untouched (match to <1e-3 A); re-placed carboxyl protons land within ~0.13 A of AMBER
# (the residual is essentially the O-H bond-length difference: AMBER places some at 1.00 A,
# the modeller at the 0.96 A force-field equilibrium).
PROTON_POS_TOL_A = 0.25

# Carboxyl titratable residues that have an AMBER reference. Each oxygen's protons are
# listed (cis_proton ~0deg, trans_proton ~180deg) following the AMBER leap convention:
# the second-numbered proton (HD12/HD22, HE12/HE22) is cis, the first-numbered is trans.
CARBOXYL_RESIDUES = {
    "AS4": {
        "leap": "ACE-AS4-NME_leap.pdb",
        "std": "ASP",
        "carbons": ("CB", "CG"),
        "oxygens": [("OD1", "HD12", "HD11"), ("OD2", "HD22", "HD21")],
    },
    "GL4": {
        "leap": "ACE-GL4-NME_leap.pdb",
        "std": "GLU",
        "carbons": ("CG", "CD"),
        "oxygens": [("OE1", "HE12", "HE11"), ("OE2", "HE22", "HE21")],
    },
}


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def _res_coords_nm(topology, positions, res_index=1):
    """name -> Vec3 (nm) for one residue."""
    out = {}
    for i, a in enumerate(topology.atoms()):
        if a.residue.index == res_index:
            p = positions[i].value_in_unit(nanometer)
            out[a.name] = Vec3(p[0], p[1], p[2])
    return out


def _oh_len_A(coords, o, h):
    d = coords[o] - coords[h]
    return math.sqrt(d.x**2 + d.y**2 + d.z**2) * 10.0  # nm -> angstrom


def _coh_angle_deg(coords, c, o, h):
    u = np.array([coords[c].x - coords[o].x, coords[c].y - coords[o].y, coords[c].z - coords[o].z])
    w = np.array([coords[h].x - coords[o].x, coords[h].y - coords[o].y, coords[h].z - coords[o].z])
    cosang = np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w))
    return math.degrees(math.acos(np.clip(cosang, -1.0, 1.0)))


def _proton_geometry(coords, cfg):
    """Per-proton {dih, oh, coh, basin} for a carboxyl residue given its config."""
    c1, c2 = cfg["carbons"]
    out = {}
    for o, h_cis, h_trans in cfg["oxygens"]:
        for h in (h_cis, h_trans):
            dih = _norm180(_dihedral_deg(coords[c1], coords[c2], coords[o], coords[h]))
            out[h] = {
                "dih": dih,
                "oh": _oh_len_A(coords, o, h),
                "coh": _coh_angle_deg(coords, c2, o, h),
                "basin": "trans" if abs(dih) > 90.0 else "cis",
            }
    return out


def _amber_reference_geometry(res):
    cfg = CARBOXYL_RESIDUES[res]
    leap = PDBFile(os.path.join(AMBER_DIR, cfg["leap"]))
    return _proton_geometry(_res_coords_nm(leap.topology, leap.positions), cfg)


@functools.lru_cache(maxsize=None)
def _forcefield():
    return CpHForceField(XML)


@functools.lru_cache(maxsize=None)
def _protonless(res):
    """The genuine user path: standard-named (ASP/GLU), connectivity from PDB templates."""
    cfg = CARBOXYL_RESIDUES[res]
    return amber_input(res, strip=_titratable_protons(cfg), rename_to=cfg["std"], as_pdb=True)


def _build(res, addHydrogens, fixOrientation, seed=0):
    """
    Run the modeller on residue `res` without its titratable protons, with or without its two
    stages; return (modeller, sites). ``seed`` is that of the places the hydrogens start from.
    """
    source = _protonless(res)
    modeller = CpHModeller(source.topology, source.positions)
    random.seed(seed)
    modeller._addTitratableHydrogens(
        _forcefield(), [1], platform=REFERENCE, addHydrogens=addHydrogens, fixOrientation=fixOrientation)
    return modeller, modeller.getTitrationSites()


def _expected_basin(cfg, proton):
    for _o, h_cis, h_trans in cfg["oxygens"]:
        if proton == h_cis:
            return "cis"
        if proton == h_trans:
            return "trans"
    raise KeyError(proton)


# ==========================================================================
# Reference sanity: AMBER leap really does use cis(~0)/trans(~180) as configured
# ==========================================================================
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
def test_amber_reference_uses_configured_convention(res):
    cfg = CARBOXYL_RESIDUES[res]
    ref = _amber_reference_geometry(res)
    for _o, h_cis, h_trans in cfg["oxygens"]:
        assert ref[h_cis]["basin"] == "cis", f"{res} {h_cis} not cis in AMBER leap"
        assert ref[h_trans]["basin"] == "trans", f"{res} {h_trans} not trans in AMBER leap"


# ==========================================================================
# addHydrogens=True, fixOrientation=True  ->  matches AMBER geometry, wherever a hydrogen started
# ==========================================================================
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
def test_add_and_fix_matches_amber_geometry(res):
    """
    The full add-hydrogens + orientation-fix pipeline must place every carboxyl dummy proton
    in its AMBER cis/trans basin -- with matching bond length, C-O-H angle and dihedral --
    wherever ``Modeller.addHydrogens`` started it.

    The fix rotates any wrong-basin proton about the C-O axis, so it corrects BOTH an
    inverted pair and two geminal protons in one basin. The second case did not come up in
    17 630 placements, and is built by hand in
    ``test_modeller.test_two_dummies_of_one_oxygen_in_one_basin_are_parted_by_a_turn``.
    """
    cfg = CARBOXYL_RESIDUES[res]
    ref = _amber_reference_geometry(res)
    protons = [h for _o, hc, ht in cfg["oxygens"] for h in (hc, ht)]

    for seed in SEEDS:
        modeller, _ = _build(res, addHydrogens=True, fixOrientation=True, seed=seed)
        coords = _res_coords_nm(modeller.topology, modeller.positions)
        for h in protons:
            assert h in coords, f"[{res} seed {seed}] missing dummy proton {h}"
        geo = _proton_geometry(coords, cfg)

        for h in protons:
            # correct AMBER-convention basin
            assert geo[h]["basin"] == _expected_basin(cfg, h), (
                f"[{res} seed {seed}] {h} basin {geo[h]['basin']} != expected")
            # geometry essentially matches AMBER reference
            assert geo[h]["oh"] == pytest.approx(ref[h]["oh"], abs=OH_TOL_A), (
                f"[{res} seed {seed}] {h} O-H length {geo[h]['oh']:.3f} vs AMBER {ref[h]['oh']:.3f}")
            assert geo[h]["coh"] == pytest.approx(ref[h]["coh"], abs=ANGLE_TOL_DEG), (
                f"[{res} seed {seed}] {h} C-O-H angle {geo[h]['coh']:.1f} vs AMBER {ref[h]['coh']:.1f}")
            assert abs(_norm180(geo[h]["dih"] - ref[h]["dih"])) < DIH_TOL_DEG, (
                f"[{res} seed {seed}] {h} dihedral {geo[h]['dih']:.1f} vs AMBER {ref[h]['dih']:.1f}")


# ==========================================================================
# addHydrogens=True, fixOrientation=False  ->  geometry valid & collision-free,
# one cis + one trans per oxygen, but labels may be inverted. The modeller gives
# no warning of that (its public call always fixes the orientation), so the labels
# are read with its own check.
# ==========================================================================
def _mislabeled(modeller):
    """True if a carboxyl dummy proton of the modeller's structure is in the wrong cis/trans
    basin for its name, as the modeller's own check reports it (``_orientCarboxylProtons``
    with ``fix=False``, which moves nothing)."""
    positions = modeller.positions.value_in_unit(nanometer)
    return bool(_orientCarboxylProtons(modeller.topology, positions, fix=False)[1]["incorrect"])


@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
def test_add_without_fix_is_valid_but_may_be_mislabeled(res):
    cfg = CARBOXYL_RESIDUES[res]
    protons = [h for _o, hc, ht in cfg["oxygens"] for h in (hc, ht)]

    mislabeled = 0
    for seed in SEEDS:
        modeller, _ = _build(res, addHydrogens=True, fixOrientation=False, seed=seed)

        coords = _res_coords_nm(modeller.topology, modeller.positions)
        geo = _proton_geometry(coords, cfg)
        for h in protons:
            assert h in coords
            # geometry is physically valid regardless of labeling
            assert 0.85 < geo[h]["oh"] < 1.10, f"[{res} seed {seed}] {h}"
            assert 95.0 < geo[h]["coh"] < 130.0, f"[{res} seed {seed}] {h}"
        # each oxygen holds exactly one cis and one trans proton (no collision)
        for _o, h_cis, h_trans in cfg["oxygens"]:
            assert {geo[h_cis]["basin"], geo[h_trans]["basin"]} == {"cis", "trans"}, (
                f"[{res} seed {seed}] {_o} protons not split cis/trans: "
                f"{geo[h_cis]['basin']}, {geo[h_trans]['basin']}")
        # and the modeller's own check tells whether a label is wrong
        wrong = [h for h in protons if geo[h]["basin"] != _expected_basin(cfg, h)]
        assert _mislabeled(modeller) == bool(wrong), f"[{res} seed {seed}] {wrong}"
        mislabeled += bool(wrong)

    # The seeds hold both kinds: without the fix the labels are right in about one placement of four.
    if len(SEEDS) >= 50:                                   # (not when a few are looked at again)
        assert 0 < mislabeled < len(SEEDS)


# ==========================================================================
# addHydrogens=False on a proton-less input  ->  clear ValueError (not KeyError)
# ==========================================================================
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
@pytest.mark.parametrize("fixOrientation", [True, False])
def test_no_addH_on_protonless_input_raises_clearly(res, fixOrientation):
    with pytest.raises(ValueError, match=r"lacks atoms that its protonation states name: \[.*\]\. "
                                         r"Its hydrogens were not added"):
        _build(res, addHydrogens=False, fixOrientation=fixOrientation)


# ==========================================================================
# addHydrogens=False on the fully-protonated leap structure  ->  coords preserved,
# already in the AMBER basin (fix is a no-op).
# ==========================================================================
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
@pytest.mark.parametrize("fixOrientation", [True, False])
def test_no_addH_on_protonated_input_preserves_coords(res, fixOrientation):
    cfg = CARBOXYL_RESIDUES[res]
    pdb = PDBFile(os.path.join(AMBER_DIR, cfg["leap"]))
    before = np.array(pdb.positions.value_in_unit(angstrom))

    ff = _forcefield()
    modeller = CpHModeller(pdb.topology, pdb.positions)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modeller._addTitratableHydrogens(ff, [1], addHydrogens=False, fixOrientation=fixOrientation)
    after = np.array(modeller.positions.value_in_unit(angstrom))

    # No hydrogens added; already in the correct basin so fix must not move anything.
    assert after.shape == before.shape
    assert np.max(np.abs(after - before)) < 1e-4, "coordinates changed for already-correct input"

    geo = _proton_geometry(_res_coords_nm(modeller.topology, modeller.positions), cfg)
    for _o, h_cis, h_trans in cfg["oxygens"]:
        assert geo[h_cis]["basin"] == "cis"
        assert geo[h_trans]["basin"] == "trans"


def _titratable_protons(cfg):
    return {h for _o, hc, ht in cfg["oxygens"] for h in (hc, ht)}


def _coords_by_name(topology, positions):
    return {a.name: np.array(positions[i].value_in_unit(angstrom))
            for i, a in enumerate(topology.atoms())}


def _amber_stripped_source(res, protons):
    """
    Load the AMBER reference for `res` and delete the named `protons`, returning
    ``(stripped_modeller, amber_topology, amber_positions)``.

    ``stripped_modeller`` is a proton-less input whose heavy atoms and non-titratable
    hydrogens are the AMBER reference, with the full bond graph intact (derived via
    :func:`amber_input`, which loads through the prmtop since a bare AS4/GL4 PDB carries no
    intra-residue bonds). ``amber_topology``/``amber_positions`` are the untouched
    reference, so feeding the stripped input back through the modeller isolates exactly what
    the modeller *places*.
    """
    reference = amber_input(res)
    stripped = amber_input(res, strip=protons)
    return stripped, reference.topology, reference.positions


# ==========================================================================
# Round trip for ALL titratable residues, atom by atom and by name: this compares Cartesian
# coordinates rather than internal geometry.
#
# For every titratable residue: strip its titratable proton(s), re-add via the modeller,
# and confirm heavy atoms / non-titratable H are untouched and each re-placed proton has
# the correct bond length to its parent heavy atom.
#
# NB: a tight Cartesian match is asserted only for protons whose position is *determined*
# by the local geometry (AS4/GL4 after the syn/anti fix; LYS's ammonium H). CYS's thiol
# S-H and TYR's phenol O-H are FREELY ROTATABLE, so their absolute position legitimately
# differs from the leap rotamer -- only their bond length (an FF quantity) is checked.
# The charges and bonded terms of these residues are validated exhaustively in
# test_charge_states.py and test_amber_reference.py.
# ==========================================================================
# titratable proton -> parent heavy atom (the proton whose charge toggles across states).
TITRATABLE_H_PARENT = {
    "AS4": {"HD11": "OD1", "HD12": "OD1", "HD21": "OD2", "HD22": "OD2"},
    "GL4": {"HE11": "OE1", "HE12": "OE1", "HE21": "OE2", "HE22": "OE2"},
    "CYS": {"HG": "SG"},
    "LYS": {"HZ1": "NZ"},
    "TYR": {"HH": "OH"},
    # Histidine's two ring N-H protons: both are rebuilt to form HIP (see the modeller's HIP
    # variant handling). They sit in the imidazole plane, so their positions are determined.
    "HIP": {"HD1": "ND1", "HE2": "NE2"},
}
# Protons whose absolute position is geometry-determined (safe to check Cartesian match).
# HIP's ring N-H are fixed by the planar sp2 imidazole geometry (unlike a freely-rotatable
# thiol/hydroxyl), and land within ~0.02 A of the AMBER reference.
POSITION_DETERMINED = {"AS4", "GL4", "LYS", "HIP"}
BOND_LEN_TOL_A = 0.05


@pytest.mark.parametrize("res", list(TITRATABLE_H_PARENT))
def test_reprotonation_bond_geometry_matches_amber(res):
    parents = TITRATABLE_H_PARENT[res]
    protons = set(parents)

    stripped, amber_topo, amber_pos = _amber_stripped_source(res, protons)
    amber = _coords_by_name(amber_topo, amber_pos)

    ff = _forcefield()
    context = None
    for seed in (*SEEDS, *(STRAINED_THIOL_SEEDS if res == "CYS" else ())):
        modeller = CpHModeller(stripped.topology, stripped.positions)
        random.seed(seed)
        modeller.addTitratableHydrogens(ff, residues=[list(modeller.topology.residues())[1]], platform=REFERENCE)
        produced = _coords_by_name(modeller.topology, modeller.positions)

        # heavy atoms and non-titratable hydrogens must be untouched
        for name, ref in amber.items():
            if name in protons:
                continue
            assert name in produced, f"[{res} seed {seed}] produced missing atom {name}"
            assert np.linalg.norm(produced[name] - ref) < 1e-3, f"[{res} seed {seed}] {name} moved"

        # each re-placed titratable proton: present, correct bond length to its parent, and
        # (where the position is determined) close to the AMBER Cartesian position
        for h, parent in parents.items():
            assert h in produced, f"[{res} seed {seed}] titratable proton {h} was not placed"
            l_prod = float(np.linalg.norm(produced[h] - produced[parent]))
            l_amber = float(np.linalg.norm(amber[h] - amber[parent]))
            assert l_prod == pytest.approx(l_amber, abs=BOND_LEN_TOL_A), (
                f"[{res} seed {seed}] {parent}-{h} bond length {l_prod:.3f} vs AMBER {l_amber:.3f} A")
            if res in POSITION_DETERMINED:
                d = float(np.linalg.norm(produced[h] - amber[h]))
                assert d < PROTON_POS_TOL_A, (
                    f"[{res} seed {seed}] geometry-determined proton {h} is {d:.3f} A from AMBER")

        # and at rest, wherever a freely rotatable one has turned to
        if context is None:
            context = mm.Context(ff.createSystem(modeller.topology), mm.VerletIntegrator(0.001), REFERENCE)
        context.setPositions(modeller.positions)
        forces = context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(kilojoule_per_mole / nanometer)
        for atom in modeller.topology.atoms():
            if atom.name in protons and atom.residue.index == 1:
                force = float(np.linalg.norm(forces[atom.index]))
                assert force < 10.0, f"[{res} seed {seed}] a force of {force:.0f} kJ/mol/nm is left on {atom.name}"


# ==========================================================================
# The dummy protons under dynamics: the force field alone keeps each in its basin.
#
# With the constant-pH carboxyl impropers of amber10-constph.xml the bonded terms keep the AS4
# dummy protons in the cis/trans basins they were placed in; no restraint is added for it. The
# two slow tests below check that directly:
#   * at 300 K the protons stay put, and
#   * at 1200 K they still cross between the basins (a double well, not a frozen single well).
# ==========================================================================
def _count_basin_flips(temperature, n_blocks=2500, steps_per_block=100, seed=2024):
    """
    Run Langevin MD at ``temperature`` (K) on the aspartate model compound in vacuum, prepared by
    the modeller, and count the (block, proton) samples that lie outside the proton's initial
    cis/trans basin.

    The site is in its first state, fully deprotonated, so all four carboxyl protons are
    charge-free dummies that only the bonded terms hold.
    """
    cfg = CARBOXYL_RESIDUES["AS4"]
    modeller, sites = _build("AS4", addHydrogens=True, fixOrientation=True)
    topology = modeller.topology
    forcefield = _forcefield()
    system = forcefield.createSystem(topology)

    integrator = createCpHMDIntegrator(langevinTemperature=temperature * kelvin)
    integrator.getIntegrator(MD_INTEGRATOR_INDEX).setRandomNumberSeed(seed)       # the thermostat's noise
    simulation = CpHSimulation(topology, system, integrator, sites,
                               platform=mm.Platform.getPlatformByName("Reference"),
                               referenceEnergies=bundledEnergies())   # in vacuum
    simulation.context.setPositions(modeller.positions)
    assert sites[0].currentState == 0

    index = {a.name: a.index for a in list(topology.residues())[1].atoms()}
    oxygen_of = {h: oxygen for oxygen, h_cis, h_trans in cfg["oxygens"] for h in (h_cis, h_trans)}
    axis = cfg["carbons"]

    def basin(positions, h):
        angle = _norm180(_dihedral_deg(positions[index[axis[0]]], positions[index[axis[1]]],
                                       positions[index[oxygen_of[h]]], positions[index[h]]))
        return "trans" if abs(angle) > 90.0 else "cis"

    start = simulation.context.getState(getPositions=True).getPositions()
    initial = {h: basin(start, h) for h in oxygen_of}
    flips = 0
    for _ in range(n_blocks):
        simulation.step(steps_per_block)
        positions = simulation.context.getState(getPositions=True).getPositions()
        flips += sum(basin(positions, h) != initial[h] for h in oxygen_of)
    return flips


@pytest.mark.slow
# TODO: replace this vacuum device with a capped amino acid in explicit water at 298.15 K
def test_native_forcefield_localizes_carboxyl_hydrogens():
    """
    The force field alone keeps the AS4 dummy protons in their initial cis/trans basins at 300 K.
    """
    flips = _count_basin_flips(temperature=300)
    # A genuine syn<->anti crossing at 300 K is essentially forbidden (the barrier is many kT) and
    # would PERSIST -- inflating the count into the hundreds like the 1200 K control below. Allow a
    # handful of counts only for a proton sampled transiently at the +-90 deg basin edge, so the
    # test asserts localization without a zero-tolerance knife-edge (the thermostat is seeded).
    assert flips <= 5, (
        f"the force field failed to localize the carboxyl dummy protons at 300 K "
        f"({flips} basin excursions detected)")


@pytest.mark.slow
# TODO: replace this vacuum device with a capped amino acid in explicit water at 298.15 K
def test_carboxyl_hydrogens_can_flip_at_high_temperature():
    """
    Complementary control: the cis/trans basins form a genuine double well, not a frozen single
    well. A hot bath (1200 K) drives basin-to-basin crossings. (At 300 K -- see the localization
    test -- these crossings are effectively absent.)
    """
    flips = _count_basin_flips(temperature=1200)
    # Measured spread is ~1000-5000 crossings; assert a floor well below that (not merely > 0) so
    # the double-well control has real teeth against a spuriously frozen basin.
    assert flips > 100, f"expected many basin crossings at 1200 K (got {flips})"

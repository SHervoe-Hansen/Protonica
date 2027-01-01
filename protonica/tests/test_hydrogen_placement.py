"""
Tests of hydrogen placement in ``CpHModeller.addTitratableHydrogens``.

They run the modeller with and without the ``addHydrogens`` and ``fixOrientation`` stages, which the
private ``CpHModeller._addTitratableHydrogens`` can skip. In each case the modeller must give a safe
and correct structure. The geometry of the carboxyl dummy protons must match the Amber/tleap
reference structures in ``tests/amber``. This covers bond lengths, C-O-H angles and the cis/trans
basin of each named proton.

``Modeller.addHydrogens`` starts each hydrogen at a random position. Tests that place hydrogens
therefore repeat the placement for each of ``SEEDS``. The inputs without protons are made by
removing the titratable protons from the Amber reference. These tests therefore compare the internal
geometry of the new protons with Amber, meaning bond lengths, C-O-H angles and cis/trans basin. A
separate round-trip test below compares exact positions.

Extending to more residues
--------------------------
Add an entry to ``CARBOXYL_RESIDUES``. It needs the leap reference, the standard (non-cpH) residue
name, the two carbons that define the dihedral and the (cis_proton, trans_proton) pair of each
oxygen. The input without protons is derived automatically from the Amber files. All the tests below
then run for the new residue.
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
REFERENCE = mm.Platform.getPlatformByName("Reference")     # with this platform, the same seed gives a bit-identical structure

# Modeller.addHydrogens starts a hydrogen at a position drawn from Python's random generator and
# minimizes for at most 50 steps. The tests below place the hydrogens once with each of these seeds
# and report the seed that fails. The result of OpenMM is not yet correct. On each carboxyl oxygen,
# the two protons are exchanged for half of the seeds.
#
# With PLACEMENT_SEEDS="2000 3000" in the environment, the seeds 2000 to 2999 are used instead. This
# is useful for a search after OpenMM or the placement has changed.
SEEDS = range(*map(int, (os.environ.get("PLACEMENT_SEEDS") or "0 50").split()))
# The thiol bond of a cysteine is wrong less often. It is off by more than 0.05 A for two or three
# seeds in a thousand. The first three of these seeds give 1.53, 1.57 and 1.50 A, while the force
# field has 1.34 A. With the other two, the proton ends where one more minimization gives up (found
# among 45,754 seeds). This happens with OpenMM 8.4.0, 8.5.2 and 8.6.1 alike.
STRAINED_THIOL_SEEDS = (863, 914, 1347, 5991, 9448)

# Tolerances for agreement with Amber (see the module docstring and the measured spread).
OH_TOL_A = 0.06      # O-H bond length, angstrom
ANGLE_TOL_DEG = 10.0  # C-O-H angle, degrees
DIH_TOL_DEG = 25.0   # cis/trans dihedral vs Amber, degrees
# Position tolerance per atom for the round-trip test. Heavy atoms and non-titratable hydrogens are
# not moved and match to better than 1e-3 A. Carboxyl protons that are placed again are within about
# 0.13 A of Amber. The difference is mainly the O-H bond length. Amber places some at 1.00 A, and
# the modeller places them at the force-field equilibrium of 0.96 A.
PROTON_POS_TOL_A = 0.25

# Titratable carboxyl residues with an Amber reference. The protons of each oxygen are listed as
# (cis_proton at about 0 deg, trans_proton at about 180 deg), following the Amber leap convention.
# The second proton by number (HD12/HD22, HE12/HE22) is cis and the first is trans.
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
    Run the modeller on residue `res` without its titratable protons and return (modeller, sites).

    Each of the two stages can be switched off. ``seed`` sets the starting positions of the
    hydrogens.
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
# Check that the Amber leap references use cis (about 0 deg) and trans (about 180 deg) as configured
# ==========================================================================
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
def test_amber_reference_uses_configured_convention(res):
    cfg = CARBOXYL_RESIDUES[res]
    ref = _amber_reference_geometry(res)
    for _o, h_cis, h_trans in cfg["oxygens"]:
        assert ref[h_cis]["basin"] == "cis", f"{res} {h_cis} not cis in Amber leap"
        assert ref[h_trans]["basin"] == "trans", f"{res} {h_trans} not trans in Amber leap"


# ==========================================================================
# addHydrogens=True, fixOrientation=True gives the Amber geometry for any starting position
# ==========================================================================
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
def test_added_and_fixed_hydrogens_match_amber_geometry(res):
    """
    Every carboxyl dummy proton must be in its Amber cis/trans basin after hydrogens are added and
    the orientation is fixed.

    The bond length, C-O-H angle and dihedral must also match, for every starting position that
    ``Modeller.addHydrogens`` chooses.

    The fix rotates any proton in the wrong basin about the C-O axis. It therefore corrects an
    exchanged pair and also two geminal protons in one basin. The second case did not occur in 17
    630 placements. It is built manually in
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
            # the basin follows the Amber convention
            assert geo[h]["basin"] == _expected_basin(cfg, h), (
                f"[{res} seed {seed}] {h} basin {geo[h]['basin']} != expected")
            # the geometry matches the Amber reference
            assert geo[h]["oh"] == pytest.approx(ref[h]["oh"], abs=OH_TOL_A), (
                f"[{res} seed {seed}] {h} O-H length {geo[h]['oh']:.3f} vs Amber {ref[h]['oh']:.3f}")
            assert geo[h]["coh"] == pytest.approx(ref[h]["coh"], abs=ANGLE_TOL_DEG), (
                f"[{res} seed {seed}] {h} C-O-H angle {geo[h]['coh']:.1f} vs Amber {ref[h]['coh']:.1f}")
            assert abs(_norm180(geo[h]["dih"] - ref[h]["dih"])) < DIH_TOL_DEG, (
                f"[{res} seed {seed}] {h} dihedral {geo[h]['dih']:.1f} vs Amber {ref[h]['dih']:.1f}")


# ==========================================================================
# addHydrogens=True, fixOrientation=False gives a valid geometry without clashes, with one cis and
# one trans proton on each oxygen, but the names may be exchanged. The modeller does not warn about
# this, because its public call always fixes the orientation. The names are therefore checked with
# the modeller's own check.
# ==========================================================================
def _mislabeled(modeller):
    """Return whether any carboxyl dummy proton is in the wrong cis/trans basin for its name.

    This uses the check of the modeller, ``_orientCarboxylProtons`` with ``fix=False``, which moves
    nothing."""
    positions = modeller.positions.value_in_unit(nanometer)
    return bool(_orientCarboxylProtons(modeller.topology, positions, fix=False)[1]["incorrect"])


@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
def test_unfixed_hydrogens_are_valid_but_may_be_mislabeled(res):
    cfg = CARBOXYL_RESIDUES[res]
    protons = [h for _o, hc, ht in cfg["oxygens"] for h in (hc, ht)]

    mislabeled = 0
    for seed in SEEDS:
        modeller, _ = _build(res, addHydrogens=True, fixOrientation=False, seed=seed)

        coords = _res_coords_nm(modeller.topology, modeller.positions)
        geo = _proton_geometry(coords, cfg)
        for h in protons:
            assert h in coords
            # the geometry is physically valid with either naming
            assert 0.85 < geo[h]["oh"] < 1.10, f"[{res} seed {seed}] {h}"
            assert 95.0 < geo[h]["coh"] < 130.0, f"[{res} seed {seed}] {h}"
        # each oxygen has exactly one cis and one trans proton, so they do not collide
        for _o, h_cis, h_trans in cfg["oxygens"]:
            assert {geo[h_cis]["basin"], geo[h_trans]["basin"]} == {"cis", "trans"}, (
                f"[{res} seed {seed}] {_o} protons not split cis/trans: "
                f"{geo[h_cis]['basin']}, {geo[h_trans]['basin']}")
        # and the check of the modeller detects a wrong name
        wrong = [h for h in protons if geo[h]["basin"] != _expected_basin(cfg, h)]
        assert _mislabeled(modeller) == bool(wrong), f"[{res} seed {seed}] {wrong}"
        mislabeled += bool(wrong)

    # The seeds contain both cases. Without the fix, the names are correct in about one placement of
    # four.
    if len(SEEDS) >= 50:                                   # skipped when only a few seeds are rerun
        assert 0 < mislabeled < len(SEEDS)


# ==========================================================================
# addHydrogens=False on an input without protons raises a clear ValueError (not KeyError)
# ==========================================================================
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
@pytest.mark.parametrize("fixOrientation", [True, False])
def test_no_add_hydrogens_without_protons_raises(res, fixOrientation):
    with pytest.raises(ValueError, match=r"lacks atoms of its protonation states: \[.*\]\. Its hydrogens were not added"):
        _build(res, addHydrogens=False, fixOrientation=fixOrientation)


# ==========================================================================
# addHydrogens=False on the fully protonated leap structure keeps the coordinates, which are already
# in the Amber basin, so the fix does nothing.
# ==========================================================================
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
@pytest.mark.parametrize("fixOrientation", [True, False])
def test_no_add_hydrogens_keeps_protonated_coords(res, fixOrientation):
    cfg = CARBOXYL_RESIDUES[res]
    pdb = PDBFile(os.path.join(AMBER_DIR, cfg["leap"]))
    before = np.array(pdb.positions.value_in_unit(angstrom))

    ff = _forcefield()
    modeller = CpHModeller(pdb.topology, pdb.positions)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modeller._addTitratableHydrogens(ff, [1], addHydrogens=False, fixOrientation=fixOrientation)
    after = np.array(modeller.positions.value_in_unit(angstrom))

    # No hydrogens are added. The protons are already in the correct basin, so the fix must not move
    # anything.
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
    Load the Amber reference for `res` and delete the named `protons`.

    Return ``(stripped_modeller, amber_topology, amber_positions)``. ``stripped_modeller`` is the
    input without these protons. Its heavy atoms and non-titratable hydrogens are those of the Amber
    reference, with all bonds. It is made with :func:`amber_input`, which loads through the prmtop,
    because a bare AS4/GL4 PDB file has no bonds inside the residue.
    ``amber_topology``/``amber_positions`` are the unchanged reference. Passing the stripped input
    through the modeller therefore shows exactly what the modeller places.
    """
    reference = amber_input(res)
    stripped = amber_input(res, strip=protons)
    return stripped, reference.topology, reference.positions


# ==========================================================================
# Round trip for all titratable residues, comparing Cartesian coordinates atom by atom and by name
# instead of internal geometry.
#
# For every titratable residue, remove its titratable protons and add them again with the modeller.
# Heavy atoms and non-titratable hydrogens must not move. Each new proton must have the correct bond
# length to its parent heavy atom.
#
# A close Cartesian match is required only for protons whose position is determined by the local
# geometry (AS4/GL4 after the syn/anti fix and the ammonium H of LYS). The thiol S-H of CYS and the
# phenol O-H of TYR rotate freely, so their position may differ from the leap rotamer. Only their
# bond length, a force-field quantity, is checked. test_charge_states.py and test_amber_reference.py
# check the charges and bonded terms of these residues in full.
# ==========================================================================
# titratable proton to parent heavy atom (the proton whose charge changes between states)
TITRATABLE_H_PARENT = {
    "AS4": {"HD11": "OD1", "HD12": "OD1", "HD21": "OD2", "HD22": "OD2"},
    "GL4": {"HE11": "OE1", "HE12": "OE1", "HE21": "OE2", "HE22": "OE2"},
    "CYS": {"HG": "SG"},
    "LYS": {"HZ1": "NZ"},
    "TYR": {"HH": "OH"},
    # Both ring N-H protons of histidine are rebuilt to form HIP (see the HIP variant handling of
    # the modeller). They lie in the imidazole plane, so their positions are determined.
    "HIP": {"HD1": "ND1", "HE2": "NE2"},
}
# Protons whose position is determined by the geometry, so that a Cartesian comparison is safe. The
# planar sp2 imidazole fixes the ring N-H of HIP, unlike a freely rotating thiol or hydroxyl. They
# are within about 0.02 A of the Amber reference.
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

        # heavy atoms and non-titratable hydrogens must not move
        for name, ref in amber.items():
            if name in protons:
                continue
            assert name in produced, f"[{res} seed {seed}] produced missing atom {name}"
            assert np.linalg.norm(produced[name] - ref) < 1e-3, f"[{res} seed {seed}] {name} moved"

        # Each new titratable proton must be present with the correct bond length to its parent.
        # Where the position is determined, it must also be close to the Amber position.
        for h, parent in parents.items():
            assert h in produced, f"[{res} seed {seed}] titratable proton {h} was not placed"
            l_prod = float(np.linalg.norm(produced[h] - produced[parent]))
            l_amber = float(np.linalg.norm(amber[h] - amber[parent]))
            assert l_prod == pytest.approx(l_amber, abs=BOND_LEN_TOL_A), (
                f"[{res} seed {seed}] {parent}-{h} bond length {l_prod:.3f} vs Amber {l_amber:.3f} A")
            if res in POSITION_DETERMINED:
                d = float(np.linalg.norm(produced[h] - amber[h]))
                assert d < PROTON_POS_TOL_A, (
                    f"[{res} seed {seed}] geometry-determined proton {h} is {d:.3f} A from Amber")

        # There must also be almost no force on it, wherever a freely rotating proton ended up.
        if context is None:
            context = mm.Context(ff.createSystem(modeller.topology), mm.VerletIntegrator(0.001), REFERENCE)
        context.setPositions(modeller.positions)
        forces = context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(kilojoule_per_mole / nanometer)
        for atom in modeller.topology.atoms():
            if atom.name in protons and atom.residue.index == 1:
                force = float(np.linalg.norm(forces[atom.index]))
                assert force < 10.0, f"[{res} seed {seed}] a force of {force:.0f} kJ/mol/nm is left on {atom.name}"


# ==========================================================================
# Dummy protons during dynamics. The force field alone keeps each one in its basin.
#
# The constant-pH carboxyl impropers of amber10-constph.xml keep the AS4 dummy protons in their
# initial cis/trans basins without any restraint. The two slow tests below check this:
#
# * at 300 K the protons stay in place,
# * at 1200 K they still cross between the basins, so the potential is a double well and not a
#   single frozen well.
# ==========================================================================
def _count_basin_flips(temperature, n_blocks=2500, steps_per_block=100, seed=2024):
    """
    Count the samples in which a carboxyl proton has left its initial cis/trans basin.

    Run Langevin MD at ``temperature`` (K) on the aspartate model compound in vacuum, prepared by
    the modeller. One sample is one proton after one block.

    The site is in its first state, fully deprotonated, so all four carboxyl protons are uncharged
    dummies that only the bonded terms restrain.
    """
    cfg = CARBOXYL_RESIDUES["AS4"]
    modeller, sites = _build("AS4", addHydrogens=True, fixOrientation=True)
    topology = modeller.topology
    forcefield = _forcefield()
    system = forcefield.createSystem(topology)

    integrator = createCpHMDIntegrator(langevinTemperature=temperature * kelvin)
    integrator.getIntegrator(MD_INTEGRATOR_INDEX).setRandomNumberSeed(seed)       # noise of the thermostat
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
# TODO: replace this vacuum setup with a capped amino acid in explicit water at 298.15 K
def test_force_field_keeps_carboxyl_hydrogens_in_basin():
    """
    The force field alone keeps the AS4 dummy protons in their initial cis/trans basins at 300 K.
    """
    flips = _count_basin_flips(temperature=300)
    # A real syn/anti crossing at 300 K is practically impossible, since the barrier is many kT. It
    # would also persist and raise the count into the hundreds, as in the 1200 K test below. A few
    # counts are allowed for a proton that is briefly sampled at the edge of the basin near +-90
    # deg. The thermostat is seeded.
    assert flips <= 5, (
        f"the force field failed to localize the carboxyl dummy protons at 300 K "
        f"({flips} basin excursions detected)")


@pytest.mark.slow
# TODO: replace this vacuum setup with a capped amino acid in explicit water at 298.15 K
def test_carboxyl_hydrogens_can_flip_at_high_temperature():
    """
    Check that the cis/trans basins are a double well and not a single frozen well.

    At 1200 K the protons cross between the basins. At 300 K such crossings practically do not occur
    (see the localization test).
    """
    flips = _count_basin_flips(temperature=1200)
    # The measured spread is about 1000-5000 crossings. The threshold is well below that and not
    # merely above 0, so that a wrongly frozen basin is detected.
    assert flips > 100, f"expected many basin crossings at 1200 K (got {flips})"

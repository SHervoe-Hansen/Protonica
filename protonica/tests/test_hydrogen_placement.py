"""
Hydrogen-placement correctness tests for ``CpHModeller.addTitratableHydrogens``.

These validate that, across the matrix of the ``addHydrogens`` / ``fixOrientation`` stages
(which the private ``CpHModeller._addTitratableHydrogens`` can leave out), the modeller
produces *safe and correct* structures whose carboxyl dummy-proton geometry
matches the AMBER/tleap reference structures in ``tests/amber`` (bond lengths, C-O-H
angles, and cis/trans basin per named proton).

Because ``Modeller.addHydrogens`` places hydrogens stochastically, the stochastic paths
are repeated several times. The proton-less inputs are derived from the AMBER reference by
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
import os
import math
import warnings

import numpy as np
import pytest
import openmm as mm
from openmm import Vec3
from openmm.app import PDBFile
from openmm.unit import nanometer, angstrom, kelvin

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


def _build(res, addHydrogens, fixOrientation, from_leap=False, platform=None):
    """
    Run the modeller on residue `res`, with or without its two stages; return (modeller, sites).

    ``from_leap=False`` (default) feeds the proton-less input derived from the AMBER files
    by stripping the residue's titratable protons; ``from_leap=True`` feeds the fully
    protonated leap structure instead. ``platform`` is forwarded to the modeller (pass a CPU
    platform in tight loops to avoid exhausting GPU driver resources).
    """
    cfg = CARBOXYL_RESIDUES[res]
    if from_leap:
        source = PDBFile(os.path.join(AMBER_DIR, cfg["leap"]))
    else:
        # Genuine user path: standard-named (ASP/GLU), connectivity from PDB templates.
        source = amber_input(res, strip=_titratable_protons(cfg),
                             rename_to=cfg["std"], as_pdb=True)
    ff = CpHForceField(XML)
    modeller = CpHModeller(source.topology, source.positions)
    modeller._addTitratableHydrogens(
        ff, [1], platform=platform, addHydrogens=addHydrogens, fixOrientation=fixOrientation)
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
# addHydrogens=True, fixOrientation=True  ->  matches AMBER geometry, deterministically
# ==========================================================================
@pytest.mark.stochastic
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
def test_add_and_fix_matches_amber_geometry(res):
    """
    The full add-hydrogens + orientation-fix pipeline must place every carboxyl dummy proton
    in its AMBER cis/trans basin -- with matching bond length, C-O-H angle and dihedral --
    deterministically, despite the stochastic ``Modeller.addHydrogens``.

    The fix rotates any wrong-basin proton about the C-O axis, so it corrects BOTH an
    inverted pair and the (rarer) case where addHydrogens drops both geminal protons in the
    same basin. The same-basin case is pinned deterministically by
    ``test_modeller.test_two_dummies_of_one_oxygen_in_one_basin_are_parted_by_a_turn``; a
    high-repetition statistical sweep lives in ``test_carboxyl_placement_stress`` below.
    """
    cfg = CARBOXYL_RESIDUES[res]
    ref = _amber_reference_geometry(res)
    protons = [h for _o, hc, ht in cfg["oxygens"] for h in (hc, ht)]

    seen_basins = []
    for rep in range(5):  # a few independent stochastic placements
        modeller, _ = _build(res, addHydrogens=True, fixOrientation=True)
        coords = _res_coords_nm(modeller.topology, modeller.positions)
        for h in protons:
            assert h in coords, f"[{res} rep {rep}] missing dummy proton {h}"
        geo = _proton_geometry(coords, cfg)
        basins = {h: geo[h]["basin"] for h in protons}
        seen_basins.append(basins)

        for h in protons:
            # correct AMBER-convention basin
            assert geo[h]["basin"] == _expected_basin(cfg, h), (
                f"[{res} rep {rep}] {h} basin {geo[h]['basin']} != expected")
            # geometry essentially matches AMBER reference
            assert geo[h]["oh"] == pytest.approx(ref[h]["oh"], abs=OH_TOL_A), (
                f"[{res} rep {rep}] {h} O-H length {geo[h]['oh']:.3f} vs AMBER {ref[h]['oh']:.3f}")
            assert geo[h]["coh"] == pytest.approx(ref[h]["coh"], abs=ANGLE_TOL_DEG), (
                f"[{res} rep {rep}] {h} C-O-H angle {geo[h]['coh']:.1f} vs AMBER {ref[h]['coh']:.1f}")
            assert abs(_norm180(geo[h]["dih"] - ref[h]["dih"])) < DIH_TOL_DEG, (
                f"[{res} rep {rep}] {h} dihedral {geo[h]['dih']:.1f} vs AMBER {ref[h]['dih']:.1f}")

    # deterministic basin assignment across all reps
    assert all(b == seen_basins[0] for b in seen_basins), (
        f"[{res}] basin assignment not deterministic with fixOrientation=True: {seen_basins}")


# ==========================================================================
# High-repetition statistical stress of the stochastic placement + fix
# ==========================================================================
def _cpu_platform():
    """
    A non-GPU OpenMM platform (CPU, else Reference) for tight build loops.

    ``Modeller.addHydrogens`` creates a Context per call; thousands of short-lived GPU
    (OpenCL) contexts exhaust the driver on some systems (notably macOS, where Apple has
    deprecated OpenCL). CPU/Reference have no such limit and are plenty fast for these tiny
    structures.
    """
    from openmm import Platform
    for name in ("CPU", "Reference"):
        try:
            return Platform.getPlatformByName(name)
        except Exception:
            continue
    return None


@pytest.mark.slow
@pytest.mark.stochastic
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
def test_carboxyl_placement_stress(res):
    """
    Statistical counterpart to the deterministic same-basin regression: over many
    independent builds, EVERY carboxyl dummy proton must land in its AMBER cis/trans basin.
    This exercises the real ``Modeller.addHydrogens`` randomness that produced the ~1/300
    same-basin placements the orientation fix must correct.

    Runs on a CPU platform (see :func:`_cpu_platform`) so a high ``CPH_STRESS_REPS`` does
    not exhaust GPU driver resources. Set ``CPH_STRESS_REPS`` for a deep local run, e.g.::

        CPH_STRESS_REPS=5000 pytest protonica/tests/test_hydrogen_placement.py \\
            -k test_carboxyl_placement_stress -m slow
    """
    cfg = CARBOXYL_RESIDUES[res]
    reps = int(os.environ.get("CPH_STRESS_REPS", "50"))
    platform = _cpu_platform()
    protons = [h for _o, hc, ht in cfg["oxygens"] for h in (hc, ht)]

    wrong = []
    for rep in range(reps):
        modeller, _ = _build(res, addHydrogens=True, fixOrientation=True, platform=platform)
        geo = _proton_geometry(_res_coords_nm(modeller.topology, modeller.positions), cfg)
        for h in protons:
            if geo[h]["basin"] != _expected_basin(cfg, h):
                wrong.append((rep, h, round(geo[h]["dih"], 1)))
    assert not wrong, (
        f"[{res}] {len(wrong)}/{reps * len(protons)} protons landed in the wrong basin over "
        f"{reps} builds (first few: {wrong[:5]})")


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


@pytest.mark.stochastic
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
def test_add_without_fix_is_valid_but_may_warn(res):
    cfg = CARBOXYL_RESIDUES[res]
    protons = [h for _o, hc, ht in cfg["oxygens"] for h in (hc, ht)]

    mislabeled = 0
    for rep in range(6):
        modeller, _ = _build(res, addHydrogens=True, fixOrientation=False)
        if _mislabeled(modeller):
            mislabeled += 1

        coords = _res_coords_nm(modeller.topology, modeller.positions)
        geo = _proton_geometry(coords, cfg)
        for h in protons:
            assert h in coords
            # geometry is physically valid regardless of labeling
            assert 0.85 < geo[h]["oh"] < 1.10
            assert 95.0 < geo[h]["coh"] < 130.0
        # each oxygen holds exactly one cis and one trans proton (no collision)
        for _o, h_cis, h_trans in cfg["oxygens"]:
            assert {geo[h_cis]["basin"], geo[h_trans]["basin"]} == {"cis", "trans"}, (
                f"[{res} rep {rep}] {_o} protons not split cis/trans: "
                f"{geo[h_cis]['basin']}, {geo[h_trans]['basin']}")

    # The stochastic placement inverts labels ~85% of the time, so the check should find one; but
    # a FIXED rep count is flaky in the PYTHONHASHSEED stress matrix -- an unlucky RNG sequence can
    # seat every proton correctly for all 6 reps (P(0 in 6) ~ 1e-5). Geometry is already validated
    # above; keep drawing (generous cap, only entered in that rare case) purely to observe a
    # mislabeled placement, so CI cannot wedge on a single seed.
    tries = 0
    while mislabeled == 0 and tries < 40:
        tries += 1
        mislabeled += _mislabeled(_build(res, addHydrogens=True, fixOrientation=False)[0])
    assert mislabeled >= 1, "expected a mislabeled stochastic placement with fixOrientation=False"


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

    ff = CpHForceField(XML)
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


# ==========================================================================
# Position round-trip: every atom of the re-protonated structure sits on top of
# its AMBER counterpart (BY NAME). This is the strongest correctness check --
# it directly compares Cartesian coordinates rather than internal geometry.
# ==========================================================================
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


@pytest.mark.stochastic
@pytest.mark.parametrize("res", list(CARBOXYL_RESIDUES))
def test_reprotonation_reproduces_amber_positions(res):
    """
    Round-trip: strip the titratable protons from the AMBER reference, re-add them with
    the modeller (``addTitratableHydrogens``), and confirm EVERY atom lands on top
    of its AMBER counterpart *by name*:

      * heavy atoms and non-titratable hydrogens are untouched  -> must match to <1e-3 A,
      * re-placed carboxyl protons must match to within PROTON_POS_TOL_A.

    Repeated because hydrogen placement is stochastic (the orientation fix makes the basin
    assignment deterministic, but this guards the within-basin position too).
    """
    cfg = CARBOXYL_RESIDUES[res]
    protons = _titratable_protons(cfg)

    for rep in range(3):
        stripped, amber_topo, amber_pos = _amber_stripped_source(res, protons)
        amber_ref = _coords_by_name(amber_topo, amber_pos)

        ff = CpHForceField(XML)
        modeller = CpHModeller(stripped.topology, stripped.positions)
        modeller.addTitratableHydrogens(ff, residues=[list(modeller.topology.residues())[1]])
        produced = _coords_by_name(modeller.topology, modeller.positions)

        for name, ref in amber_ref.items():
            assert name in produced, f"[{res} rep {rep}] produced structure missing atom {name}"
            d = float(np.linalg.norm(produced[name] - ref))
            if name in protons:
                assert d < PROTON_POS_TOL_A, (
                    f"[{res} rep {rep}] re-placed proton {name} is {d:.3f} A from AMBER "
                    f"(tol {PROTON_POS_TOL_A} A)")
            else:
                assert d < 1e-3, (
                    f"[{res} rep {rep}] untouched atom {name} moved {d:.4f} A")


# ==========================================================================
# General reprotonation round-trip for ALL titratable residues.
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


@pytest.mark.stochastic
@pytest.mark.parametrize("res", list(TITRATABLE_H_PARENT))
def test_reprotonation_bond_geometry_matches_amber(res):
    parents = TITRATABLE_H_PARENT[res]
    protons = set(parents)

    stripped, amber_topo, amber_pos = _amber_stripped_source(res, protons)
    amber = _coords_by_name(amber_topo, amber_pos)

    ff = CpHForceField(XML)
    modeller = CpHModeller(stripped.topology, stripped.positions)
    modeller.addTitratableHydrogens(ff, residues=[list(modeller.topology.residues())[1]])
    produced = _coords_by_name(modeller.topology, modeller.positions)

    # heavy atoms and non-titratable hydrogens must be untouched
    for name, ref in amber.items():
        if name in protons:
            continue
        assert name in produced, f"[{res}] produced missing atom {name}"
        assert np.linalg.norm(produced[name] - ref) < 1e-3, f"[{res}] {name} moved"

    # each re-placed titratable proton: present, correct bond length to its parent, and
    # (where the position is determined) close to the AMBER Cartesian position
    for h, parent in parents.items():
        assert h in produced, f"[{res}] titratable proton {h} was not placed"
        l_prod = float(np.linalg.norm(produced[h] - produced[parent]))
        l_amber = float(np.linalg.norm(amber[h] - amber[parent]))
        assert l_prod == pytest.approx(l_amber, abs=BOND_LEN_TOL_A), (
            f"[{res}] {parent}-{h} bond length {l_prod:.3f} vs AMBER {l_amber:.3f} A")
        if res in POSITION_DETERMINED:
            d = float(np.linalg.norm(produced[h] - amber[h]))
            assert d < PROTON_POS_TOL_A, (
                f"[{res}] geometry-determined proton {h} is {d:.3f} A from AMBER")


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
    forcefield = CpHForceField(XML)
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
@pytest.mark.stochastic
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
@pytest.mark.stochastic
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

import os

import pytest
import numpy as np
import openmm as mm
from openmm import app, unit, Vec3

from protonica.cphforcefield import CpHForceField
from protonica.protonationbuilder import ProtonationBuilder
from protonica.integrator import createCpHMDIntegrator, MD_INTEGRATOR_INDEX
from protonica.cphsimulation import CpHSimulation
from protonica.protonationbuilder import _dihedral_deg
from protonica.tests._amber_inputs import amber_input, TITRATABLE_PROTONS, STANDARD_NAME_CASES

# ---------------------------------------------------------------------------
# Data-file paths, resolved relative to this file so the tests run from any
# working directory (not only the repository root).
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
XML = os.path.join(_ROOT, "protonica", "data", "amber10-constph.xml")
HDEF = os.path.join(_ROOT, "protonica", "data", "carboxylprotons.xml")


# =========================================================
# Fixtures
# =========================================================

@pytest.fixture
def cph_ff():
    return CpHForceField(XML)


@pytest.fixture
def builder(cph_ff):
    # Genuine user entry point: a standard-named (ASP) proton-less PDB. Derived from the
    # AMBER golden files -- strip the four dummy carboxyl protons from AS4, relabel to ASP,
    # and load via PDBFile so connectivity is rebuilt from OpenMM's residue templates
    # (exactly how a user's plain PDB is bonded). Exercises the ASP -> AS4 mapping.
    source = amber_input("AS4", strip=TITRATABLE_PROTONS["AS4"], rename_to="ASP", as_pdb=True)
    return ProtonationBuilder(source, cph_ff, hydrodef_xml=HDEF)


# =========================================================
# Basic builder tests
# =========================================================

def test_find_titratable_residues(builder):

    residues = builder.findTitratableResidues()

    assert len(residues) == 1

    idx, name = residues[0]

    assert idx == 1
    assert name == "ASP"


def test_initialize_titration_sites(builder):

    sites = builder.initializeTitrationSites(
        [1],
        add_hydrogen=True,
        auto_fix_h=True,
        verbose=False
    )

    assert len(sites) == 1

    site = sites[0]

    assert site.residue_name == "AS4"
    assert site.current_state == 0

    assert len(site.protonation_states) > 0


def test_builder_falls_back_to_bundled_hydrogen_definitions(cph_ff):
    # Regression: constructing WITHOUT an explicit hydrodef_xml must load the bundled
    # data/carboxylprotons.xml. The old fallback pointed at a non-existent "package_name.data"
    # package and crashed on this path -- never caught because every other caller passes
    # hydrodef_xml=HDEF. Building the site here proves the bundled definitions loaded and place
    # the four carboxyl dummy protons (equivalent to the explicit-HDEF path).
    source = amber_input("AS4", strip=TITRATABLE_PROTONS["AS4"], rename_to="ASP", as_pdb=True)
    builder = ProtonationBuilder(source, cph_ff)          # no hydrodef_xml -> bundled default
    sites = builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=True, verbose=False)
    assert len(sites) == 1 and sites[0].residue_name == "AS4"
    names = {a.name for a in builder.getTopology().atoms() if a.residue.index == 1}
    assert {"HD11", "HD12", "HD21", "HD22"} <= names


# =========================================================
# Hydrogen addition tests
# =========================================================

def test_initialize_adds_cph_hydrogens(builder):

    builder.initializeTitrationSites(
        [1],
        add_hydrogen=True,
        auto_fix_h=True,
        verbose=False
    )

    atom_names = {
        a.name
        for a in builder.modeller.topology.atoms()
    }

    expected = {
        "HD11",
        "HD12",
        "HD21",
        "HD22"
    }

    assert expected.issubset(atom_names)

def test_missing_hydrogen_detection(builder):
    # The `builder` fixture is a proton-less ASP (its four AS4 carboxyl dummy protons stripped),
    # so the report must flag residue 1 as missing exactly those titratable protons -- not merely
    # return some dict.
    report = builder.checkMissingHydrogen(verbose=False)
    assert set(report) == {1}                                 # only the titratable residue
    assert report[1]["name"] == "ASP"
    assert set(report[1]["missing_hydrogen"]) == set(TITRATABLE_PROTONS["AS4"])


def test_verbose_reports_emit_output(builder, capsys):
    # Smoke the human-readable verbose report branches (otherwise never exercised): each must
    # print a recognizable summary rather than stay silent or crash. Report *content* is validated
    # by the dedicated tests; here we only pin that the verbose paths run and say something.
    builder.checkMissingHydrogen(verbose=True)                # proton-less ASP -> missing detected
    assert "Missing hydrogen" in capsys.readouterr().out

    builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=True, verbose=True)
    out = capsys.readouterr().out
    assert "Activated titratable residues" in out
    assert "ASP -> AS4" in out                                # the rename is reported

    builder.checkAndFixCarboxylHydrogenOrientation(verbose=True)   # carboxyl protons now present
    assert "orientation report" in capsys.readouterr().out


# =========================================================
# Carboxyl orientation tests
# =========================================================

def test_fix_carboxyl_orientation(builder):
    # Initialize with auto_fix_h=True!
    # This guarantees the baseline geometry is 100% correct BEFORE we break it.
    builder.initializeTitrationSites(
        [1],
        add_hydrogen=True,
        auto_fix_h=True,
        verbose=False
    )

    topology = builder.modeller.topology
    positions = builder.modeller.positions

    atoms = {
        a.name: a
        for r in topology.residues()
        for a in r.atoms()
    }

    # Intentionally break geometry
    i = atoms["HD11"].index
    j = atoms["HD12"].index

    # Safely swap values by extracting the raw list from the Quantity
    from openmm import unit
    pos_list = positions.value_in_unit(unit.nanometers)

    tmp = pos_list[i]
    pos_list[i] = pos_list[j]
    pos_list[j] = tmp

    # Re-wrap in units and update the modeller
    builder.modeller.positions = pos_list * unit.nanometers

    # Run the fix mechanism
    report = builder.checkAndFixCarboxylHydrogenOrientation(
        fix=True,
        verbose=False
    )

    residue_report = report[1]

    # Assert that the reorientation was detected and executed
    assert len(residue_report["reoriented"]) > 0

    # Assert that after the fix, the atoms are no longer flagged as incorrect
    assert "HD11" not in residue_report["incorrect"]
    assert "HD12" not in residue_report["incorrect"]


def test_fix_carboxyl_orientation_same_basin(builder):
    """
    Deterministic regression for the stochastic same-basin bug: ``addHydrogens`` can place
    BOTH geminal dummy protons of an oxygen in the SAME cis/trans basin. A position swap
    cannot fix that (swapping two same-basin positions leaves them both in that basin), so
    the fix must rotate one proton to the other basin. Here we force the same-basin state
    and confirm the fix splits it correctly while preserving the O-H bond length.
    """
    from protonica.protonationbuilder import _rotate_about_axis, _dihedral_deg, _norm180
    from openmm.unit import nanometer

    builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=True, verbose=False)
    ix = {a.name: a.index for a in builder.getTopology().atoms() if a.residue.index == 1}

    def snapshot():
        return list(builder.getPositions().value_in_unit(nanometer))

    def basin(pl, o, h):
        d = _norm180(_dihedral_deg(pl[ix["CB"]], pl[ix["CG"]], pl[ix[o]], pl[ix[h]]))
        return "trans" if abs(d) > 90.0 else "cis"

    def bond_A(pl, o, h):
        d = pl[ix[o]] - pl[ix[h]]
        return (d.x ** 2 + d.y ** 2 + d.z ** 2) ** 0.5 * 10.0

    # Force HD11 (trans-target) into HD12's cis basin -> both OD1 protons in cis.
    pl = snapshot()
    pl[ix["HD11"]] = _rotate_about_axis(pl[ix["HD11"]], pl[ix["CG"]], pl[ix["OD1"]], 180.0)
    builder.modeller.positions = pl * nanometer

    pl = snapshot()
    assert basin(pl, "OD1", "HD11") == basin(pl, "OD1", "HD12") == "cis"  # same basin
    bond_before = bond_A(pl, "OD1", "HD11")

    report = builder.checkAndFixCarboxylHydrogenOrientation(fix=True, verbose=False)

    pl = snapshot()
    assert basin(pl, "OD1", "HD12") == "cis"
    assert basin(pl, "OD1", "HD11") == "trans"          # correctly split again
    assert "HD11" in report[1]["reoriented"]
    assert report[1]["incorrect"] == []
    assert abs(bond_A(pl, "OD1", "HD11") - bond_before) < 1e-3  # rotation preserved the bond


# =========================================================
# Restraint tests
# =========================================================

def test_add_syn_anti_restraints(builder, cph_ff):

    builder.initializeTitrationSites(
        [1],
        add_hydrogen=True,
        auto_fix_h=True,
        verbose=False
    )

    topology = builder.getTopology()

    system = cph_ff.createSystem(topology)

    n_forces_before = system.getNumForces()

    # addCarboxylSynAntiRestraints is deprecated (the native force field now localizes
    # the dummy protons on its own); calling it must emit a DeprecationWarning.
    with pytest.warns(DeprecationWarning):
        force = builder.addCarboxylSynAntiRestraints(system)

    n_forces_after = system.getNumForces()

    assert n_forces_after == n_forces_before + 1

    assert isinstance(force, mm.CustomTorsionForce)

    assert force.getNumTorsions() == 4


# =========================================================
# Torsion parameter validation
# =========================================================

def test_syn_anti_restraint_targets(builder, cph_ff):

    builder.initializeTitrationSites(
        [1],
        add_hydrogen=True,
        auto_fix_h=True,
        verbose=False
    )

    topology = builder.getTopology()

    system = cph_ff.createSystem(topology)

    with pytest.warns(DeprecationWarning):
        force = builder.addCarboxylSynAntiRestraints(system)

    theta0_values = []

    for i in range(force.getNumTorsions()):

        p = force.getTorsionParameters(i)

        theta0 = p[4][0]

        theta0_values.append(theta0)

    assert 0.0 in theta0_values

    assert pytest.approx(np.pi) in theta0_values


# =========================================================
# Full CpHSimulation integration test
# =========================================================

def test_cphsimulation_creation(builder, cph_ff):

    titration_sites = builder.initializeTitrationSites(
        [1],
        add_hydrogen=True,
        auto_fix_h=True,
        verbose=False
    )

    topology = builder.getTopology()
    positions = builder.getPositions()

    system = cph_ff.createSystem(topology)

    # NOTE: addCarboxylSynAntiRestraints is deprecated and unnecessary (the native force
    # field localizes the dummy protons); this integration test uses the native system.

    from protonica.integrator import createCpHMDIntegrator
    from protonica.cphsimulation import CpHSimulation

    integrator = createCpHMDIntegrator()

    platform = mm.Platform.getPlatformByName("Reference")

    simulation = CpHSimulation(
        topology,
        system,
        integrator,
        titration_sites,
        platform
    )

    simulation.context.setPositions(positions)

    # test state switching
    simulation.protonation.setState(0, 1)

    state = simulation.protonation.getState(0)

    assert state == 1

# =========================================================
# Native-force-field dummy-proton dynamics (no restraints)
# =========================================================
#
# With the constant-pH carboxyl impropers corrected in amber10-constph.xml, the
# native AMBER force field alone keeps the AS4/GL4 dummy protons in their assigned
# cis/trans basins -- addCarboxylSynAntiRestraints is NOT required for this. The two
# slow tests below validate that directly (the non-deprecated path):
#   * at 300 K the protons stay put (localization => the restraint is unnecessary), and
#   * at 1200 K they can still cross basins (the double well is intact, not frozen).

_OXYGEN_OF = {"HD11": "OD1", "HD12": "OD1", "HD21": "OD2", "HD22": "OD2"}


def _count_basin_flips(builder, cph_ff, temperature, n_blocks=2500, steps_per_block=100, seed=2024):
    """
    Build a vacuum CpH simulation for the AS4 site with the NATIVE force field only
    (no syn/anti restraints), run Langevin MD at ``temperature`` kelvin, and count how
    many (block, proton) samples sit outside the proton's initial cis/trans basin.

    The site is held fully deprotonated so all four carboxyl protons are charge-free
    dummies governed purely by the bonded terms -- exactly the atoms whose localization
    the (now deprecated) restraint used to enforce.
    """
    sites = builder.initializeTitrationSites(
        [1], add_hydrogen=True, auto_fix_h=True, verbose=False)
    topology = builder.getTopology()
    positions = builder.getPositions()

    system = cph_ff.createSystem(topology)  # native force field only; no restraints added

    integrator = createCpHMDIntegrator(langevin_temperature=temperature * unit.kelvin)
    # reproducible thermostat noise
    integrator.getIntegrator(MD_INTEGRATOR_INDEX).setRandomNumberSeed(seed)
    platform = mm.Platform.getPlatformByName("Reference")
    simulation = CpHSimulation(topology, system, integrator, sites, platform)
    simulation.context.setPositions(positions)
    # State 0 (fully deprotonated: all four protons are charge-free dummies) is already
    # the default current_state, so no setState call is needed.

    residue = list(topology.residues())[1]
    idx = {a.name: a.index for a in residue.atoms()}

    def basin(pos, h):
        angle = _dihedral_deg(pos[idx["CB"]], pos[idx["CG"]],
                              pos[idx[_OXYGEN_OF[h]]], pos[idx[h]])
        angle = ((angle + 180.0) % 360.0) - 180.0
        return "trans" if abs(angle) > 90.0 else "cis"

    pos0 = simulation.context.getState(getPositions=True).getPositions()
    initial = {h: basin(pos0, h) for h in _OXYGEN_OF}

    flips = 0
    for _ in range(n_blocks):
        simulation.step(steps_per_block)
        pos = simulation.context.getState(getPositions=True).getPositions()
        for h in _OXYGEN_OF:
            if basin(pos, h) != initial[h]:
                flips += 1
    return flips


@pytest.mark.slow
@pytest.mark.stochastic
#TODO: replace this vacuum device with a capped amino acid in explicit water at 298.15 K
def test_native_forcefield_localizes_carboxyl_hydrogens(builder, cph_ff):
    """
    The native force field alone keeps the AS4 dummy protons in their initial cis/trans
    basins at 300 K, with NO syn/anti restraints -- demonstrating that
    addCarboxylSynAntiRestraints is unnecessary for basin localization.
    """
    flips = _count_basin_flips(builder, cph_ff, temperature=300)
    # A genuine syn<->anti crossing at 300 K is essentially forbidden (the barrier is many kT) and
    # would PERSIST -- inflating the count into the hundreds like the 1200 K control below. Allow a
    # handful of counts only for a proton sampled transiently at the +-90 deg basin edge, so the
    # test asserts localization without a zero-tolerance knife-edge (the thermostat is seeded).
    assert flips <= 5, (
        f"native force field failed to localize the carboxyl dummy protons at 300 K "
        f"({flips} basin excursions detected)")


@pytest.mark.slow
@pytest.mark.stochastic
#TODO: replace this vacuum device with a capped amino acid in explicit water at 298.15 K
def test_carboxyl_hydrogens_can_flip_at_high_temperature(builder, cph_ff):
    """
    Complementary control: the cis/trans basins form a genuine double well, not a frozen
    single well. Without restraints, a hot bath (1200 K) drives basin-to-basin crossings.
    (At 300 K -- see the localization test -- these crossings are effectively absent.)
    """
    flips = _count_basin_flips(builder, cph_ff, temperature=1200)
    # Measured spread is ~1000-5000 crossings; assert a floor well below that (not merely > 0) so
    # the double-well control has real teeth against a spuriously frozen basin.
    assert flips > 100, f"expected many basin crossings at 1200 K without restraints (got {flips})"


# =========================================================
# Residue-name robustness (ASP vs AS4, GLU vs GL4)
# =========================================================

from protonica.protonationbuilder import TITRATABLE_NAME_MAP


def test_name_map_standard_and_cph_names():
    # Standard / alias names map onto the constant-pH template names ...
    assert TITRATABLE_NAME_MAP["ASP"] == "AS4"
    assert TITRATABLE_NAME_MAP["GLU"] == "GL4"
    assert TITRATABLE_NAME_MAP["HIS"] == "HIP"
    assert TITRATABLE_NAME_MAP["HID"] == "HIP"   # HID/HIE tautomer names collapse to HIP
    assert TITRATABLE_NAME_MAP["HIE"] == "HIP"
    assert TITRATABLE_NAME_MAP["LYN"] == "LYS"   # neutral-lysine name -> LYS
    # CHARMM histidine names resolve to the HIP template too (no AMBER his reference ships for a
    # full build, so these are pinned at the map level).
    assert TITRATABLE_NAME_MAP["HSD"] == "HIP"
    assert TITRATABLE_NAME_MAP["HSE"] == "HIP"
    assert TITRATABLE_NAME_MAP["HSP"] == "HIP"
    # ... and constant-pH names map onto themselves (idempotent).
    assert TITRATABLE_NAME_MAP["AS4"] == "AS4"
    assert TITRATABLE_NAME_MAP["GL4"] == "GL4"
    assert TITRATABLE_NAME_MAP["HIP"] == "HIP"
    assert TITRATABLE_NAME_MAP["CYS"] == "CYS"
    assert TITRATABLE_NAME_MAP["LYS"] == "LYS"
    assert TITRATABLE_NAME_MAP["TYR"] == "TYR"
    # The disulfide name CYX must never be treated as titratable.
    assert "CYX" not in TITRATABLE_NAME_MAP


@pytest.mark.parametrize("keep", [(), ("HD1",), ("HE2",), ("HD1", "HE2")],
                         ids=["hydrogen-free", "HID-tautomer", "HIE-tautomer", "already-HIP"])
def test_histidine_builds_to_hip_from_any_protonation(keep, cph_ff):
    """
    A histidine arriving with no hydrogens (straight from x-ray) or with a single ring proton
    (a neutral HID/HIE tautomer) must be built up to the doubly-protonated HIP the constant-pH
    model titrates. OpenMM's addHydrogens defaults to a *neutral* tautomer at pH 7, so the
    builder forces the HIP variant -- this guards that the second ring proton is recovered.
    """
    # Synthesize the input from the AMBER HIP reference: drop all hydrogens (x-ray case) or
    # keep only the chosen ring proton(s) to mimic a neutral tautomer / already-HIP input.
    modeller = amber_input("HIP")
    if not keep:
        drop = [a for a in modeller.topology.atoms()
                if a.element is not None and a.element.symbol == "H"]
    else:
        drop_ring = {"HD1", "HE2"} - set(keep)
        drop = [a for a in modeller.topology.atoms() if a.name in drop_ring]
    modeller.delete(drop)

    builder = ProtonationBuilder(modeller, cph_ff, hydrodef_xml=HDEF)
    site = builder.initializeTitrationSites([1], add_hydrogen=True,
                                            auto_fix_h=True, verbose=False)[0]

    assert site.residue_name == "HIP"
    assert site.getNumStates() == 3                       # HIP / HID / HIE
    his = next(r for r in builder.getTopology().residues() if r.name == "HIP")
    present = {a.name for a in his.atoms()}
    assert {"HD1", "HE2"} <= present, "both ring protons must be present after building HIP"
    cph_ff.createSystem(builder.getTopology())            # the built structure must parameterize


@pytest.mark.parametrize("res_std,res_cph", STANDARD_NAME_CASES)
def test_nonstandard_input_name_recognized_and_renamed(res_std, res_cph, cph_ff):
    # Edge coverage for non-constant-pH input names. A user's PDB may carry ASP, GLU, LYN,
    # CYS, LYS or TYR; loaded via PDBFile (connectivity from OpenMM's residue templates),
    # the builder must recognize the residue as titratable under its input name and then
    # rename it to the constant-pH template that carries the <Protons> block.
    source = amber_input(res_cph, strip=TITRATABLE_PROTONS[res_cph],
                         rename_to=res_std, as_pdb=True)
    builder = ProtonationBuilder(source, cph_ff, hydrodef_xml=HDEF)
    assert builder.findTitratableResidues() == [(1, res_std)]
    site = builder.initializeTitrationSites([1], add_hydrogen=True,
                                            auto_fix_h=True, verbose=False)[0]
    assert site.residue_name == res_cph


@pytest.mark.parametrize("res", ["AS4", "GL4"])
def test_find_titratable_detects_cph_name(res, cph_ff):
    builder = ProtonationBuilder(amber_input(res), cph_ff,
                                 hydrodef_xml=HDEF)
    assert builder.findTitratableResidues() == [(1, res)]


# (ASP detection + ASP->AS4 rename are already covered by test_find_titratable_residues and
#  test_initialize_titration_sites on the ASP `builder` fixture, and by the parametrized
#  test_nonstandard_input_name_recognized_and_renamed -- the former standalone dup/subset tests
#  were dropped.)


@pytest.mark.parametrize("res", ["AS4", "GL4"])
def test_cph_named_input_is_idempotent(res, cph_ff):
    # A residue already in constant-pH form must be recognized, left unchanged,
    # and still build a proper multi-state titration site.
    builder = ProtonationBuilder(amber_input(res), cph_ff,
                                 hydrodef_xml=HDEF)
    site = builder.initializeTitrationSites([1], add_hydrogen=False,
                                            auto_fix_h=False, verbose=False)[0]
    assert site.residue_name == res
    assert site.getNumStates() == 5


# =========================================================
# Missing-hydrogen detection on proton-less structures
# =========================================================

@pytest.mark.parametrize("res_cph,res_std,expected", [
    ("AS4", "ASP", {"HD11", "HD12", "HD21", "HD22"}),
    ("GL4", "GLU", {"HE11", "HE12", "HE21", "HE22"}),
])
def test_check_missing_hydrogen_reports_carboxyl_protons(res_cph, res_std, expected, cph_ff):
    # Proton-less input still under its STANDARD name (ASP/GLU): derived from the AMBER
    # golden files by stripping the dummy carboxyl protons and relabeling AS4 -> ASP /
    # GL4 -> GLU. Regression guard for checkMissingHydrogen silently skipping standard-named
    # residues -- it must resolve ASP -> AS4 to know which protons to expect.
    source = amber_input(res_cph, strip=TITRATABLE_PROTONS[res_cph], rename_to=res_std, as_pdb=True)
    builder = ProtonationBuilder(source, cph_ff, hydrodef_xml=HDEF)
    report = builder.checkMissingHydrogen(verbose=False)
    assert 1 in report, "expected missing carboxyl hydrogens to be reported"
    assert set(report[1]["missing_hydrogen"]) == expected


def test_check_missing_hydrogen_empty_after_adding(builder):
    builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=True, verbose=False)
    assert builder.checkMissingHydrogen(verbose=False) == {}


# =========================================================
# Builder contract: error handling and PDB export
# =========================================================

def test_initialize_rejects_non_titratable_index(builder):
    # Residue 0 is the ACE cap -- not titratable.
    with pytest.raises(ValueError, match="non-titratable"):
        builder.initializeTitrationSites([0], add_hydrogen=True, auto_fix_h=True, verbose=False)


def test_write_pdb_roundtrips(builder, tmp_path):
    builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=True, verbose=False)
    out = tmp_path / "prepared.pdb"
    builder.writePDB(str(out))

    assert out.exists()
    reloaded = app.PDBFile(str(out))
    assert reloaded.topology.getNumAtoms() == builder.getTopology().getNumAtoms()
    names = {a.name for a in reloaded.topology.atoms()}
    assert {"HD11", "HD12", "HD21", "HD22"}.issubset(names)


def test_relax_hydrogens_fixes_strained_bond(builder):
    """
    _relaxHydrogens relaxes a strained proton back to the force-field equilibrium while
    leaving heavy atoms exactly fixed. This is the deterministic guard for the stochastic
    strained-hydrogen bug (Modeller occasionally leaves a soft proton over-stretched).
    """
    from openmm.unit import nanometer

    builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=True,
                                     relax_hydrogens=False, verbose=False)
    idx = {a.name: a.index for a in builder.getTopology().atoms() if a.residue.index == 1}
    pos = np.array(builder.getPositions().value_in_unit(nanometer))

    od1, hd11 = idx["OD1"], idx["HD11"]
    # Deliberately stretch the O-H bond to a strained 1.5 A.
    direction = pos[hd11] - pos[od1]
    direction /= np.linalg.norm(direction)
    pos[hd11] = pos[od1] + direction * 0.15
    builder.modeller.positions = [Vec3(*row) for row in pos] * nanometer
    od1_before = pos[od1].copy()

    builder._relaxHydrogens([hd11])

    relaxed = np.array(builder.getPositions().value_in_unit(nanometer))
    bond_A = float(np.linalg.norm(relaxed[hd11] - relaxed[od1]) * 10.0)
    assert 0.90 < bond_A < 1.02, f"O-H bond not relaxed to equilibrium: {bond_A:.3f} A"
    assert np.linalg.norm(relaxed[od1] - od1_before) < 1e-4, "heavy atom OD1 moved during H relaxation"


# =========================================================
# Multiple titratable sites of the same type (index-aliasing regression)
# =========================================================
def _merge_two(res_a, res_b, offset_nm=3.0):
    """
    Two ``ACE-<res>-NME`` chains in a single topology, the second translated by
    ``offset_nm`` along x so the copies do not clash. Returns a Modeller (AMBER bonds).
    """
    ma = amber_input(res_a)
    mb = amber_input(res_b)
    shifted = [Vec3(p.x + offset_nm, p.y, p.z)
               for p in mb.positions.value_in_unit(unit.nanometer)] * unit.nanometer
    merged = app.Modeller(ma.topology, ma.positions)
    merged.add(mb.topology, shifted)
    return merged  # residues: ACE AS4 NME ACE AS4 NME -> titratable at indices 1 and 4


def test_two_sites_same_type_have_independent_atom_indices(cph_ff):
    # Regression for the ProtonationState aliasing bug: _buildTitrationSite must deep-copy
    # the force field's shared state objects. Two AS4 residues (indices 1 and 4) must
    # reference their OWN atoms -- previously both aliased the last-built residue's indices.
    builder = ProtonationBuilder(_merge_two("AS4", "AS4"), cph_ff, hydrodef_xml=HDEF)
    site_a, site_b = builder.initializeTitrationSites([1, 4], verbose=False)

    idx_a, idx_b = site_a.getAtomIndices(), site_b.getAtomIndices()
    assert None not in idx_a and None not in idx_b
    assert set(idx_a).isdisjoint(idx_b), "the two same-type sites share atom indices"

    # each site's indices must fall within its own residue
    res_atoms = {r.index: {a.index for a in r.atoms()} for r in builder.getTopology().residues()}
    assert set(idx_a) <= res_atoms[1]
    assert set(idx_b) <= res_atoms[4]


def test_building_site_does_not_mutate_force_field_states(cph_ff):
    # The force field's shared ProtonationState atoms must stay unbound (index None) after
    # building a site, so a second builder using the same force field is unaffected.
    builder = ProtonationBuilder(
        amber_input("AS4", strip=TITRATABLE_PROTONS["AS4"], rename_to="ASP", as_pdb=True),
        cph_ff, hydrodef_xml=HDEF)
    builder.initializeTitrationSites([1], verbose=False)
    assert all(atom.index is None
               for state in cph_ff.getResidueStates("AS4") for atom in state.atoms)


# =========================================================
# Disulfide cysteines are excluded from titration
# =========================================================

def _add_disulfide(modeller):
    """Add an SG-SG bond between the two cysteine SG atoms in the topology."""
    sgs = [a for a in modeller.topology.atoms() if a.name == "SG"]
    assert len(sgs) == 2, "expected exactly two SG atoms"
    modeller.topology.addBond(sgs[0], sgs[1])
    return modeller


def test_disulfide_bonded_cysteines_are_excluded(cph_ff):
    merged = _add_disulfide(_merge_two("CYS", "CYS"))
    with pytest.warns(UserWarning, match="disulfide"):
        builder = ProtonationBuilder(merged, cph_ff, hydrodef_xml=HDEF)
        found = builder.findTitratableResidues()
    assert found == [], "disulfide-bonded cysteines must not be titratable"


def test_lone_cysteine_remains_titratable(cph_ff):
    builder = ProtonationBuilder(amber_input("CYS"), cph_ff, hydrodef_xml=HDEF)
    assert builder.findTitratableResidues() == [(1, "CYS")]


def test_disulfide_guard_is_structural_not_name_based(cph_ff):
    # OpenMM renames CYX -> CYS on PDB load, so the guard must key off the SG-SG bond, not
    # the residue name. Both residues here are plain CYS but are disulfide-bonded.
    merged = _add_disulfide(_merge_two("CYS", "CYS"))
    assert {r.name for r in merged.topology.residues()} == {"ACE", "CYS", "NME"}
    with pytest.warns(UserWarning, match="disulfide"):
        builder = ProtonationBuilder(merged, cph_ff, hydrodef_xml=HDEF)
    # a disulfide cysteine cannot be activated -- it is not in the titratable set
    with pytest.raises(ValueError, match="non-titratable"):
        builder.initializeTitrationSites([1], verbose=False)


# =========================================================
# initializeTitrationSites index validation
# =========================================================

def test_out_of_range_index_raises_clearly(builder):
    with pytest.raises(ValueError, match="out of range"):
        builder.initializeTitrationSites([99], verbose=False)


def test_negative_index_raises_clearly(builder):
    # Without validation, -1 would silently select the last residue via Python wrap-around.
    with pytest.raises(ValueError, match="out of range"):
        builder.initializeTitrationSites([-1], verbose=False)


def test_duplicate_indices_raise(builder):
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        builder.initializeTitrationSites([1, 1], verbose=False)


def test_empty_index_list_builds_no_sites(builder):
    assert builder.initializeTitrationSites([], verbose=False) == []


# =========================================================
# Prep-tool / CHARMM residue-name coverage
# =========================================================

def test_cym_thiolate_name_is_recognized_and_builds_as_cys(cph_ff):
    # CYM (deprotonated cysteine, emitted by PROPKA/H++/pdb2pqr) must be recognized under
    # its input name and built as the CYS constant-pH template.
    source = amber_input("CYS", strip=TITRATABLE_PROTONS["CYS"], rename_to="CYM", as_pdb=True)
    builder = ProtonationBuilder(source, cph_ff, hydrodef_xml=HDEF)
    assert builder.findTitratableResidues() == [(1, "CYM")]
    site = builder.initializeTitrationSites([1], verbose=False)[0]
    assert site.residue_name == "CYS"


# (CHARMM histidine HSD/HSE/HSP -> HIP and CYX-not-titratable are asserted in
#  test_name_map_standard_and_cph_names above.)


# =========================================================
# Missing heavy atom vs missing dummy proton (distinct errors)
# =========================================================

def test_missing_heavy_atom_raises_distinct_error(cph_ff):
    # Delete a heavy carboxyl oxygen (OD2) but keep the protons. addHydrogens cannot restore
    # a heavy atom (and with add_hydrogen=True it fails template-matching first), so the
    # builder's own guard must, on the add_hydrogen=False path, call out a *heavy* atom
    # rather than misattribute the gap to titratable dummy protons.
    source = amber_input("AS4", strip=("OD2",))  # AS4-named Modeller, OD2 removed
    builder = ProtonationBuilder(source, cph_ff, hydrodef_xml=HDEF)
    with pytest.raises(ValueError, match="missing heavy atoms"):
        builder.initializeTitrationSites([1], add_hydrogen=False, auto_fix_h=False, verbose=False)
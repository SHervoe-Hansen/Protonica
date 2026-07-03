import os

import pytest
import numpy as np
import openmm as mm
from openmm import app, unit

from OpenCpH.cphforcefield import CpHForceField
from OpenCpH.protonationbuilder import ProtonationBuilder
from OpenCpH.integrator import createCpHMDIntegrator
from OpenCpH.cphsimulation import CpHSimulation
from OpenCpH.protonationbuilder import _dihedral_deg

# ---------------------------------------------------------------------------
# Data-file paths, resolved relative to this file so the tests run from any
# working directory (not only the repository root).
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
XML = os.path.join(_ROOT, "data", "amber10-constph.xml")
HDEF = os.path.join(_ROOT, "data", "carboxylprotons.xml")
AMBER_DIR = os.path.join(_HERE, "amber")
PDB_DIR = os.path.join(_HERE, "pdbs")


# =========================================================
# Fixtures
# =========================================================

@pytest.fixture
def pdb_path():
    return os.path.join(PDB_DIR, "ACE-ASP-NME_noH_testing.pdb")


@pytest.fixture
def cph_ff():
    return CpHForceField(XML)


@pytest.fixture
def builder(pdb_path, cph_ff):

    pdb = app.PDBFile(pdb_path)

    builder = ProtonationBuilder(
        pdb,
        cph_ff,
        hydrodef_xml=HDEF
    )

    return builder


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

    report = builder.checkMissingHydrogen(verbose=False)

    assert isinstance(report, dict)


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

    # Assert that the swap was detected and executed
    assert len(residue_report["swapped"]) > 0

    # Assert that after the fix, the atoms are no longer flagged as incorrect
    assert "HD11" not in residue_report["incorrect"]
    assert "HD12" not in residue_report["incorrect"]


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

    from OpenCpH.integrator import createCpHMDIntegrator
    from OpenCpH.cphsimulation import CpHSimulation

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


def _count_basin_flips(builder, cph_ff, temperature, n_blocks=2500, steps_per_block=100):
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
    assert flips == 0, (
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
    assert flips > 0, "expected basin crossings at 1200 K without restraints"


# =========================================================
# Residue-name robustness (ASP vs AS4, GLU vs GL4)
# =========================================================

from OpenCpH.protonationbuilder import TITRATABLE_NAME_MAP


def _amber_source(res):
    """
    PDBFile-like shim exposing ``.topology`` and ``.positions`` for a structure
    that already uses a constant-pH residue name (AS4/GL4), loaded from the AMBER
    golden files.

    A bare PDB cannot be used for this case: OpenMM's ``PDBFile`` does not know the
    internal connectivity of the non-standard AS4/GL4 residues, so it would produce
    a topology with no intra-residue bonds. Loading through the AMBER prmtop keeps
    the full bond graph intact, which is how a constant-pH-named structure would
    realistically be supplied.
    """
    inp = app.AmberInpcrdFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.rst7"))
    prm = app.AmberPrmtopFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.parm7"),
                              periodicBoxVectors=inp.boxVectors)

    class _Src:
        topology = prm.topology
        positions = inp.positions
    return _Src()


def test_name_map_standard_and_cph_names():
    # Standard names map onto the constant-pH template names ...
    assert TITRATABLE_NAME_MAP["ASP"] == "AS4"
    assert TITRATABLE_NAME_MAP["GLU"] == "GL4"
    assert TITRATABLE_NAME_MAP["HIS"] == "HIP"
    # ... and constant-pH names map onto themselves (idempotent).
    assert TITRATABLE_NAME_MAP["AS4"] == "AS4"
    assert TITRATABLE_NAME_MAP["GL4"] == "GL4"
    assert TITRATABLE_NAME_MAP["HIP"] == "HIP"


def test_find_titratable_detects_standard_name(builder):
    # The builder fixture is loaded from the ASP (standard-named) noH pdb.
    assert builder.findTitratableResidues() == [(1, "ASP")]


@pytest.mark.parametrize("res", ["AS4", "GL4"])
def test_find_titratable_detects_cph_name(res, cph_ff):
    builder = ProtonationBuilder(_amber_source(res), cph_ff,
                                 hydrodef_xml=HDEF)
    assert builder.findTitratableResidues() == [(1, res)]


def test_rename_asp_to_as4(builder):
    site = builder.initializeTitrationSites([1], add_hydrogen=True,
                                            auto_fix_h=True, verbose=False)[0]
    assert site.residue_name == "AS4"


@pytest.mark.parametrize("res", ["AS4", "GL4"])
def test_cph_named_input_is_idempotent(res, cph_ff):
    # A residue already in constant-pH form must be recognised, left unchanged,
    # and still build a proper multi-state titration site.
    builder = ProtonationBuilder(_amber_source(res), cph_ff,
                                 hydrodef_xml=HDEF)
    site = builder.initializeTitrationSites([1], add_hydrogen=False,
                                            auto_fix_h=False, verbose=False)[0]
    assert site.residue_name == res
    assert site.getNumStates() == 5


# =========================================================
# Missing-hydrogen detection on noH structures
# =========================================================

@pytest.mark.parametrize("pdb,expected", [
    ("ACE-ASP-NME_noH_testing.pdb", {"HD11", "HD12", "HD21", "HD22"}),
    ("ACE-GLU-NME_noH_testing.pdb", {"HE11", "HE12", "HE21", "HE22"}),
])
def test_check_missing_hydrogen_reports_carboxyl_protons(pdb, expected, cph_ff):
    builder = ProtonationBuilder(app.PDBFile(os.path.join(PDB_DIR, pdb)), cph_ff,
                                 hydrodef_xml=HDEF)
    # Must work even though the residue is still named ASP/GLU (not yet renamed
    # to AS4/GL4): this is the regression guard for checkMissingHydrogen silently
    # skipping standard-named residues.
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
    from openmm import Vec3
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
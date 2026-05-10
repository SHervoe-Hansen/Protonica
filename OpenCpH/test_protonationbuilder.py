import pytest
import numpy as np
import openmm as mm
from openmm import app

from OpenCpH.cphforcefield import CpHForceField
from OpenCpH.protonationbuilder import ProtonationBuilder
from OpenCpH.integrator import createCpHMDIntegrator
from OpenCpH.cphsimulation import CpHSimulation
from OpenCpH.protonationbuilder import _dihedral_deg


# =========================================================
# Fixtures
# =========================================================

@pytest.fixture
def pdb_path():
    return "./OpenCpH/tests/pdbs/ACE-ASP-NME_noH_testing.pdb"


@pytest.fixture
def cph_ff():
    return CpHForceField("./data/amber10-constph.xml")


@pytest.fixture
def builder(pdb_path, cph_ff):

    pdb = app.PDBFile(pdb_path)

    builder = ProtonationBuilder(
        pdb,
        cph_ff,
        hydrodef_xml="./data/carboxylprotons.xml"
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
        auto_fix_h=False,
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
        auto_fix_h=False,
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

def test_check_carboxyl_orientation(builder):

    builder.initializeTitrationSites(
        [1],
        add_hydrogen=True,
        auto_fix_h=False,
        verbose=False
    )

    report = builder.checkAndFixCarboxylHydrogenOrientation(
        fix=False,
        verbose=False
    )

    assert isinstance(report, dict)

    residue_report = report[1]

    assert "angles_deg" in residue_report
    assert "orientation" in residue_report


def test_fix_carboxyl_orientation(builder):

    builder.initializeTitrationSites(
        [1],
        add_hydrogen=True,
        auto_fix_h=False,
        verbose=False
    )

    topology = builder.modeller.topology
    positions = builder.modeller.positions

    atoms = {
        a.name: a
        for r in topology.residues()
        for a in r.atoms()
    }

    # intentionally break geometry
    i = atoms["HD11"].index
    j = atoms["HD12"].index

    tmp = positions[i]
    positions[i] = positions[j]
    positions[j] = tmp

    builder.modeller.positions = positions

    report = builder.checkAndFixCarboxylHydrogenOrientation(
        fix=True,
        verbose=False
    )

    residue_report = report[1]

    assert len(residue_report["swapped"]) > 0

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

    builder.addCarboxylSynAntiRestraints(system)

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

@pytest.mark.slow
def test_carboxyl_hydrogens_remain_in_basin(builder, cph_ff):
    """
    Verify that carboxyl dummy hydrogens remain in their
    initial syn/anti torsional basin when syn/anti restraints
    are applied.

    This test validates:

    1. Correct initial hydrogen placement
    2. Correct restraint assignment
    3. Stability of syn/anti basins during MD

    Convention used here:

        syn  ~ 180 deg
        anti ~   0 deg

    for the dihedral:

        CB/CG - CG/CD - O - H
    """

    # -------------------------------------------------
    # Build CpH system
    # -------------------------------------------------

    titration_sites = builder.initializeTitrationSites(
        [1],
        add_hydrogen=True,
        auto_fix_h=True,
        verbose=False,
    )

    topology = builder.getTopology()
    positions = builder.getPositions()

    system = cph_ff.createSystem(topology)

    builder.addCarboxylSynAntiRestraints(system)

    integrator = createCpHMDIntegrator()

    platform = mm.Platform.getPlatformByName("Reference")

    simulation = CpHSimulation(
        topology,
        system,
        integrator,
        titration_sites,
        platform,
    )

    simulation.context.setPositions(positions)

    # -------------------------------------------------
    # Set deprotonated state
    # -------------------------------------------------

    simulation.protonation.setState(0, 0)

    # -------------------------------------------------
    # Atom lookup
    # -------------------------------------------------

    residue = list(topology.residues())[1]

    atoms = {
        atom.name: atom.index
        for atom in residue.atoms()
    }

    oxygen_map = {
        "HD11": "OD1",
        "HD12": "OD1",
        "HD21": "OD2",
        "HD22": "OD2",
    }

    # -------------------------------------------------
    # Helpers
    # -------------------------------------------------

    def normalize(angle_deg):

        return ((angle_deg + 180.0) % 360.0) - 180.0

    def classify(angle_deg):
        """
        Current convention:

            syn  ~ 180 deg
            anti ~   0 deg
        """

        angle_deg = normalize(angle_deg)

        return "syn" if abs(angle_deg) > 90.0 else "anti"

    def get_angle(positions, hydrogen_name, oxygen_name):

        return _dihedral_deg(
            positions[atoms["CB"]],
            positions[atoms["CG"]],
            positions[atoms[oxygen_name]],
            positions[atoms[hydrogen_name]],
        )

    # -------------------------------------------------
    # Determine initial basin assignment
    # -------------------------------------------------

    state = simulation.context.getState(getPositions=True)

    pos = state.getPositions()

    initial_assignment = {}

    initial_angles = {}

    for H_name, O_name in oxygen_map.items():

        angle = normalize(
            get_angle(pos, H_name, O_name)
        )

        initial_angles[H_name] = angle

        initial_assignment[H_name] = classify(angle)

    # -------------------------------------------------
    # MD propagation
    # -------------------------------------------------

    failures = []

    # 10.000 * 100 * 2 fs = 20 ns
    n_blocks = 10000
    steps_per_block = 100

    for block in range(n_blocks):

        simulation.step(steps_per_block)

        state = simulation.context.getState(getPositions=True)

        pos = state.getPositions()

        for H_name, expected in initial_assignment.items():

            O_name = oxygen_map[H_name]

            angle = normalize(
                get_angle(pos, H_name, O_name)
            )

            observed = classify(angle)

            if observed != expected:

                failures.append(
                    {
                        "block": block,
                        "hydrogen": H_name,
                        "angle": angle,
                        "expected": expected,
                        "observed": observed,
                    }
                )

    # -------------------------------------------------
    # Diagnostics on failure only
    # -------------------------------------------------

    if failures:

        print("\nInitial carboxyl hydrogen geometries:")

        for H_name in oxygen_map:

            print(
                f"{H_name:5s}  "
                f"{initial_angles[H_name]:8.2f} deg   "
                f"{initial_assignment[H_name]}"
            )

        print("\nFirst 10 basin flips:")

        for failure in failures[:10]:

            print(
                f"block={failure['block']:5d}  "
                f"{failure['hydrogen']}  "
                f"angle={failure['angle']:8.2f}  "
                f"{failure['expected']} -> "
                f"{failure['observed']}"
            )

    # -------------------------------------------------
    # Final assertion
    # -------------------------------------------------

    assert len(failures) == 0, (
        f"Detected {len(failures)} carboxyl basin flips."
    )

@pytest.mark.slow
def test_carboxyl_hydrogens_flip_without_restraints(builder, cph_ff):
    """
    Verify that carboxyl dummy hydrogens are capable of
    changing syn/anti torsional basin when NO restraints
    are present.

    This is the complementary control test to
    `test_carboxyl_hydrogens_remain_in_basin`.

    Convention used here:

        syn  ~ 180 deg
        anti ~   0 deg
    """

    # -------------------------------------------------
    # Build CpH system
    # -------------------------------------------------

    titration_sites = builder.initializeTitrationSites(
        [1],
        add_hydrogen=True,
        auto_fix_h=True,
        verbose=False,
    )

    topology = builder.getTopology()
    positions = builder.getPositions()

    system = cph_ff.createSystem(topology)

    # IMPORTANT:
    # No syn/anti restraints added here

    integrator = createCpHMDIntegrator()

    platform = mm.Platform.getPlatformByName("Reference")

    simulation = CpHSimulation(
        topology,
        system,
        integrator,
        titration_sites,
        platform,
    )

    simulation.context.setPositions(positions)

    # -------------------------------------------------
    # Set deprotonated state
    # -------------------------------------------------

    simulation.protonation.setState(0, 0)

    # -------------------------------------------------
    # Atom lookup
    # -------------------------------------------------

    residue = list(topology.residues())[1]

    atoms = {
        atom.name: atom.index
        for atom in residue.atoms()
    }

    oxygen_map = {
        "HD11": "OD1",
        "HD12": "OD1",
        "HD21": "OD2",
        "HD22": "OD2",
    }

    # -------------------------------------------------
    # Helpers
    # -------------------------------------------------

    def normalize(angle_deg):

        return ((angle_deg + 180.0) % 360.0) - 180.0

    def classify(angle_deg):

        angle_deg = normalize(angle_deg)

        return "syn" if abs(angle_deg) > 90.0 else "anti"

    def get_angle(positions, hydrogen_name, oxygen_name):

        return _dihedral_deg(
            positions[atoms["CB"]],
            positions[atoms["CG"]],
            positions[atoms[oxygen_name]],
            positions[atoms[hydrogen_name]],
        )

    # -------------------------------------------------
    # Determine initial basin assignment
    # -------------------------------------------------

    state = simulation.context.getState(getPositions=True)

    pos = state.getPositions()

    initial_assignment = {}

    initial_angles = {}

    for H_name, O_name in oxygen_map.items():

        angle = normalize(
            get_angle(pos, H_name, O_name)
        )

        initial_angles[H_name] = angle

        initial_assignment[H_name] = classify(angle)

    # -------------------------------------------------
    # MD propagation
    # -------------------------------------------------

    flips = []
    # 10.000 * 100 * 2 fs = 20 ns
    n_blocks = 10000
    steps_per_block = 100

    for block in range(n_blocks):

        simulation.step(steps_per_block)

        state = simulation.context.getState(getPositions=True)

        pos = state.getPositions()

        for H_name, initial_basin in initial_assignment.items():

            O_name = oxygen_map[H_name]

            angle = normalize(
                get_angle(pos, H_name, O_name)
            )

            observed = classify(angle)

            if observed != initial_basin:

                flips.append(
                    {
                        "block": block,
                        "hydrogen": H_name,
                        "angle": angle,
                        "initial": initial_basin,
                        "observed": observed,
                    }
                )

    # -------------------------------------------------
    # Diagnostics
    # -------------------------------------------------

    print("\nInitial carboxyl hydrogen geometries:")

    for H_name in oxygen_map:

        print(
            f"{H_name:5s}  "
            f"{initial_angles[H_name]:8.2f} deg   "
            f"{initial_assignment[H_name]}"
        )

    print(f"\nTotal basin flips detected: {len(flips)}")

    if flips:

        print("\nFirst 10 basin flips:")

        for flip in flips[:10]:

            print(
                f"block={flip['block']:5d}  "
                f"{flip['hydrogen']}  "
                f"angle={flip['angle']:8.2f}  "
                f"{flip['initial']} -> "
                f"{flip['observed']}"
            )

    # -------------------------------------------------
    # Final assertion
    # -------------------------------------------------

    assert len(flips) > 0, (
        "No basin flips detected without restraints."
    )
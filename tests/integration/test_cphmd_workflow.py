import pytest
import numpy as np
from openmm import app, unit
from openmm import openmm as mm
from OpenCpH.cphforcefield import CpHForceField
from OpenCpH.cphsimulation import CpHSimulation
from OpenCpH.protonationbuilder import ProtonationBuilder

# -----------------------------
# Fixtures
# -----------------------------
@pytest.fixture
def small_peptide():
    pdb = app.PDBFile("tests/pdbs/ACE-ASP-NME_noH_testing.pdb")
    return pdb

@pytest.fixture
def cph_forcefield():
    ff = CpHForceField("data/amber10-constph.xml")
    return ff

@pytest.fixture
def simulation(small_peptide, cph_forcefield):
    system = cph_forcefield.createSystem(small_peptide.topology, nonbondedMethod=app.NoCutoff)
    integrator = mm.LangevinIntegrator(300*unit.kelvin, 1.0/unit.picoseconds, 0.002*unit.picoseconds)
    builder = ProtonationBuilder(cph_forcefield)
    builder.initialize_titration_sites([0], add_hydrogens=True)
    sim = CpHSimulation(small_peptide.topology, system, integrator, builder.titration_sites, platform=None)
    return sim

# -----------------------------
# 1. Protonation + Nonbonded Parameter Update
# -----------------------------
def test_protonation_updates_charges(simulation):
    old_charge, _, _ = simulation.nonbonded_force.getParticleParameters(0)
    simulation.setProtonationStateVector([1])
    new_charge, _, _ = simulation.nonbonded_force.getParticleParameters(0)
    assert old_charge != new_charge

# -----------------------------
# 2. Hydrogen Addition Integration
# -----------------------------
def test_hydrogen_addition_metadata(small_peptide, cph_forcefield):
    builder = ProtonationBuilder(cph_forcefield)
    builder.initialize_titration_sites([0], add_hydrogens=True, verbose=True)
    site = builder.titration_sites[0]
    assert any('H' in name for name in site.atom_names)

# -----------------------------
# 3. Multiple Titratable Sites
# -----------------------------
def test_multiple_titratable_sites(small_peptide, cph_forcefield):
    builder = ProtonationBuilder(cph_forcefield)
    builder.initialize_titration_sites([0], add_hydrogens=True)
    builder.initialize_titration_sites([1], add_hydrogens=True)
    assert len(builder.titration_sites) == 2

# -----------------------------
# 4. Round-Trip Protonation
# -----------------------------
def test_round_trip_protonation(simulation):
    original_charge, _, _ = simulation.nonbonded_force.getParticleParameters(0)
    simulation.setProtonationStateVector([1])
    simulation.setProtonationStateVector([0])
    final_charge, _, _ = simulation.nonbonded_force.getParticleParameters(0)
    assert np.isclose(original_charge, final_charge)

# -----------------------------
# 5. CpHForceField Integration
# -----------------------------
def test_forcefield_metadata(cph_forcefield):
    states = cph_forcefield.get_residue_states("ASP")
    assert len(states) > 0
    assert "atom_charges" in states[0]

# -----------------------------
# 6. Energy Calculation Sanity (vacuum)
# -----------------------------
def test_energy_change(simulation):
    simulation.context.setPositions(simulation.context.getState(getPositions=True).getPositions())
    e_before = simulation.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    simulation.setProtonationStateVector([1])
    e_after = simulation.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert e_before != e_after

import pytest
import numpy as np
from openmm import app, unit
from openmm import System, VerletIntegrator, Platform
from OpenCpH.cphsimulation import CpHSimulation
from OpenCpH.protonationbuilder import TitrationSite, ProtonationState

# Dummy objects for testing
class DummyContext:
    def __init__(self):
        self.parameters = {}

class DummyNonbondedForce:
    def __init__(self, num_particles):
        self._params = [(0.0, 0.0, 0.0)] * num_particles
    def getParticleParameters(self, idx):
        return self._params[idx]
    def setParticleParameters(self, idx, charge, sigma, epsilon):
        self._params[idx] = (charge, sigma, epsilon)
    def updateParametersInContext(self, context):
        pass

@pytest.fixture
def dummy_system():
    system = System()
    # Add 4 dummy particles
    for _ in range(4):
        system.addParticle(1.0)
    return system

@pytest.fixture
def dummy_titration_sites():
    # 2 atoms per site, 2 states each
    states = [
        ProtonationState(name="state0", charges=[-0.5, 0.5], lj_params=[{"sigma": None, "epsilon": None}]*2, reference_energy=0.0, proton_count=0),
        ProtonationState(name="state1", charges=[0.0, 0.0], lj_params=[{"sigma": None, "epsilon": None}]*2, reference_energy=0.0, proton_count=1)
    ]
    site = TitrationSite(residue_index=0, residue_name="ASP", atom_indices=[0,1], atom_names=["N","CA"], states=states, current_state=0)
    return [site]

@pytest.fixture
def dummy_simulation(dummy_system, dummy_titration_sites):
    integrator = VerletIntegrator(1.0*unit.femtoseconds)
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(topology=None, system=dummy_system, integrator=integrator, titration_sites=dummy_titration_sites, platform=platform)
    # Override nonbonded_force with dummy for testing
    sim.nonbonded_force = DummyNonbondedForce(num_particles=dummy_system.getNumParticles())
    sim.context = DummyContext()
    return sim

def test_setProtonationStateVector(dummy_simulation):
    sim = dummy_simulation
    # Initial charges
    old_charge, _, _ = sim.nonbonded_force.getParticleParameters(0)
    assert old_charge == 0.0

    # Set new state
    sim.setProtonationStateVector([1])
    # Check if charges updated
    new_charge, _, _ = sim.nonbonded_force.getParticleParameters(0)
    assert new_charge == 0.0  # matches ProtonationState charges[0] in state1

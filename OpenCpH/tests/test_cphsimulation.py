import pytest
import openmm as mm
from openmm import Platform, unit

from OpenCpH.cphsimulation import CpHSimulation
from OpenCpH.integrator import createCpHMDIntegrator
from OpenCpH.titration_data import ProtonationState, TitrationSite, Atom, NonBondedParams


def _charge(nonbonded_force, index):
    charge, _, _ = nonbonded_force.getParticleParameters(index)
    return charge.value_in_unit(unit.elementary_charge)


@pytest.fixture
def dummy_system():
    # 4 particles, each registered with a real NonbondedForce so that
    # CpHSimulation can locate it and OpenMM can build a valid Context.
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(4):
        system.addParticle(1.0)
        nonbonded.addParticle(0.0, 1.0, 0.0)
    system.addForce(nonbonded)
    return system


@pytest.fixture
def dummy_titration_sites():
    # 2 atoms per site, 2 states each
    state0 = ProtonationState(
        atoms=[
            Atom(name="N", index=0, nonbonded_params=NonBondedParams(charge=-0.5, sigma=1.0, epsilon=0.0)),
            Atom(name="CA", index=1, nonbonded_params=NonBondedParams(charge=0.5, sigma=1.0, epsilon=0.0)),
        ],
        reference_energy=0.0,
        proton_count=0,
    )
    state1 = ProtonationState(
        atoms=[
            Atom(name="N", index=0, nonbonded_params=NonBondedParams(charge=0.3, sigma=1.0, epsilon=0.0)),
            Atom(name="CA", index=1, nonbonded_params=NonBondedParams(charge=-0.3, sigma=1.0, epsilon=0.0)),
        ],
        reference_energy=0.0,
        proton_count=1,
    )
    site = TitrationSite(
        residue_index=0,
        residue_name="ASP",
        protonation_states=[state0, state1],
        current_state=0,
    )
    return [site]


@pytest.fixture
def dummy_simulation(dummy_system, dummy_titration_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    return CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform)


def test_setProtonationStateVector(dummy_simulation):
    sim = dummy_simulation

    # Initial charges come straight from the raw NonbondedForce (state 0
    # has not been pushed into the context yet).
    assert _charge(sim.nonbonded_force, 0) == pytest.approx(0.0)
    assert _charge(sim.nonbonded_force, 1) == pytest.approx(0.0)

    # Switch site 0 to state index 1
    sim.protonation.setStateVector([1])

    assert _charge(sim.nonbonded_force, 0) == pytest.approx(0.3)
    assert _charge(sim.nonbonded_force, 1) == pytest.approx(-0.3)
    assert sim.protonation.getState(0) == 1

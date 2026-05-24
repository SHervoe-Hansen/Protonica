import numpy as np
import pytest

from OpenCpH.titration_data import TitrationData, TitrationSite, ProtonationState, Atom, NonBondedParams


@pytest.fixture
def site() -> TitrationSite:
    # Mock titration site with two protonation states.
    # Added "index" to the mock atoms since the builder normally assigns them.
    state0 = ProtonationState(
        atoms=[
            Atom(name="A", index=0, nonbonded_params=NonBondedParams(charge=0.0, sigma=1.0, epsilon=0.0)),
            Atom(name="B", index=1, nonbonded_params=NonBondedParams(charge=0.1, sigma=1.0, epsilon=0.0)),
            Atom(name="C", index=2, nonbonded_params=NonBondedParams(charge=-0.1, sigma=1.0, epsilon=0.0))],
        reference_energy=0.0,
        proton_count=0
    )
    state1 = ProtonationState(
        atoms=[
            Atom(name="A", index=0, nonbonded_params=NonBondedParams(charge=0.1, sigma=1.0, epsilon=0.0)),
            Atom(name="B", index=1, nonbonded_params=NonBondedParams(charge=0.2, sigma=1.0, epsilon=0.0)),
            Atom(name="C", index=2, nonbonded_params=NonBondedParams(charge=-0.2, sigma=1.0, epsilon=0.0))],
        reference_energy=1.0,
        proton_count=1
    )

    # Notice: atom_indices and atom_names are removed from the constructor
    # as they are now derived dynamically by the dataclass methods!
    site = TitrationSite(
        residue_index=0,
        residue_name="TEST",
        protonation_states=[state0, state1],
        current_state=0
    )
    return site


def test_tiration_site(site: TitrationSite):
    # Test if atom index is correctly set using the new getter method
    for state in site.protonation_states:
        assert len(site.getAtomIndices()) == len(state.atoms)

    truth_0 = [0.0, 0.1, -0.1]
    truth_1 = [0.1, 0.2, -0.2]

    # Replaced map() with direct list evaluations for Python 3 assertions
    charges_0 = [atom.nonbonded_params.charge for atom in site.protonation_states[0].atoms]
    charges_1 = [atom.nonbonded_params.charge for atom in site.protonation_states[1].atoms]

    assert charges_0 == truth_0
    assert charges_1 == truth_1

    # Test if NonBondedParams are correctly set
    truth_sigma = [1.0, 1.0, 1.0]
    truth_epsilon = [0.0, 0.0, 0.0]

    sigmas_0 = [atom.nonbonded_params.sigma for atom in site.protonation_states[0].atoms]
    epsilons_0 = [atom.nonbonded_params.epsilon for atom in site.protonation_states[0].atoms]

    assert sigmas_0 == truth_sigma
    assert epsilons_0 == truth_epsilon
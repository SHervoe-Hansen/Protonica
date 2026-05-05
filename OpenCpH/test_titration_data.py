import numpy as np
import pytest

from OpenCpH.titration_data import TitrationData, TitrationSite, ProtonationState, Atom, NonBondedParams

@pytest.fixture
def site() -> TitrationSite:
    # Mock titration site with two protonation states
    state0 = ProtonationState(
        atoms=[
            Atom(name="A",nonbonded_params=NonBondedParams(charge=0.0,sigma=1.0,epsilon=0.0)),
            Atom(name="B",nonbonded_params=NonBondedParams(charge=0.1,sigma=1.0,epsilon=0.0)),
            Atom(name="C",nonbonded_params=NonBondedParams(charge=-0.1,sigma=1.0,epsilon=0.0))],
        reference_energy=0.0,
        proton_count=0
    )
    state1 = ProtonationState(
        atoms=[
            Atom(name="A",nonbonded_params=NonBondedParams(charge=0.1,sigma=1.0,epsilon=0.0)),
            Atom(name="B",nonbonded_params=NonBondedParams(charge=0.2,sigma=1.0,epsilon=0.0)),
            Atom(name="C",nonbonded_params=NonBondedParams(charge=-0.2,sigma=1.0,epsilon=0.0))],
        reference_energy=1.0,
        proton_count=1
    )
    site = TitrationSite(
        residue_index=0,
        residue_name="TEST",
        atom_indices=[0,1,2],
        atom_names=["A","B","C"],
        protonation_states=[state0, state1],
        current_state=0
    )
    return site


def assert_eq(x:float, y:float):
    assert x == y

def test_tiration_site(site: TitrationSite):
    
    # Test if atom index is correctly set
    for state in site.protonation_states:
        assert len(site.atom_indices) == len(state.atoms)
        
    truth_0 = [0.0, 0.1, -0.1]
    truth_1 = [0.1, 0.2, -0.2]

    # Test if state charges are correctly set
    map(assert_eq, truth_0, [atom.nonbonded_params.charge for atom in site.protonation_states[0].atoms])    
    map(assert_eq, truth_1, [atom.nonbonded_params.charge for atom in site.protonation_states[1].atoms])    
    
    # Test if NonBondedParams are correctly set
    
    truth_sigma = [1.0,1.0,1.0]
    truth_epsilon = [0.0,0.0,0.0]
    
    map(assert_eq, truth_sigma, [atom.nonbonded_params.sigma for atom in site.protonation_states[0].atoms])    
    map(assert_eq, truth_sigma, [atom.nonbonded_params.sigma for atom in site.protonation_states[1].atoms])    
    map(assert_eq, truth_epsilon, [atom.nonbonded_params.epsilon for atom in site.protonation_states[0].atoms])    
    map(assert_eq, truth_epsilon, [atom.nonbonded_params.epsilon for atom in site.protonation_states[1].atoms])  
    
    


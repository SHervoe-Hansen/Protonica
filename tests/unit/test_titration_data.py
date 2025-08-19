import numpy as np
import pytest
from OpenCpH.titration_data import TitrationData, TitrationSite, ProtonationState

@pytest.fixture
def single_titration_data():
    # Mock titration site with two protonation states
    state0 = ProtonationState(
        name="TEST_state0",
        charges=[0.0, 0.1, -0.1],
        lj_params=[{"sigma": None, "epsilon": None}]*3,
        reference_energy=0.0,
        proton_count=0
    )
    state1 = ProtonationState(
        name="TEST_state1",
        charges=[0.1, 0.2, -0.2],
        lj_params=[{"sigma": None, "epsilon": None}]*3,
        reference_energy=1.0,
        proton_count=1
    )
    site = TitrationSite(
        residue_index=0,
        residue_name="TEST",
        atom_indices=[0,1,2],
        atom_names=["A","B","C"],
        states=[state0, state1],
        current_state=0
    )
    tdata = TitrationData([site])
    return tdata

def test_build_metadata(single_titration_data):
    tdata = single_titration_data
    tdata.build_metadata()

    # atom_indices
    assert len(tdata.atom_indices) == 1
    assert tdata.atom_indices[0] == [0,1,2]

    # state_charges
    assert len(tdata.state_charges) == 1
    np.testing.assert_array_equal(tdata.state_charges[0][0], [0.0, 0.1, -0.1])
    np.testing.assert_array_equal(tdata.state_charges[0][1], [0.1, 0.2, -0.2])

    # state_LJ
    assert len(tdata.state_LJ) == 1
    assert len(tdata.state_LJ[0]) == 2
    for lj_dict in tdata.state_LJ[0][0]:
        assert lj_dict["sigma"] is None
        assert lj_dict["epsilon"] is None

def test_multiple_sites(single_titration_data):
    tdata = single_titration_data

    # Add a second site
    stateA = ProtonationState(
        name="TEST2_state0",
        charges=[0.5],
        lj_params=[{"sigma": None, "epsilon": None}],
        reference_energy=0.0,
        proton_count=0
    )
    site2 = TitrationSite(
        residue_index=1,
        residue_name="TEST2",
        atom_indices=[3],
        atom_names=["D"],
        states=[stateA],
        current_state=0
    )
    tdata.titration_sites.append(site2)
    tdata.build_metadata()

    assert len(tdata.atom_indices) == 2
    assert tdata.atom_indices[1] == [3]
    np.testing.assert_array_equal(tdata.state_charges[1][0], [0.5])

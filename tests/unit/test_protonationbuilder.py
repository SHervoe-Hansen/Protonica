import pytest
import numpy as np
from OpenCpH.protonationbuilder import ProtonationBuilder, TitrationSite, ProtonationState

class DummyResidue:
    def __init__(self, index, name, atoms):
        self.index = index
        self.name = name
        self._atoms = atoms

    def atoms(self):
        return self._atoms

class DummyAtom:
    def __init__(self, index, name):
        self.index = index
        self.name = name

class DummyForceField:
    def get_residue_states(self, res_name):
        if res_name == "ASP":
            return [
                {
                    "index": 0,
                    "g_k": 0.0,
                    "proton_count": 0,
                    "atom_charges": {"N": -0.4157, "CA": 0.0341}
                },
                {
                    "index": 1,
                    "g_k": 0.0,
                    "proton_count": 1,
                    "atom_charges": {"N": -0.4157, "CA": 0.0341}
                }
            ]
        return []

def test_build_titration_site_basic():
    atoms = [DummyAtom(0, "N"), DummyAtom(1, "CA")]
    residue = DummyResidue(1, "ASP", atoms)
    builder = ProtonationBuilder(forcefield=DummyForceField())
    
    site = builder._build_titration_site(residue)
    
    assert isinstance(site, TitrationSite)
    assert len(site.atom_indices) == 2
    assert site.atom_names == ["N", "CA"]
    assert len(site.states) == 2
    for state in site.states:
        assert isinstance(state, ProtonationState)
        assert len(state.charges) == 2
        assert all(lj["epsilon"] is None and lj["sigma"] is None for lj in state.lj_params)

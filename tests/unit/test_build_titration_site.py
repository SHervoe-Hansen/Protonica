import pytest
from OpenCpH.protonationbuilder import ProtonationBuilder, TitrationSite, ProtonationState

class DummyAtom:
    def __init__(self, index: int, name: str):
        self.index = index
        self.name = name

class DummyResidue:
    def __init__(self, index: int, name: str, atoms):
        self.index = index
        self.name = name
        self._atoms = atoms

    def atoms(self):
        return self._atoms

class DummyForceField:
    """Minimal fake forcefield for testing _build_titration_site."""
    def get_residue_states(self, name: str):
        if name != "ASP":
            return []
        return [
            {
                "index": 0,
                "g_k": 0.0,
                "proton_count": 0,
                "atom_charges": {"N": -0.4, "CA": 0.03}
            },
            {
                "index": 1,
                "g_k": 0.0,
                "proton_count": 1,
                "atom_charges": {"N": -0.4, "CA": 0.03}
            }
        ]

def test_build_titration_site_basic():
    atoms = [DummyAtom(0, "N"), DummyAtom(1, "CA")]
    residue = DummyResidue(1, "ASP", atoms)

    builder = ProtonationBuilder(
        pdb=None,
        forcefield=DummyForceField(),
        hydrodef_xml=None
    )

    site = builder._build_titration_site(residue)

    assert isinstance(site, TitrationSite)
    assert site.residue_index == 1
    assert site.residue_name == "ASP"
    assert site.atom_names == ["N", "CA"]

    assert len(site.states) == 2
    for st in site.states:
        assert isinstance(st, ProtonationState)
        assert len(st.charges) == 2
        assert all(lj["epsilon"] is None for lj in st.lj_params)
        assert all(lj["sigma"] is None for lj in st.lj_params)
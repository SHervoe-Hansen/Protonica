import pytest
from OpenCpH.cphforcefield import CpHForceField

# Minimal XML snippet for testing
TEST_XML = """
<ForceField>
    <Residue name="ASP">
        <Protons>
            <State index="0" g_k="0.0" proton_count="0">
                <Atom name="OD1" charge="-0.8"/>
                <Atom name="OD2" charge="-0.8"/>
            </State>
            <State index="1" g_k="1.0" proton_count="1">
                <Atom name="OD1" charge="-0.5"/>
                <Atom name="OD2" charge="-0.8"/>
                <Atom name="H" charge="0.3"/>
            </State>
        </Protons>
    </Residue>
</ForceField>
"""

@pytest.fixture
def xml_file(tmp_path):
    """Create a temporary XML file for testing."""
    file_path = tmp_path / "test_ff.xml"
    file_path.write_text(TEST_XML)
    return str(file_path)

def test_parse_protons(xml_file):
    """Test that CpHForceField correctly parses protonation states."""
    ff = CpHForceField(xml_file)
    states = ff.get_residue_states("ASP")
    assert len(states) == 2
    assert states[0]['proton_count'] == 0
    assert states[1]['proton_count'] == 1
    assert states[0]['atom_charges']['OD1'] == -0.8
    assert states[1]['atom_charges']['H'] == 0.3

def test_list_titratable_residues(xml_file):
    """Test that titratable residues are correctly listed."""
    ff = CpHForceField(xml_file)
    residues = ff.list_titratable_residues()
    assert "ASP" in residues

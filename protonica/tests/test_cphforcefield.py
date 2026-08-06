import os

import pytest
from protonica.cphforcefield import CpHForceField
from protonica.titration_data import ProtonationState

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
XML = os.path.join(_ROOT, "protonica", "data", "amber10-constph.xml")

# Minimal XML snippet for testing
TEST_XML_WITH_NONBONDED = """
<ForceField>
    <Residue name="ASP">
        <Protons>
            <State index="0" g_k="0.0" proton_count="0">
                <Atom name="OD1" charge="-0.8" epsilon="0.1" sigma="0.1"/>
                <Atom name="OD2" charge="-0.8" epsilon="0.1" sigma="0.1"/>
            </State>
            <State index="1" g_k="1.0" proton_count="1">
                <Atom name="OD1" charge="-0.5" epsilon="0.1" sigma="0.1"/>
                <Atom name="OD2" charge="-0.8" epsilon="0.1" sigma="0.1"/>
                <Atom name="H" charge="0.3" epsilon="0.1" sigma="0.1"/>
            </State>
        </Protons>
    </Residue>
</ForceField>
"""

@pytest.fixture
def xml_file(tmp_path):
    """Create a temporary XML file for testing."""
    file_path = tmp_path / "test_ff.xml"
    file_path.write_text(TEST_XML_WITH_NONBONDED)
    return str(file_path)

def test_parse_protons(xml_file):
    """Test that CpHForceField correctly parses protonation states."""
    ff = CpHForceField(xml_file)
    states = ff.getResidueStates("ASP")
    assert len(states) == 2
    assert states[0].proton_count == 0
    assert states[1].proton_count == 1
    assert states[0].atoms[0].nonbonded_params.charge == -0.8
    assert states[1].atoms[2].nonbonded_params.charge == 0.3

def test_list_titratable_residues(xml_file):
    """The listed titratable residues are exactly those with a <Protons> block in the XML."""
    ff = CpHForceField(xml_file)
    # The test fixture XML defines exactly one titratable residue (ASP).
    assert list(ff.listTitratableResidues()) == ["ASP"]


def test_get_states_returns_protonation_state_objects(xml_file):
    """getResidueStates returns ProtonationState objects (not dicts)."""
    ff = CpHForceField(xml_file)
    states = ff.getResidueStates("ASP")
    assert all(isinstance(s, ProtonationState) for s in states)


def test_get_states_unknown_residue_returns_empty(xml_file):
    ff = CpHForceField(xml_file)
    assert ff.getResidueStates("NOTARESIDUE") == []


def test_get_states_returns_an_independent_copy_each_call(xml_file):
    """Each call owns its states: a ProtonationState is mutable and written in place.

    assign_macrostates sets .macrostate and bindNonbondedExceptions fills .exceptions with
    indices belonging to one specific System, so handing out the stored objects would alias
    every site of a residue type onto one another -- the second site built would silently
    inherit (and overwrite) the first's labels, exceptions and atom indices.
    """
    ff = CpHForceField(xml_file)
    first = ff.getResidueStates("ASP")
    second = ff.getResidueStates("ASP")
    assert first is not second
    assert all(a is not b for a, b in zip(first, second))                  # states not shared
    assert all(a.atoms[0] is not b.atoms[0] for a, b in zip(first, second))  # nor their atoms

    # Mutate a caller's copy the way the real writers do, then confirm nothing leaked.
    first[0].macrostate = ("sentinel",)
    first[0].exceptions.append("sentinel")
    first[0].atoms[0].index = 12345
    first[0].atoms[0].nonbonded_params.charge = 99.0

    third = ff.getResidueStates("ASP")
    assert third[0].macrostate is None
    assert third[0].exceptions == []
    assert third[0].atoms[0].index != 12345
    assert third[0].atoms[0].nonbonded_params.charge == -0.8
    assert second[0].macrostate is None                                    # nor into a live handle
    assert ff.protonation_states["ASP"][0].macrostate is None              # nor the stored originals


# Protons atom with neither explicit sigma/epsilon nor a resolvable type default.
TEST_XML_MISSING_LJ = """
<ForceField>
    <Residue name="ASP">
        <Protons>
            <State index="0" g_k="0.0" proton_count="0">
                <Atom name="OD1" charge="-0.8"/>
            </State>
        </Protons>
    </Residue>
</ForceField>
"""


def test_missing_lj_parameters_raises(tmp_path):
    """A Protons atom with no LJ parameters and no default must raise a clear error."""
    path = tmp_path / "bad_ff.xml"
    path.write_text(TEST_XML_MISSING_LJ)
    with pytest.raises(ValueError, match="Missing sigma/epsilon"):
        CpHForceField(str(path))


# A Protons atom giving exactly one of sigma/epsilon (here sigma, no epsilon, no type default).
TEST_XML_HALF_LJ = """
<ForceField>
    <Residue name="ASP">
        <Protons>
            <State index="0" g_k="0.0" proton_count="0">
                <Atom name="OD1" charge="-0.8" sigma="0.1"/>
            </State>
        </Protons>
    </Residue>
</ForceField>
"""


def test_half_specified_lj_raises(tmp_path):
    # Exactly one of sigma/epsilon is a slip: refuse with a precise message rather than silently
    # using type defaults or the misleading "no explicit values" error.
    path = tmp_path / "half_ff.xml"
    path.write_text(TEST_XML_HALF_LJ)
    with pytest.raises(ValueError, match="sigma without epsilon"):
        CpHForceField(str(path))


# Two states whose index attributes disagree with document order (index="1" appears first).
TEST_XML_STATE_INDEX_OUT_OF_ORDER = """
<ForceField>
    <Residue name="ASP">
        <Protons>
            <State index="1" g_k="0.0" proton_count="0">
                <Atom name="OD1" charge="-0.8" sigma="0.1" epsilon="0.1"/>
            </State>
            <State index="0" g_k="0.0" proton_count="1">
                <Atom name="OD1" charge="-0.3" sigma="0.1" epsilon="0.1"/>
            </State>
        </Protons>
    </Residue>
</ForceField>
"""


def test_state_index_out_of_document_order_raises(tmp_path):
    # States are consumed positionally, so an index attribute disagreeing with document order is
    # rejected rather than silently binding the wrong g_k / proton_count.
    path = tmp_path / "reordered_ff.xml"
    path.write_text(TEST_XML_STATE_INDEX_OUT_OF_ORDER)
    with pytest.raises(ValueError, match="index"):
        CpHForceField(str(path))


# =========================================================
# Parsing of the real constant-pH force field
# =========================================================

def test_real_forcefield_parses_expected_residues():
    ff = CpHForceField(XML)
    titratable = ff.listTitratableResidues()
    for res in ("AS4", "GL4", "CYS", "LYS", "TYR", "HIP"):
        assert res in titratable, f"{res} missing from titratable residues"


def test_real_forcefield_as4_states_and_lj_resolution():
    """
    AS4 parses into 5 states, and every state atom has fully-resolved nonbonded
    parameters -- exercising the type-default sigma/epsilon fallback (the real XML's
    <Protons> atoms carry only a type, not explicit sigma/epsilon).
    """
    ff = CpHForceField(XML)
    states = ff.getResidueStates("AS4")
    assert len(states) == 5
    for state in states:
        for atom in state.atoms:
            nb = atom.nonbonded_params
            assert nb.charge is not None
            assert nb.sigma is not None and nb.sigma > 0.0
            assert nb.epsilon is not None


# =========================================================
# Malformed-XML edge cases: clear errors, not cryptic ones
# =========================================================

def _one_residue_xml(charge="-0.8", g_k="0.0", proton_count="0", atom_name='name="OD1"'):
    return f"""
<ForceField>
    <Residue name="ASP">
        <Protons>
            <State index="0" g_k="{g_k}" proton_count="{proton_count}">
                <Atom {atom_name} charge="{charge}" sigma="0.1" epsilon="0.1"/>
            </State>
        </Protons>
    </Residue>
</ForceField>
"""


def _write_ff(tmp_path, text, name="ff.xml"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def test_non_numeric_charge_raises(tmp_path):
    path = _write_ff(tmp_path, _one_residue_xml(charge="notanumber"))
    with pytest.raises(ValueError, match="charge.*not a valid number"):
        CpHForceField(path)


def test_non_numeric_g_k_raises(tmp_path):
    path = _write_ff(tmp_path, _one_residue_xml(g_k="lots"))
    with pytest.raises(ValueError, match="g_k.*not a valid number"):
        CpHForceField(path)


def test_non_numeric_proton_count_raises(tmp_path):
    path = _write_ff(tmp_path, _one_residue_xml(proton_count="two"))
    with pytest.raises(ValueError, match="proton_count.*not a valid integer"):
        CpHForceField(path)


def test_missing_charge_attribute_raises(tmp_path):
    # No charge attribute at all -> clear "missing" error, not a None/KeyError crash.
    xml = _one_residue_xml().replace('charge="-0.8" ', "")
    path = _write_ff(tmp_path, xml)
    with pytest.raises(ValueError, match="Required attribute 'charge' is missing"):
        CpHForceField(path)


def test_missing_atom_name_raises(tmp_path):
    path = _write_ff(tmp_path, _one_residue_xml(atom_name=""))  # <Atom charge=.../> no name
    with pytest.raises(ValueError, match="Required attribute 'name' is missing"):
        CpHForceField(path)


_DUPLICATE_RESIDUE_XML = """
<ForceField>
    <Residue name="ASP">
        <Protons>
            <State index="0" g_k="0.0" proton_count="0">
                <Atom name="OD1" charge="-0.8" sigma="0.1" epsilon="0.1"/>
            </State>
        </Protons>
    </Residue>
    <Residue name="ASP">
        <Protons>
            <State index="0" g_k="9.9" proton_count="1">
                <Atom name="OD1" charge="-0.2" sigma="0.1" epsilon="0.1"/>
            </State>
        </Protons>
    </Residue>
</ForceField>
"""


def test_duplicate_residue_definition_warns_and_last_wins(tmp_path):
    path = _write_ff(tmp_path, _DUPLICATE_RESIDUE_XML)
    with pytest.warns(UserWarning, match="Duplicate <Protons> definition for residue 'ASP'"):
        ff = CpHForceField(path)
    states = ff.getResidueStates("ASP")
    assert len(states) == 1
    assert states[0].proton_count == 1  # the later definition overrode the earlier one

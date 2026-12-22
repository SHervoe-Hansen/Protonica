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


# ---------------------------------------------------------------------------
# loadFile reads protonation states, as the constructor does (it loads through loadFile)
#
# The constructor used to parse <Protons> itself, from the files it was given, and loadFile was
# OpenMM's: a file loaded afterwards gave its templates and none of its states, without a word. The
# per-state bonded terms were derived from a second force field read again from the constructor's
# files, so a parameter file loaded later reached the System and not the states.
# ---------------------------------------------------------------------------

import copy                                    # noqa: E402
import io                                      # noqa: E402
import pickle                                  # noqa: E402
import warnings                                # noqa: E402
import xml.etree.ElementTree as ET             # noqa: E402

from openmm import app                         # noqa: E402

from protonica.cphforcefield import _dataDirectories   # noqa: E402

_DATA = os.path.join(_ROOT, "protonica", "data")
FF19SB = os.path.join(_DATA, "ff19SB-constph.xml")


def _hip_overlay(tmp_path, with_protons=True):
    """amber10's HIP as a template of override level 1 with another backbone N charge, in a file
    of its own; with its states (the first g_k changed too), or without a <Protons> block."""
    root = ET.parse(XML).getroot()
    residue = next(r for r in root.find("Residues").findall("Residue") if r.get("name") == "HIP")
    residue.set("override", "1")
    template_n = next(a for a in residue.findall("Atom") if a.get("name") == "N")
    charge = float(template_n.get("charge")) - 0.05
    template_n.set("charge", repr(charge))
    protons = residue.find("Protons")
    if with_protons:
        protons.findall("State")[0].set("g_k", "111.0")
        for state in protons.findall("State"):
            next(a for a in state.findall("Atom") if a.get("name") == "N").set("charge", repr(charge))
    else:
        residue.remove(protons)
    forcefield = ET.Element("ForceField")
    ET.SubElement(forcefield, "Residues").append(residue)
    path = tmp_path / ("hip_states.xml" if with_protons else "hip_plain.xml")
    ET.ElementTree(forcefield).write(str(path))
    return str(path), charge


def test_loadFile_reads_the_protonation_states():
    constructed = CpHForceField(XML)
    loaded = CpHForceField("tip3p.xml")
    assert loaded.listTitratableResidues() == []
    loaded.loadFile(XML)
    assert len(loaded.listTitratableResidues()) == 14
    assert loaded.listTitratableResidues() == constructed.listTitratableResidues()
    for name in constructed.listTitratableResidues():
        assert loaded.getResidueStates(name) == constructed.getResidueStates(name)


def test_the_constructor_reads_each_file_once():
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # no "Duplicate <Protons> definition"
        forcefield = CpHForceField(XML, "tip3p.xml")
    assert len(forcefield.listTitratableResidues()) == 14
    assert "HOH" in forcefield._templates


def test_the_states_do_not_depend_on_how_the_files_were_handed_over():
    """ff19SB, whose states carry derived bonded terms and families, with its water: everything in
    the constructor, the water loaded afterwards, and the water first."""
    together = CpHForceField(FF19SB, "amber19/opc.xml")
    water_later = CpHForceField(FF19SB)
    water_later.loadFile("amber19/opc.xml")
    water_first = CpHForceField("amber19/opc.xml")
    water_first.loadFile(FF19SB)
    assert together.getResidueStates("CYS")[0].torsions          # the terms are derived
    for other in (water_later, water_first):
        assert other.listTitratableResidues() == together.listTitratableResidues()
        assert other.protonation_families == together.protonation_families
        for name in ("HIP", "CYS", "NALA"):
            assert other.getResidueStates(name) == together.getResidueStates(name)


def test_a_parameter_file_loaded_later_reaches_the_per_state_bonded_terms(tmp_path):
    """A torsion defined for the thiol by a file loaded after the constructor is in the System the
    force field builds, so it has to be in the terms derived for the states as well: they replace
    the System's when the residue is titrated."""
    modification = tmp_path / "thiol_torsion.xml"
    modification.write_text(
        '<ForceField>\n <PeriodicTorsionForce>\n'
        '  <Proper class1="protein-H1" class2="protein-2C" class3="protein-SH" class4="protein-HS" '
        'k1="5.0" periodicity1="3" phase1="0.0"/>\n </PeriodicTorsionForce>\n</ForceField>\n')
    quadruple = {("HB2", "CB", "SG", "HG"), ("HG", "SG", "CB", "HB2")}

    def thiol_torsion(forcefield):
        return [sorted((term.periodicity, round(term.k, 4)) for term in state.torsions
                       if tuple(term.atoms) in quadruple)
                for state in forcefield.getResidueStates("CYS")]

    forcefield = CpHForceField(FF19SB)
    before = thiol_torsion(forcefield)                  # derived once, before the file comes
    assert before[0] and all(k != 5.0 for state in before for _periodicity, k in state)
    forcefield.loadFile(str(modification))
    after = thiol_torsion(forcefield)
    assert after == thiol_torsion(CpHForceField(FF19SB, str(modification)))
    assert all(state == [(3, 5.0)] for state in after)


@pytest.mark.parametrize("order", ["base first", "overlay first", "overlay loaded later"])
def test_the_states_of_a_residue_follow_the_template_in_force(tmp_path, order):
    """Where two files define a residue, OpenMM keeps the template of the higher override level
    whatever the order. The states have to be that template's, not those of the file read last."""
    overlay, charge = _hip_overlay(tmp_path)
    if order == "base first":
        forcefield = CpHForceField(XML, overlay)
    elif order == "overlay first":
        forcefield = CpHForceField(overlay, XML)
    else:
        forcefield = CpHForceField(XML)
        assert forcefield.getResidueStates("HIP")[0].reference_energy != 111.0
        forcefield.loadFile(overlay)
    template = forcefield._templates["HIP"]
    assert template.overrideLevel == 1
    assert template.atoms[template.atomIndices["N"]].parameters["charge"] == pytest.approx(charge)
    states = forcefield.getResidueStates("HIP")
    assert states[0].reference_energy == 111.0
    for state in states:
        assert next(a.nonbonded_params.charge for a in state.atoms if a.name == "N") == pytest.approx(charge)
    assert len(forcefield.listTitratableResidues()) == 14


@pytest.mark.parametrize("one_call", [True, False])
def test_a_template_overridden_without_states_takes_the_states_away(tmp_path, one_call):
    plain, _charge = _hip_overlay(tmp_path, with_protons=False)
    with pytest.warns(UserWarning, match="HIP.*protonation states"):
        if one_call:
            forcefield = CpHForceField(XML, plain)
        else:
            forcefield = CpHForceField(XML)
            forcefield.loadFile(plain)
    assert forcefield.getResidueStates("HIP") == []
    assert "HIP" not in forcefield.listTitratableResidues()
    assert len(forcefield.listTitratableResidues()) == 13


def test_included_files_are_read(tmp_path):
    wrapper = tmp_path / "wrapper.xml"
    wrapper.write_text(f'<ForceField>\n <Include file="{XML}"/>\n</ForceField>\n')
    assert len(CpHForceField(str(wrapper)).listTitratableResidues()) == 14


@pytest.mark.parametrize("kind", ["text file", "binary file", "StringIO"])
def test_open_files_are_read(kind):
    def handle():
        if kind == "StringIO":
            with open(XML) as source:
                return io.StringIO(source.read())
        return open(XML, "r" if kind == "text file" else "rb")

    with handle() as stream:
        constructed = CpHForceField(stream)
    loaded = CpHForceField("tip3p.xml")
    with handle() as stream:
        loaded.loadFile(stream)
    for forcefield in (constructed, loaded):
        assert len(forcefield.listTitratableResidues()) == 14
        # The shipped force field is recognized by its content, also when it comes as a stream.
        assert forcefield.getResidueStates("AS4") == CpHForceField(XML).getResidueStates("AS4")


def test_a_stream_that_is_not_the_shipped_force_field_claims_no_file():
    forcefield = CpHForceField("tip3p.xml")
    forcefield.loadFile(io.StringIO(TEST_XML_WITH_NONBONDED))
    assert [state.source for state in forcefield.getResidueStates("ASP")] == ["<open file>"] * 2


def test_a_template_generator_may_load_a_file_while_a_system_is_built():
    """OpenMM's template generators call forcefield.loadFile(stream) from inside createSystem."""
    ffxml = ('<ForceField><AtomTypes><Type name="zz-X" class="zz-X" element="Xe" mass="131.29"/></AtomTypes>'
             '<Residues><Residue name="ZZZ"><Atom name="X1" type="zz-X" charge="0.0"/></Residue></Residues>'
             '<NonbondedForce coulomb14scale="0.8333333333333334" lj14scale="0.5">'
             '<UseAttributeFromResidue name="charge"/><Atom type="zz-X" sigma="0.4" epsilon="0.9"/>'
             '</NonbondedForce></ForceField>')

    def generator(forcefield, residue):
        if residue.name != "ZZZ":
            return False
        forcefield.loadFile(io.StringIO(ffxml))
        return True

    forcefield = CpHForceField(FF19SB)
    forcefield.registerTemplateGenerator(generator)
    topology = app.Topology()
    topology.addAtom("X1", app.element.xenon, topology.addResidue("ZZZ", topology.addChain()))
    assert forcefield.createSystem(topology).getNumParticles() == 1
    states = forcefield.getResidueStates("HIP")          # derived after the generator's load
    assert len(states) == 3 and states[0].torsions


def test_a_resname_prefix_is_carried_by_the_states():
    forcefield = CpHForceField("tip3p.xml")
    forcefield.loadFile(XML, resname_prefix="P_")
    names = forcefield.listTitratableResidues()
    assert len(names) == 14
    assert all(name.startswith("P_") and name in forcefield._templates for name in names)


def test_states_that_cannot_be_read_leave_the_states_as_they_were(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text('<ForceField><Residue name="XXX"><Protons><State index="0" g_k="0.0" proton_count="0">'
                   '<Atom name="A" charge="0.0"/></State></Protons></Residue></ForceField>')
    forcefield = CpHForceField(XML)
    before = {name: forcefield.getResidueStates(name) for name in forcefield.listTitratableResidues()}
    with pytest.raises(ValueError, match="Missing sigma/epsilon"):
        forcefield.loadFile(str(bad))
    assert {name: forcefield.getResidueStates(name)
            for name in forcefield.listTitratableResidues()} == before
    forcefield.loadFile("tip3p.xml")                     # and the force field is still usable
    assert len(forcefield.listTitratableResidues()) == 14


def test_the_bundled_force_fields_load_by_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert len(CpHForceField("amber10-constph.xml", "tip3p.xml").listTitratableResidues()) == 14
    assert "AS4" in CpHForceField("ff19SB-constph.xml").listTitratableResidues()
    later = CpHForceField("tip3p.xml")
    later.loadFile("amber10-constph.xml")
    assert len(later.listTitratableResidues()) == 14
    with pytest.raises(ValueError, match="Could not locate file"):      # OpenMM's own error
        CpHForceField("no-such-force-field.xml")

    # A file of that name in the working directory comes first, as for any OpenMM force field.
    (tmp_path / "amber10-constph.xml").write_text(TEST_XML_WITH_NONBONDED)
    assert CpHForceField("amber10-constph.xml").listTitratableResidues() == ["ASP"]


def test_no_bundled_force_field_shares_its_name_with_one_of_openmm():
    """Protonica's directory is searched last, so a bundled file must not be shadowed by OpenMM's."""
    for name in os.listdir(_DATA):
        if name.endswith(".xml"):
            assert not any(os.path.isfile(os.path.join(directory, name))
                           for directory in _dataDirectories()[:-1]), name


def test_a_force_field_copies_and_pickles():
    forcefield = CpHForceField(XML)
    for clone in (copy.deepcopy(forcefield), pickle.loads(pickle.dumps(forcefield))):
        clone.loadFile("tip3p.xml")
        assert "HOH" in clone._templates
        assert clone.getResidueStates("HIP") == forcefield.getResidueStates("HIP")
    assert "HOH" not in forcefield._templates


def test_a_derivation_that_failed_is_tried_again(monkeypatch):
    """The residue used to be marked as derived before the derivation ran, so a failure left its
    states without bonded terms for every later request, and nothing said so."""
    forcefield = CpHForceField(FF19SB)
    derive = CpHForceField._deriveBondedTerms
    calls = []

    def fails_once(self, res_name):
        calls.append(res_name)
        if len(calls) == 1:
            raise RuntimeError("interrupted")
        return derive(self, res_name)

    monkeypatch.setattr(CpHForceField, "_deriveBondedTerms", fails_once)
    with pytest.raises(RuntimeError):
        forcefield.getResidueStates("CYS")
    assert forcefield.getResidueStates("CYS")[0].torsions
    assert calls == ["CYS", "CYS"]

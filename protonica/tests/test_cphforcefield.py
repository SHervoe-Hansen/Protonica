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
def xmlFile(tmp_path):
    """Create a temporary XML file for testing."""
    file_path = tmp_path / "test_ff.xml"
    file_path.write_text(TEST_XML_WITH_NONBONDED)
    return str(file_path)

def test_parse_protons(xmlFile):
    """Test that CpHForceField correctly parses protonation states."""
    ff = CpHForceField(xmlFile)
    states = ff.getResidueStates("ASP")
    assert len(states) == 2
    assert states[0].protonCount == 0
    assert states[1].protonCount == 1
    assert states[0].atoms[0].nonbondedParams.charge == -0.8
    assert states[1].atoms[2].nonbondedParams.charge == 0.3

def test_list_titratable_residues(xmlFile):
    """The listed titratable residues are exactly those with a <Protons> block in the XML."""
    ff = CpHForceField(xmlFile)
    # The test fixture XML defines exactly one titratable residue (ASP).
    assert list(ff.listTitratableResidues()) == ["ASP"]


def test_get_states_returns_protonation_state_objects(xmlFile):
    """getResidueStates returns ProtonationState objects (not dicts)."""
    ff = CpHForceField(xmlFile)
    states = ff.getResidueStates("ASP")
    assert all(isinstance(s, ProtonationState) for s in states)


def test_get_states_unknown_residue_returns_empty(xmlFile):
    ff = CpHForceField(xmlFile)
    assert ff.getResidueStates("NOTARESIDUE") == []


def test_get_states_returns_an_independent_copy_each_call(xmlFile):
    """Each call owns its states: a ProtonationState is mutable and written in place.

    assignMacrostates sets .macrostate and bindNonbondedExceptions fills .exceptions with
    indices belonging to one specific System, so handing out the stored objects would alias
    every site of a residue type onto one another -- the second site built would silently
    inherit (and overwrite) the first's labels, exceptions and atom indices.
    """
    ff = CpHForceField(xmlFile)
    first = ff.getResidueStates("ASP")
    second = ff.getResidueStates("ASP")
    assert first is not second
    assert all(a is not b for a, b in zip(first, second))                  # states not shared
    assert all(a.atoms[0] is not b.atoms[0] for a, b in zip(first, second))  # nor their atoms

    # Mutate a caller's copy the way the real writers do, then confirm nothing leaked.
    first[0].macrostate = ("sentinel",)
    first[0].exceptions.append("sentinel")
    first[0].atoms[0].index = 12345
    first[0].atoms[0].nonbondedParams.charge = 99.0

    third = ff.getResidueStates("ASP")
    assert third[0].macrostate is None
    assert third[0].exceptions == []
    assert third[0].atoms[0].index != 12345
    assert third[0].atoms[0].nonbondedParams.charge == -0.8
    assert second[0].macrostate is None                                    # nor into a live handle
    assert ff.protonationStates["ASP"][0].macrostate is None              # nor the stored originals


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
            nb = atom.nonbondedParams
            assert nb.charge is not None
            assert nb.sigma is not None and nb.sigma > 0.0
            assert nb.epsilon is not None


# =========================================================
# Malformed-XML edge cases: clear errors, not cryptic ones
# =========================================================

def _one_residue_xml(charge="-0.8", g_k="0.0", protonCount="0", atom_name='name="OD1"'):
    return f"""
<ForceField>
    <Residue name="ASP">
        <Protons>
            <State index="0" g_k="{g_k}" proton_count="{protonCount}">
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
    path = _write_ff(tmp_path, _one_residue_xml(protonCount="two"))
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
    assert states[0].protonCount == 1  # the later definition overrode the earlier one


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
import pathlib                                 # noqa: E402
import pickle                                  # noqa: E402
import shutil                                  # noqa: E402
import threading                               # noqa: E402
import warnings                                # noqa: E402
import xml.etree.ElementTree as ET             # noqa: E402

import openmm as mm                            # noqa: E402
from openmm import app                         # noqa: E402
from openmm import unit as u                   # noqa: E402

import protonica                               # noqa: E402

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
        assert other.protonationFamilies == together.protonationFamilies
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
        assert forcefield.getResidueStates("HIP")[0].referenceEnergy != 111.0
        forcefield.loadFile(overlay)
    template = forcefield._templates["HIP"]
    assert template.overrideLevel == 1
    assert template.atoms[template.atomIndices["N"]].parameters["charge"] == pytest.approx(charge)
    states = forcefield.getResidueStates("HIP")
    assert states[0].referenceEnergy == 111.0
    for state in states:
        assert next(a.nonbondedParams.charge for a in state.atoms if a.name == "N") == pytest.approx(charge)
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


def test_a_bundled_force_field_is_recognized_when_it_comes_as_a_stream():
    # By its content, as from a path: every bundled constant-pH file, not the shipped one alone.
    bundled = os.path.join(os.path.dirname(XML), "ff19SB-constph.xml")
    forcefield = CpHForceField("tip3p.xml")
    with open(bundled, "rb") as stream:
        forcefield.loadFile(stream)
    assert {state.source for state in forcefield.getResidueStates("TYR")} == {"ff19SB-constph.xml"}
    with open(XML, encoding="utf-8") as stream:
        shipped = CpHForceField(stream)
    assert {state.source for state in shipped.getResidueStates("TYR")} == {"amber10-constph.xml"}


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
    # (This file gives the base method nothing to register; the tests after it do.)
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

    def fails_once(self, resName):
        calls.append(resName)
        if len(calls) == 1:
            raise RuntimeError("interrupted")
        return derive(self, resName)

    monkeypatch.setattr(CpHForceField, "_deriveBondedTerms", fails_once)
    with pytest.raises(RuntimeError):
        forcefield.getResidueStates("CYS")
    assert forcefield.getResidueStates("CYS")[0].torsions
    assert calls == ["CYS", "CYS"]


# ---------------------------------------------------------------------------
# What the review of the loadFile override found
#
# A load registers templates in the base method and reads their states afterwards. Where the two
# could come apart, the states described a template that was not in force: a load that failed half
# way, states on a <Residue> element OpenMM does not read, a template registered directly, a path
# the base method could read and the override could not, parameters another file redefined.
# ---------------------------------------------------------------------------

def _summary(forcefield):
    """What a failed load must leave alone."""
    return ({name: template.overrideLevel for name, template in forcefield._templates.items()},
            sorted(forcefield._atomTypes),
            {name: forcefield.getResidueStates(name) for name in forcefield.listTitratableResidues()})


def test_a_load_that_fails_in_a_protons_block_is_undone(tmp_path):
    """The base method has registered the file's templates by the time a <Protons> block turns out
    unreadable. Left there, the overlay's template would be in force with the states of the one it
    replaced, and the corrected file would be refused for its override level."""
    good, _charge = _hip_overlay(tmp_path)
    bad = tmp_path / "hip_bad.xml"
    text = open(good).read()
    assert text.count('g_k="111.0"') == 1
    bad.write_text(text.replace('g_k="111.0"', 'g_k="not a number"'))

    forcefield = CpHForceField(XML)
    before = _summary(forcefield)
    with pytest.raises(ValueError, match="g_k"):
        forcefield.loadFile(str(bad))
    assert forcefield._templates["HIP"].overrideLevel == 0
    assert _summary(forcefield) == before
    forcefield.loadFile(good)                              # so the corrected file loads
    assert forcefield._templates["HIP"].overrideLevel == 1
    assert forcefield.getResidueStates("HIP")[0].referenceEnergy == 111.0


def test_a_load_the_base_method_gives_up_on_part_way_is_undone(tmp_path):
    """Two files in one call, the second of which OpenMM refuses after it has registered the
    first: a template of the same name at the same override level."""
    good, _charge = _hip_overlay(tmp_path)
    again = tmp_path / "hip_again.xml"
    shutil.copy(good, again)
    forcefield = CpHForceField(XML)
    before = _summary(forcefield)
    with pytest.raises(ValueError, match="same override level"):
        forcefield.loadFile((good, str(again)))
    assert _summary(forcefield) == before
    forcefield.loadFile("tip3p.xml")                       # and it goes on working
    assert "HOH" in forcefield._templates and len(forcefield.listTitratableResidues()) == 14


def _hip_outside_residues(tmp_path, with_protons):
    """amber10's HIP element with another first g_k, directly under <ForceField>: where OpenMM
    reads no template from it."""
    root = ET.parse(XML).getroot()
    residue = next(r for r in root.find("Residues").findall("Residue") if r.get("name") == "HIP")
    residue.set("override", "1")
    if with_protons:
        residue.find("Protons").findall("State")[0].set("g_k", "222.0")
    else:
        residue.remove(residue.find("Protons"))
    forcefield = ET.Element("ForceField")
    forcefield.append(residue)
    path = tmp_path / ("hip_outside.xml" if with_protons else "hip_outside_plain.xml")
    ET.ElementTree(forcefield).write(str(path))
    return str(path)


def test_states_outside_residues_do_not_shadow_a_template(tmp_path):
    forcefield = CpHForceField(XML)
    before = _summary(forcefield)
    with pytest.raises(ValueError, match="outside <Residues>"):
        forcefield.loadFile(_hip_outside_residues(tmp_path, with_protons=True))
    assert _summary(forcefield) == before
    # Without a <Protons> block such an element says nothing here, as it says nothing to OpenMM:
    # it used to take the states of the template in force away.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        forcefield.loadFile(_hip_outside_residues(tmp_path, with_protons=False))
    assert _summary(forcefield) == before


_PLAIN_ACID = """
<ForceField>
  <AtomTypes>
    <Type name="acid-O" class="acid-O" element="O" mass="15.999"/>
    <Type name="acid-H" class="acid-H" element="H" mass="1.008"/>
  </AtomTypes>
  <Residues>
    <Residue name="ACD">
      <Atom name="O1" type="acid-O" charge="-0.8"/>
      <Atom name="H1" type="acid-H" charge="0.0"/>
      <Bond atomName1="O1" atomName2="H1"/>{protons}
    </Residue>
  </Residues>
  <HarmonicBondForce>
    <Bond class1="acid-O" class2="acid-H" length="0.1" k="1000.0"/>
  </HarmonicBondForce>
  <NonbondedForce coulomb14scale="0.8333" lj14scale="0.5">
    <UseAttributeFromResidue name="charge"/>
    <Atom type="acid-O" sigma="0.31" epsilon="0.41"/>
    <Atom type="acid-H" sigma="0.10" epsilon="0.05"/>
  </NonbondedForce>
</ForceField>
"""
_ACID_PROTONS = """
      <Protons>
        <State index="0" g_k="{g_k}" proton_count="0">
          <Atom name="O1" charge="-0.8"/><Atom name="H1" charge="0.0"/>
        </State>
        <State index="1" g_k="0.0" proton_count="1">
          <Atom name="O1" charge="-0.5"/><Atom name="H1" charge="0.4"/>
        </State>
      </Protons>"""
_ACID_STATES_ONLY = '<ForceField><Residue name="ACD">' + _ACID_PROTONS.replace(
    "/>", ' sigma="0.2" epsilon="0.2"/>').format(g_k="5.0") + "</Residue></ForceField>"


@pytest.mark.parametrize("template_has_states", [True, False])
def test_a_template_takes_the_place_of_states_read_without_one(tmp_path, template_has_states):
    """A file of states and nothing else is read for a residue without a template. When the
    template arrives, its own element decides, whatever the override levels."""
    forcefield = CpHForceField(_write_ff(tmp_path, _ACID_STATES_ONLY, "states_only.xml"))
    assert forcefield.getResidueStates("ACD")[0].referenceEnergy == 5.0
    template = _write_ff(tmp_path, _PLAIN_ACID.format(
        protons=_ACID_PROTONS.format(g_k="7.0") if template_has_states else ""), "template.xml")
    if template_has_states:
        with warnings.catch_warnings():
            warnings.simplefilter("error")                 # a replacement, not a duplicate
            forcefield.loadFile(template)
        assert forcefield.getResidueStates("ACD")[0].referenceEnergy == 7.0
        assert forcefield.getResidueStates("ACD")[0].atoms[0].nonbondedParams.sigma == 0.31
    else:
        with pytest.warns(UserWarning, match="loses its protonation states"):
            forcefield.loadFile(template)
        assert forcefield.listTitratableResidues() == []
    # The other way round, the template is there first and the states-only file is refused.
    other = CpHForceField(template)
    with pytest.raises(ValueError, match="outside <Residues>"):
        other.loadFile(_write_ff(tmp_path, _ACID_STATES_ONLY, "states_only_again.xml"))


def test_a_template_registered_directly_takes_the_states_of_the_one_it_replaces():
    forcefield = CpHForceField(XML)
    template = copy.deepcopy(forcefield._templates["HIP"])
    template.overrideLevel = 1
    with pytest.warns(UserWarning, match="registered directly"):
        forcefield.registerResidueTemplate(template)
    assert "HIP" not in forcefield.listTitratableResidues()
    assert forcefield.getResidueStates("HIP") == []
    forcefield.loadFile("tip3p.xml")                       # a later, unrelated load is not disturbed
    assert len(forcefield.listTitratableResidues()) == 13

    # A template for a name without one, and one that loses to the template in force, change nothing.
    forcefield = CpHForceField(XML)
    lower = copy.deepcopy(forcefield._templates["AS4"])
    lower.overrideLevel = -1
    new = copy.deepcopy(forcefield._templates["AS4"])
    new.name = "AS4-COPY"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        forcefield.registerResidueTemplate(lower)
        forcefield.registerResidueTemplate(new)
    assert len(forcefield.listTitratableResidues()) == 14


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_path_that_can_be_read_only_once_is_read(tmp_path):
    """A pipe (or the /dev/fd/N of a shell's process substitution) is a path and not a regular
    file. The base method read it, and nothing was left for the states: templates and no word."""
    pipe = str(tmp_path / "forcefield.pipe")
    os.mkfifo(pipe)
    with open(XML, "rb") as handle:
        data = handle.read()

    def write():
        with open(pipe, "wb") as out:
            out.write(data)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        forcefield = CpHForceField(pipe)
    finally:
        writer.join(timeout=30)
    assert len(forcefield.listTitratableResidues()) == 14
    assert forcefield.getResidueStates("HIP") == CpHForceField(XML).getResidueStates("HIP")


def test_a_bundled_force_field_loads_from_a_path_object(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    forcefield = CpHForceField(pathlib.Path("amber10-constph.xml"), pathlib.Path("tip3p.xml"))
    assert len(forcefield.listTitratableResidues()) == 14 and "HOH" in forcefield._templates
    assert CpHForceField(pathlib.Path(XML)).getResidueStates("HIP") == forcefield.getResidueStates("HIP")


def test_a_file_in_a_registered_data_directory_loads_by_name(tmp_path, monkeypatch):
    """What an ``openmm.forcefielddir`` entry point adds: a directory OpenMM looks names up in."""
    from openmm.app import forcefield as openmm_forcefield
    registered = tmp_path / "registered"
    registered.mkdir()
    overlay, _charge = _hip_overlay(registered)
    directories = list(openmm_forcefield._getDataDirectories())
    monkeypatch.setattr(openmm_forcefield, "_getDataDirectories", lambda: directories + [str(registered)])
    monkeypatch.chdir(tmp_path)
    forcefield = CpHForceField("amber10-constph.xml", os.path.basename(overlay))
    state = forcefield.getResidueStates("HIP")[0]
    assert state.referenceEnergy == 111.0 and state.source == os.path.abspath(overlay)


def test_an_error_in_an_open_file_names_the_file(tmp_path):
    path = tmp_path / "broken.xml"
    path.write_text("<ForceField><Residues>")
    with open(path) as handle, pytest.raises(Exception, match="broken.xml"):
        CpHForceField(handle)


def test_lennard_jones_parameters_another_file_redefines_reach_the_states(tmp_path):
    """The states take a type's parameters from the force field as it stands, which is what
    createSystem uses, and then they are no longer the states of their own file alone."""
    from openmm import NonbondedForce, unit

    acid = _write_ff(tmp_path, _PLAIN_ACID.format(protons=_ACID_PROTONS.format(g_k="0.0")), "acid.xml")
    redefined = _write_ff(tmp_path, """
<ForceField>
  <NonbondedForce coulomb14scale="0.8333" lj14scale="0.5">
    <UseAttributeFromResidue name="charge"/>
    <Atom type="acid-O" sigma="0.35" epsilon="0.50"/>
  </NonbondedForce>
</ForceField>""", "redefined.xml")

    def oxygen(forcefield):
        topology = app.Topology()
        residue = topology.addResidue("ACD", topology.addChain())
        first = topology.addAtom("O1", app.element.oxygen, residue)
        topology.addBond(first, topology.addAtom("H1", app.element.hydrogen, residue))
        system = forcefield.createSystem(topology)
        nonbonded = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
        _charge, sigma, epsilon = nonbonded.getParticleParameters(0)
        in_system = (sigma.value_in_unit(unit.nanometer), epsilon.value_in_unit(unit.kilojoule_per_mole))
        state = forcefield.getResidueStates("ACD")[0]
        params = state.atoms[0].nonbondedParams
        return in_system, (params.sigma, params.epsilon), state.source

    def sources(forcefield):
        return sorted({state.source for state in forcefield.getResidueStates("ACD")})

    # Alone, and with the other file loaded first (the type's last definition is the acid's own):
    # the file's parameters, and states that are the file's.
    for forcefield in (CpHForceField(acid), CpHForceField(redefined, acid)):
        in_system, in_state, source = oxygen(forcefield)
        assert in_system == in_state == (0.31, 0.41)
        assert source == os.path.abspath(acid) and sources(forcefield) == [source]
    # With the other file loaded after it, in one call or two: the redefined parameters, in the
    # System and in the states alike, and a source that says so.
    later = CpHForceField(acid)
    later.loadFile(redefined)
    for forcefield in (CpHForceField(acid, redefined), later):
        in_system, in_state, source = oxygen(forcefield)
        assert in_system == in_state == (0.35, 0.50)
        assert source.startswith(os.path.abspath(acid)) and "acid-O from another file" in source
        assert sources(forcefield) == [source]


def test_a_derivation_that_fails_part_way_leaves_no_terms_behind(monkeypatch):
    forcefield = CpHForceField(FF19SB)
    read = CpHForceField._readBondedTerms
    calls = []

    def fails_on_the_second_state(system, topology, residue, state):
        read(system, topology, residue, state)
        calls.append(state)
        if len(calls) == 2:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(CpHForceField, "_readBondedTerms", staticmethod(fails_on_the_second_state))
    with pytest.raises(RuntimeError):
        forcefield.getResidueStates("CYS")
    assert calls[0].torsions                               # the first state's terms had been read
    assert all(not state.torsions and not state.bonds for state in forcefield.protonationStates["CYS"])
    assert all(state.torsions for state in forcefield.getResidueStates("CYS"))     # and again, whole


def test_a_prefixed_residue_whose_states_change_types_says_why_it_cannot_be_derived():
    forcefield = CpHForceField("tip3p.xml")
    forcefield.loadFile(FF19SB, resname_prefix="P_")
    with pytest.raises(NotImplementedError, match="resname_prefix"):
        forcefield.getResidueStates("P_CYS")


# ---------------------------------------------------------------------------
# What the review of those fixes found: the copy a load takes must not get in the way
# ---------------------------------------------------------------------------

def _unreadable_states(tmp_path):
    bad = tmp_path / "unreadable.xml"
    bad.write_text('<ForceField><Residue name="XXX"><Protons><State index="0" g_k="0.0" proton_count="0">'
                   '<Atom name="A" charge="0.0"/></State></Protons></Residue></ForceField>')
    return str(bad)


def test_a_template_generator_stays_the_callers_own_object(tmp_path):
    """A generator is often a method of an object with caches and locks of its own (those of
    openmmforcefields are). The copy a load takes leaves it alone: a lock cannot be copied, and a
    copy put back after a failed load would no longer be the object the caller goes on using."""
    class Generator:
        def __init__(self):
            self.lock = threading.Lock()
            self.asked = []

        def generate(self, forcefield, residue):
            self.asked.append(residue.name)
            return False

    generator = Generator()
    forcefield = CpHForceField(XML)
    forcefield.registerTemplateGenerator(generator.generate)
    forcefield.loadFile("tip3p.xml")
    assert "HOH" in forcefield._templates and len(forcefield.listTitratableResidues()) == 14
    # A load that registers a template and then fails is still undone, lock or no lock ...
    good, _charge = _hip_overlay(tmp_path)
    bad = tmp_path / "hip_bad.xml"
    bad.write_text(open(good).read().replace('g_k="111.0"', 'g_k="not a number"'))
    with pytest.raises(ValueError, match="g_k") as failure:
        forcefield.loadFile(str(bad))
    assert forcefield._templates["HIP"].overrideLevel == 0
    assert not getattr(failure.value, "__notes__", [])
    # ... and the generator is the caller's object still.
    assert [g.__self__ for g in forcefield._templateGenerators] == [generator]


def test_a_residue_template_that_is_there_twice_is_refused_with_the_files_that_hold_it():
    """OpenMM names the template alone. The water files of its amber14 folder hold the cerium ion, CE, which
    is the name of a nucleotide of amber10, and nothing in the refusal says what the two have to do with it."""
    def notes(load):
        with pytest.raises(ValueError, match="Residue template .* already exists") as failure:
            load()
        return failure.value.__notes__

    (note,) = notes(lambda: CpHForceField("amber10-constph.xml", "amber14/tip3p.xml"))
    assert note == ("CE is a residue template of amber10-constph.xml and of amber14/tip3p.xml. With amber10-constph.xml "
                    "go the water files of OpenMM's top folder, such as tip3p.xml, and ions_jc_tip3p.xml for the ions.")
    (note,) = notes(lambda: CpHForceField(XML).loadFile("amber14/tip3p.xml"))
    assert note.startswith("CE is a residue template of amber14/tip3p.xml and of a file loaded before. With amber10")
    # The advice is for that one clash; a file that another one includes is named as well.
    assert notes(lambda: CpHForceField("ff19SB-constph.xml", "amber19-all.xml")) == [
        "ALA is a residue template of ff19SB-constph.xml and of amber19/protein.ff19SB.xml."]
    assert notes(lambda: CpHForceField("spce.xml").loadFile(("tip3p.xml", "tip3p.xml"), resname_prefix="X")) == [
        "XHOH is a residue template of tip3p.xml and of tip3p.xml."]


def test_a_force_field_no_copy_can_be_taken_of_still_loads(tmp_path):
    """OpenMM's AMOEBA parameters cannot be copied, for one. Such a force field is loaded without
    the way back, and a load that fails says what that means."""
    forcefield = CpHForceField(XML)
    forcefield.something_uncopyable = threading.Lock()
    forcefield.loadFile("tip3p.xml")
    assert "HOH" in forcefield._templates and len(forcefield.listTitratableResidues()) == 14
    with pytest.raises(ValueError, match="Missing sigma/epsilon") as failure:
        forcefield.loadFile(_unreadable_states(tmp_path))
    assert any("could not be undone" in note for note in getattr(failure.value, "__notes__", []))
    assert forcefield._loading is False


def test_amoeba_loads_a_second_file():
    forcefield = CpHForceField("amoeba2018.xml")
    forcefield.loadFile("amoeba2018_gk.xml")
    assert forcefield.listTitratableResidues() == []


def test_a_path_object_resolves_its_includes_as_the_base_method_does(tmp_path, monkeypatch):
    """OpenMM looks for an included file next to the including one only when that is given as a
    str. The states have to be read from the file OpenMM loaded, so a path object goes on as one."""
    folder = tmp_path / "d"
    folder.mkdir()
    (folder / "main.xml").write_text('<ForceField><Include file="inc.xml"/></ForceField>')
    (folder / "inc.xml").write_text(_PLAIN_ACID.format(protons=_ACID_PROTONS.format(g_k="7.0")))
    # A file of the same name in the working directory: another template, and no states.
    (tmp_path / "inc.xml").write_text(_PLAIN_ACID.format(protons="").replace('charge="-0.8"', 'charge="-0.3"'))
    monkeypatch.chdir(tmp_path)
    for main in (pathlib.Path("d/main.xml"), "d/main.xml"):
        forcefield = CpHForceField(main)
        assert forcefield._templates["ACD"].atoms[0].parameters["charge"] == -0.8
        assert forcefield.getResidueStates("ACD")[0].referenceEnergy == 7.0


def test_a_template_registered_for_states_read_without_one_has_to_fit_them(tmp_path):
    template = CpHForceField(_write_ff(tmp_path, _PLAIN_ACID.format(protons=""), "template.xml"))._templates["ACD"]

    fits = CpHForceField(_write_ff(tmp_path, _ACID_STATES_ONLY, "states_only.xml"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fits.registerResidueTemplate(copy.deepcopy(template))
    assert fits.listTitratableResidues() == ["ACD"]

    other = copy.deepcopy(template)
    other.atoms[1].name = "HX"
    does_not_fit = CpHForceField(_write_ff(tmp_path, _ACID_STATES_ONLY, "states_only_again.xml"))
    with pytest.warns(UserWarning, match="names atoms its protonation states do not describe"):
        does_not_fit.registerResidueTemplate(other)
    assert does_not_fit.listTitratableResidues() == []
    # ... each of them every atom of the template: one atom more, and one less, is another residue
    longer = copy.deepcopy(template)
    longer.addAtom(copy.deepcopy(template.atoms[1]))
    longer.atoms[2].name = "H2"
    shorter = CpHForceField(_write_ff(tmp_path, _PLAIN_ACID.format(protons="").replace(
        '<Atom name="H1" type="acid-H" charge="0.0"/>', "").replace('<Bond atomName1="O1" atomName2="H1"/>', ""),
        "shorter.xml"))._templates["ACD"]
    for k, (registered, reason) in enumerate(((longer, "names atoms its protonation states do not describe"),
                                             (shorter, "lacks atoms that its protonation states name"))):
        forcefield = CpHForceField(_write_ff(tmp_path, _ACID_STATES_ONLY, f"states_only_{k}.xml"))
        with pytest.warns(UserWarning, match=rf"Residue 'ACD' loses its protonation states: a template registered "
                                             rf"directly \(override level 0\) {reason}\."):
            forcefield.registerResidueTemplate(registered)
        assert forcefield.listTitratableResidues() == []
    # ... and one state that does not describe an atom of the template is enough for the first reason
    uneven = _ACID_STATES_ONLY.replace('<Atom name="H1" charge="0.4" sigma="0.2" epsilon="0.2"/>', "")
    assert uneven != _ACID_STATES_ONLY
    forcefield = CpHForceField(_write_ff(tmp_path, uneven, "states_uneven.xml"))
    with pytest.warns(UserWarning, match=r"\(override level 0\) names atoms its protonation states do not describe\."):
        forcefield.registerResidueTemplate(copy.deepcopy(template))
    assert forcefield.listTitratableResidues() == []


def test_a_state_names_every_atom_of_its_template_and_no_other(tmp_path):
    # Each state gives every atom of the residue the charge it has in that state. An atom that a
    # state left out would keep the template's charge in it, whatever the other states say of the
    # atom, and the simulation could not tell a site of such states from one that does not fit its
    # residue.
    whole = _ACID_PROTONS.format(g_k="0.0")
    part = whole.replace('<Atom name="O1" charge="-0.5"/><Atom name="H1" charge="0.4"/>',
                         '<Atom name="O1" charge="-0.5"/>')
    more = whole.replace('<Atom name="H1" charge="0.0"/>',
                         '<Atom name="H1" charge="0.0"/><Atom name="H2" charge="0.0" sigma="0.1" epsilon="0.0"/>')
    # ... and each atom once: of two entries for one atom the second would be the one written
    twice = whole.replace('<Atom name="O1" charge="-0.5"/><Atom name="H1" charge="0.4"/>',
                          '<Atom name="O1" charge="-0.5"/><Atom name="H1" charge="0.4"/><Atom name="O1" charge="9.0"/>')
    assert whole not in (part, more, twice)
    for k, (protons, message) in enumerate((
            (twice, r"Residue 'ACD' state 1 names the atom 'O1' twice\. A state gives each atom of its residue "
                    r"one charge\.$"),
            (part, r"Residue 'ACD' state 1 does not name the atoms \['H1'\] of the residue's template \(override "
                   r"level 0\)\. Every state names every atom of its residue, with the charge the atom has in "
                   r"that state, also where the charge is the same in each\.$"),
            (more, r"Residue 'ACD' state 0 names atoms \['H2'\] that the residue's template \(override level 0\) "
                   r"does not have\.$"))):
        with pytest.raises(ValueError, match=message):
            CpHForceField(_write_ff(tmp_path, _PLAIN_ACID.format(protons=protons), f"refused_{k}.xml"))
        # ... and a force field that is asked to load such a file afterwards is left as it was
        forcefield = CpHForceField(_write_ff(tmp_path, _PLAIN_ACID.format(protons=whole), f"whole_{k}.xml"))
        with pytest.raises(ValueError, match=message.replace("level 0", "level 1")):
            forcefield.loadFile(_write_ff(tmp_path, _PLAIN_ACID.format(protons=protons).replace(
                '<Residue name="ACD">', '<Residue name="ACD" override="1">'), f"over_{k}.xml"))
        assert [a.name for a in forcefield.getResidueStates("ACD")[1].atoms] == ["O1", "H1"]
    # the shipped force fields hold to it
    for name in ("ff19SB-constph.xml", "amber10-constph.xml"):
        shipped = CpHForceField(name)
        for residue in shipped.listTitratableResidues():
            atoms = {atom.name for atom in shipped._templates[residue].atoms}
            assert all({atom.name for atom in state.atoms} == atoms for state in shipped.getResidueStates(residue))


def test_bonds_that_a_file_gives_by_the_numbers_of_the_atoms_are_read_too(tmp_path):
    # OpenMM's older Amber files have them so, amber99sbildn.xml and those of its time: a titratable residue
    # added to one of them needs the bonds for the terms of its states.
    root = ET.parse(os.path.join(os.path.dirname(protonica.__file__), "data", "ff19SB-constph.xml")).getroot()
    for residue in root.find("Residues"):
        number = {atom.get("name"): str(i) for i, atom in enumerate(residue.findall("Atom"))}
        for bond in residue.findall("Bond"):
            bond.attrib = {"from": number[bond.get("atomName1")], "to": number[bond.get("atomName2")]}
        for bond in residue.findall("ExternalBond"):
            bond.attrib = {"from": number[bond.get("atomName")]}
    ET.ElementTree(root).write(tmp_path / "numbered.xml")
    numbered, named = CpHForceField(str(tmp_path / "numbered.xml")), CpHForceField("ff19SB-constph.xml")
    for residue in ("AS4", "CYS"):
        for one, other in zip(numbered.getResidueStates(residue), named.getResidueStates(residue), strict=True):
            assert one.torsions and one.cmap is not None
            assert ([one.atoms, one.bonds, one.angles, one.torsions, repr(one.cmap)]
                    == [other.atoms, other.bonds, other.angles, other.torsions, repr(other.cmap)])


@pytest.mark.parametrize("name, template, proton", [("ASP", "ASH", "HD2"), ("GLU", "GLH", "HE2")])
def test_an_acid_whose_template_gives_its_proton_no_charge_is_refused(name, template, proton):
    # The ASH and GLH of amber10-constph.xml are the deprotonated residues with a proton of charge zero.
    given = app.PDBFile(os.path.join(_DATA, "pdbs", f"ACE-{name}-NME.pdb"))
    acid = app.Modeller(given.topology, given.positions)
    acid.addHydrogens(pH=2.0, platform=mm.Platform.getPlatformByName("Reference"))
    assert proton in {a.name for a in acid.topology.atoms()}

    def charge(forcefield, topology):
        system = forcefield.createSystem(topology)                         # (which its forces live as long as)
        force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        return sum(force.getParticleParameters(i)[0]._value for i in range(system.getNumParticles()))

    amber10 = CpHForceField("amber10-constph.xml")
    message = (rf"do not titrate: {name} 2\. This force field's residue templates of them \(ASH and GLH\) give that "
               r"proton no charge, so that each would be simulated with the charge -1")
    with pytest.raises(ValueError, match=message):
        amber10.createSystem(acid.topology)
    with pytest.raises(ValueError, match=message):                        # a template that the caller names is the same
        amber10.createSystem(acid.topology, residueTemplates={list(acid.topology.residues())[1]: template})
    with pytest.raises(ValueError, match=message):                        # and Modeller builds its Systems by it
        app.Modeller(acid.topology, acid.positions).addSolvent(amber10, padding=0.5 * u.nanometer)
    assert charge(amber10, given.topology) == pytest.approx(-1.0, abs=1e-4)                   # deprotonated it is fine
    # not of a force field that has the acids, nor of this one with the charges of its templates put right
    ff19SB = CpHForceField("ff19SB-constph.xml")
    assert charge(ff19SB, acid.topology) == pytest.approx(0.0, abs=1e-4)
    charges = {a.name: a.parameters["charge"] for a in ff19SB._templates[template].atoms}
    residue = next(r for r in ET.parse(XML).getroot().find("Residues") if r.get("name") == template)
    residue.set("override", "1")
    for atom in residue.findall("Atom"):
        atom.set("charge", str(charges[atom.get("name")]))
    root = ET.Element("ForceField")
    ET.SubElement(root, "Residues").append(residue)
    corrected = CpHForceField(XML, io.StringIO(ET.tostring(root, encoding="unicode")))
    assert charge(corrected, acid.topology) == pytest.approx(0.0, abs=1e-4)


def test_the_templates_of_the_residues_may_come_as_a_list(monkeypatch):
    # So they do from OpenMM 8.2, in the order of the residues: every createSystem() asked such a list for its items().
    given = app.PDBFile(os.path.join(_DATA, "pdbs", "ACE-ASP-NME.pdb")).topology
    amber10 = CpHForceField("amber10-constph.xml")
    for name in ("ASP", "ASH"):
        found = [amber10._templates[residue] for residue in ("ACE", name, "NME")]
        for kind in (list, lambda templates: dict(zip(given.residues(), templates))):
            monkeypatch.setattr(app.ForceField, "_matchAllResiduesToTemplates",
                                lambda self, data, topology, *rest, **named: kind(found))
            for asked in (lambda: amber10._matchAllResiduesToTemplates(None, given, {}, False),
                          lambda: amber10._matchAllResiduesToTemplates(None, topology=given, residueTemplates={})):
                if name == "ASP":
                    assert asked() == kind(found)
                else:
                    with pytest.raises(ValueError, match="do not titrate: ASP 2\\. "):
                        asked()


def test_of_many_acids_whose_protons_have_no_charge_five_are_named():
    given = app.PDBFile(os.path.join(_DATA, "pdbs", "ACE-ASP-NME.pdb"))
    acid = app.Modeller(given.topology, given.positions)
    acid.addHydrogens(pH=2.0, platform=mm.Platform.getPlatformByName("Reference"))
    many = app.Modeller(acid.topology, acid.positions)
    for _ in range(6):
        many.add(acid.topology, acid.positions)
    for chain, letter in zip(many.topology.chains(), "ABCDEFG"):
        chain.id = letter
    with pytest.raises(ValueError, match="do not titrate: ASP 2 of chain A, ASP 2 of chain B, ASP 2 of chain C, "
                                         "ASP 2 of chain D, ASP 2 of chain E and 2 more\\. "):
        CpHForceField("amber10-constph.xml").createSystem(many.topology)

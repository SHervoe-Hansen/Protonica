import dataclasses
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
    """Test that CpHForceField parses protonation states correctly."""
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
    # The XML of the fixture defines exactly one titratable residue (ASP).
    assert list(ff.listTitratableResidues()) == ["ASP"]


def test_get_states_returns_protonation_state_objects(xmlFile):
    """getResidueStates returns ProtonationState objects (not dicts)."""
    ff = CpHForceField(xmlFile)
    states = ff.getResidueStates("ASP")
    assert all(isinstance(s, ProtonationState) for s in states)


def test_get_states_of_unknown_residue_is_empty(xmlFile):
    ff = CpHForceField(xmlFile)
    assert ff.getResidueStates("NOTARESIDUE") == []


def test_returned_states_are_cached_and_immutable(xmlFile):
    # All sites of a residue type start with the same states, so a change to one would change all.
    ff = CpHForceField(xmlFile)
    first, second = ff.getResidueStates("ASP"), ff.getResidueStates("ASP")
    assert first and all(a is b for a, b in zip(first, second))
    for thing, name, value in ((first[0], "macrostate", ("sentinel",)), (first[0], "exceptions", ("sentinel",)),
                               (first[0].atoms[0], "index", 12345), (first[0].atoms[0].nonbondedParams, "charge", 99.0)):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(thing, name, value)
    # The returned list belongs to the caller.
    first.clear()
    assert ff.getResidueStates("ASP") == second and isinstance(ff.protonationStates["ASP"], tuple)


# A Protons atom with neither explicit sigma/epsilon nor a type default.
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
    """A Protons atom without LJ parameters and without a default must raise a clear error."""
    path = tmp_path / "bad_ff.xml"
    path.write_text(TEST_XML_MISSING_LJ)
    with pytest.raises(ValueError, match="Missing sigma/epsilon"):
        CpHForceField(str(path))


# A Protons atom with only one of sigma/epsilon, here sigma without epsilon and no type default.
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
    # Giving only one of sigma/epsilon is a mistake. It must be refused with a precise message, not
    # replaced by type defaults or reported with the misleading "no explicit values" error.
    path = tmp_path / "half_ff.xml"
    path.write_text(TEST_XML_HALF_LJ)
    with pytest.raises(ValueError, match="sigma without epsilon"):
        CpHForceField(str(path))


# Two states whose index attributes do not follow the document order (index="1" comes first).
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
    # States are used by their position. An index attribute that disagrees with the document order
    # is therefore rejected, so that a wrong g_k or proton_count is never assigned silently.
    path = tmp_path / "reordered_ff.xml"
    path.write_text(TEST_XML_STATE_INDEX_OUT_OF_ORDER)
    with pytest.raises(ValueError, match="index"):
        CpHForceField(str(path))


# =========================================================
# Parsing of the real constant-pH force field
# =========================================================

def test_shipped_force_field_has_expected_residues():
    ff = CpHForceField(XML)
    titratable = ff.listTitratableResidues()
    for res in ("AS4", "GL4", "CYS", "LYS", "TYR", "HIP"):
        assert res in titratable, f"{res} missing from titratable residues"


def test_shipped_as4_states_have_full_nonbonded_params():
    """
    AS4 is parsed into 5 states, and every atom of each state has complete nonbonded parameters.

    The <Protons> atoms of the real XML have only a type and no explicit sigma/epsilon, so this
    tests the fallback to the type defaults.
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
# Malformed XML gives clear errors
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
    # A missing charge attribute gives a clear "missing" error, not a None or KeyError crash.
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


def test_duplicate_protons_block_warns_and_last_one_wins(tmp_path):
    path = _write_ff(tmp_path, _DUPLICATE_RESIDUE_XML)
    with pytest.warns(UserWarning, match="Duplicate <Protons> definition for residue 'ASP'"):
        ff = CpHForceField(path)
    states = ff.getResidueStates("ASP")
    assert len(states) == 1
    assert states[0].protonCount == 1  # the later definition replaced the earlier one


# ---------------------------------------------------------------------------
# loadFile reads protonation states, like the constructor, which loads through loadFile
#
# A file that is loaded after the constructor must provide its states as well as its templates. The
# bonded terms of each state are derived from the whole force field, so a parameter file that is
# loaded later must reach the states and not only the System.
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
    """Write amber10's HIP to its own file as a template of override level 1.

    The backbone N charge is changed. The file has its states, with the first g_k changed too, or no
    <Protons> block."""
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


def test_loadfile_reads_protonation_states():
    constructed = CpHForceField(XML)
    loaded = CpHForceField("tip3p.xml")
    assert loaded.listTitratableResidues() == []
    loaded.loadFile(XML)
    assert len(loaded.listTitratableResidues()) == 14
    assert loaded.listTitratableResidues() == constructed.listTitratableResidues()
    for name in constructed.listTitratableResidues():
        assert loaded.getResidueStates(name) == constructed.getResidueStates(name)


def test_constructor_reads_each_file_once():
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # no "Duplicate <Protons> definition" warning
        forcefield = CpHForceField(XML, "tip3p.xml")
    assert len(forcefield.listTitratableResidues()) == 14
    assert "HOH" in forcefield._templates


def test_states_do_not_depend_on_how_files_are_loaded():
    """Check ff19SB, whose states have derived bonded terms and families, together with its water.

    The three cases are both files in the constructor, the water loaded afterwards and the water
    loaded first."""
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


def test_later_parameter_file_updates_state_bonded_terms(tmp_path):
    """A torsion that a later file defines for the thiol is in the System that the force field
    builds.

    It must therefore also be in the terms derived for the states, because these replace the terms
    of the System when the residue is titrated."""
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
    before = thiol_torsion(forcefield)                  # derived once, before the file is loaded
    assert before[0] and all(k != 5.0 for state in before for _periodicity, k in state)
    forcefield.loadFile(str(modification))
    after = thiol_torsion(forcefield)
    assert after == thiol_torsion(CpHForceField(FF19SB, str(modification)))
    assert all(state == [(3, 5.0)] for state in after)


@pytest.mark.parametrize("order", ["base first", "overlay first", "overlay loaded later"])
def test_states_follow_active_template(tmp_path, order):
    """If two files define a residue, OpenMM keeps the template with the higher override level in
    any order.

    The states must belong to that template, not to the file that was read last."""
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
def test_override_without_states_removes_states(tmp_path, one_call):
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
        # The shipped force field is recognized by its content, also when it is given as a stream.
        assert forcefield.getResidueStates("AS4") == CpHForceField(XML).getResidueStates("AS4")


def test_bundled_force_field_is_recognized_from_stream():
    # Every bundled constant-pH file is recognized by its content, as from a path, not only the
    # shipped one.
    bundled = os.path.join(os.path.dirname(XML), "ff19SB-constph.xml")
    forcefield = CpHForceField("tip3p.xml")
    with open(bundled, "rb") as stream:
        forcefield.loadFile(stream)
    assert {state.source for state in forcefield.getResidueStates("TYR")} == {"ff19SB-constph.xml"}
    with open(XML, encoding="utf-8") as stream:
        shipped = CpHForceField(stream)
    assert {state.source for state in shipped.getResidueStates("TYR")} == {"amber10-constph.xml"}


def test_other_stream_is_not_recognized_as_bundled():
    forcefield = CpHForceField("tip3p.xml")
    forcefield.loadFile(io.StringIO(TEST_XML_WITH_NONBONDED))
    assert [state.source for state in forcefield.getResidueStates("ASP")] == ["<open file>"] * 2


def test_template_generator_can_load_file_in_create_system():
    """OpenMM's template generators call forcefield.loadFile(stream) from within createSystem."""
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
    states = forcefield.getResidueStates("HIP")          # derived after the load by the generator
    assert len(states) == 3 and states[0].torsions


def test_resname_prefix_applies_to_states():
    forcefield = CpHForceField("tip3p.xml")
    forcefield.loadFile(XML, resname_prefix="P_")
    names = forcefield.listTitratableResidues()
    assert len(names) == 14
    assert all(name.startswith("P_") and name in forcefield._templates for name in names)


def test_invalid_states_leave_states_unchanged(tmp_path):
    # The base method has nothing to register from this file. The following tests use files where it
    # does.
    bad = tmp_path / "bad.xml"
    bad.write_text('<ForceField><Residue name="XXX"><Protons><State index="0" g_k="0.0" proton_count="0">'
                   '<Atom name="A" charge="0.0"/></State></Protons></Residue></ForceField>')
    forcefield = CpHForceField(XML)
    before = {name: forcefield.getResidueStates(name) for name in forcefield.listTitratableResidues()}
    with pytest.raises(ValueError, match="Missing sigma/epsilon"):
        forcefield.loadFile(str(bad))
    assert {name: forcefield.getResidueStates(name)
            for name in forcefield.listTitratableResidues()} == before
    forcefield.loadFile("tip3p.xml")                     # the force field is still usable
    assert len(forcefield.listTitratableResidues()) == 14


def test_bundled_force_fields_load_by_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert len(CpHForceField("amber10-constph.xml", "tip3p.xml").listTitratableResidues()) == 14
    assert "AS4" in CpHForceField("ff19SB-constph.xml").listTitratableResidues()
    later = CpHForceField("tip3p.xml")
    later.loadFile("amber10-constph.xml")
    assert len(later.listTitratableResidues()) == 14
    with pytest.raises(ValueError, match="Could not locate file"):      # the error of OpenMM itself
        CpHForceField("no-such-force-field.xml")

    # A file of that name in the working directory takes precedence, as with any OpenMM force field.
    (tmp_path / "amber10-constph.xml").write_text(TEST_XML_WITH_NONBONDED)
    assert CpHForceField("amber10-constph.xml").listTitratableResidues() == ["ASP"]


def test_bundled_file_names_do_not_clash_with_openmm():
    """The directory of Protonica is searched last, so OpenMM must not have a file with the same
    name."""
    for name in os.listdir(_DATA):
        if name.endswith(".xml"):
            assert not any(os.path.isfile(os.path.join(directory, name))
                           for directory in _dataDirectories()[:-1]), name


def test_force_field_can_be_copied_and_pickled():
    forcefield = CpHForceField(XML)
    for clone in (copy.deepcopy(forcefield), pickle.loads(pickle.dumps(forcefield))):
        clone.loadFile("tip3p.xml")
        assert "HOH" in clone._templates
        assert clone.getResidueStates("HIP") == forcefield.getResidueStates("HIP")
    assert "HOH" not in forcefield._templates


def test_failed_derivation_is_retried(monkeypatch):
    """A failed derivation of bonded terms must be repeated on the next request.

    Otherwise the states of the residue would stay without bonded terms, and no error would be
    raised."""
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


def test_unbonded_dummies_are_named_in_order():
    # The dummies come from a set, whose order differs between processes.
    states = [dataclasses.replace(state, bonds=()) for state in CpHForceField(FF19SB).getResidueStates("AS4")]
    with pytest.raises(ValueError, match=r"^AS4 state 0: no state has bonded terms for the dummy protons \['HD11', 'HD12', 'HD21', 'HD22'\]$"):
        CpHForceField._giveDummiesTheirRealTerms("AS4", states)


# ---------------------------------------------------------------------------
# Loading force-field files
#
# loadFile() first registers the residue templates in the base method and then reads their states.
# These tests check cases in which the two could end up inconsistent:
#
# * a load that fails halfway,
# * states on a <Residue> element that OpenMM does not read,
# * a template registered directly,
# * a path that only the base method could read,
# * parameters that another file redefines.
# ---------------------------------------------------------------------------

def _summary(forcefield):
    """Return the content that a failed load must not change."""
    return ({name: template.overrideLevel for name, template in forcefield._templates.items()},
            sorted(forcefield._atomTypes),
            {name: forcefield.getResidueStates(name) for name in forcefield.listTitratableResidues()})


def test_failed_protons_block_load_is_rolled_back(tmp_path):
    """The base method has already registered the templates when a <Protons> block turns out to be
    invalid.

    If they stayed, the template of the overlay would be used with the states of the replaced one.
    The corrected file would also be refused because of its override level."""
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
    forcefield.loadFile(good)                              # so the corrected file can be loaded
    assert forcefield._templates["HIP"].overrideLevel == 1
    assert forcefield.getResidueStates("HIP")[0].referenceEnergy == 111.0


def test_partial_openmm_load_failure_is_rolled_back(tmp_path):
    """One call loads two files, and OpenMM refuses the second after it has registered the first.

    Both define a template of the same name with the same override level."""
    good, _charge = _hip_overlay(tmp_path)
    again = tmp_path / "hip_again.xml"
    shutil.copy(good, again)
    forcefield = CpHForceField(XML)
    before = _summary(forcefield)
    with pytest.raises(ValueError, match="same override level"):
        forcefield.loadFile((good, str(again)))
    assert _summary(forcefield) == before
    forcefield.loadFile("tip3p.xml")                       # and the force field still works
    assert "HOH" in forcefield._templates and len(forcefield.listTitratableResidues()) == 14


def _hip_outside_residues(tmp_path, with_protons):
    """Return amber10's HIP element with another first g_k, directly under <ForceField>.

    OpenMM reads no template from this location."""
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


def test_states_outside_residues_are_refused(tmp_path):
    forcefield = CpHForceField(XML)
    before = _summary(forcefield)
    with pytest.raises(ValueError, match="outside <Residues>"):
        forcefield.loadFile(_hip_outside_residues(tmp_path, with_protons=True))
    assert _summary(forcefield) == before
    # Without a <Protons> block, such an element has no effect here, as it has none in OpenMM. In
    # particular, it must not remove the states of the current template.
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
def test_later_template_replaces_states_read_without_one(tmp_path, template_has_states):
    """A file with only states is read for a residue that has no template yet.

    When the template is loaded, its own element decides, whatever the override levels are."""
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
    # In the reverse order, the template is loaded first and the file with only states is refused.
    other = CpHForceField(template)
    with pytest.raises(ValueError, match="outside <Residues>"):
        other.loadFile(_write_ff(tmp_path, _ACID_STATES_ONLY, "states_only_again.xml"))


def test_directly_registered_template_removes_states():
    forcefield = CpHForceField(XML)
    template = copy.deepcopy(forcefield._templates["HIP"])
    template.overrideLevel = 1
    with pytest.warns(UserWarning, match="registered directly"):
        forcefield.registerResidueTemplate(template)
    assert "HIP" not in forcefield.listTitratableResidues()
    assert forcefield.getResidueStates("HIP") == []
    forcefield.loadFile("tip3p.xml")                       # a later, unrelated load is not affected
    assert len(forcefield.listTitratableResidues()) == 13

    # A template for a name without states, or one with a lower level than the current one, changes
    # nothing.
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
def test_read_once_path_is_loaded(tmp_path):
    """Read a path that is not a regular file, such as a pipe or the /dev/fd/N of a process
    substitution.

    Such a path can be read only once. The base method must not use it up, because the templates
    would then be loaded without states and without a warning."""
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


def test_bundled_force_field_loads_from_path_object(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    forcefield = CpHForceField(pathlib.Path("amber10-constph.xml"), pathlib.Path("tip3p.xml"))
    assert len(forcefield.listTitratableResidues()) == 14 and "HOH" in forcefield._templates
    assert CpHForceField(pathlib.Path(XML)).getResidueStates("HIP") == forcefield.getResidueStates("HIP")


def test_file_in_registered_data_dir_loads_by_name(tmp_path, monkeypatch):
    """Do what an ``openmm.forcefielddir`` entry point does: add a directory where OpenMM looks up
    names."""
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


def test_error_in_open_file_names_file(tmp_path):
    path = tmp_path / "broken.xml"
    path.write_text("<ForceField><Residues>")
    with open(path) as handle, pytest.raises(Exception, match="broken.xml"):
        CpHForceField(handle)


def test_redefined_lj_parameters_reach_states(tmp_path):
    """The states take the parameters of a type from the whole force field, as createSystem does.

    If another file redefines them, the states no longer come from their own file alone."""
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

    # Alone, or with the other file loaded first, the last definition of the type is that of the
    # acid. The parameters and states are those of its file.
    for forcefield in (CpHForceField(acid), CpHForceField(redefined, acid)):
        in_system, in_state, source = oxygen(forcefield)
        assert in_system == in_state == (0.31, 0.41)
        assert source == os.path.abspath(acid) and sources(forcefield) == [source]
    # If the other file is loaded afterwards, in one call or two, the System and the states both use
    # the new parameters, and the source reports this.
    later = CpHForceField(acid)
    later.loadFile(redefined)
    for forcefield in (CpHForceField(acid, redefined), later):
        in_system, in_state, source = oxygen(forcefield)
        assert in_system == in_state == (0.35, 0.50)
        assert source.startswith(os.path.abspath(acid)) and "acid-O from another file" in source
        assert sources(forcefield) == [source]


def test_partial_derivation_failure_leaves_no_terms(monkeypatch):
    forcefield = CpHForceField(FF19SB)
    read = CpHForceField._withBondedTerms
    calls = []

    def fails_on_the_second_state(state, system, topology, residue):
        calls.append(read(state, system, topology, residue))
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return calls[-1]

    monkeypatch.setattr(CpHForceField, "_withBondedTerms", staticmethod(fails_on_the_second_state))
    with pytest.raises(RuntimeError):
        forcefield.getResidueStates("CYS")
    assert calls[0].torsions                               # the terms of the first state had been read
    assert all(not state.torsions and not state.bonds for state in forcefield.protonationStates["CYS"])
    assert all(state.torsions for state in forcefield.getResidueStates("CYS"))     # and the derivation is complete on the next request


def test_prefixed_residue_with_type_changes_raises():
    forcefield = CpHForceField("tip3p.xml")
    forcefield.loadFile(FF19SB, resname_prefix="P_")
    with pytest.raises(NotImplementedError, match="resname_prefix"):
        forcefield.getResidueStates("P_CYS")


# ---------------------------------------------------------------------------
# Copies of the force field made during a load
# ---------------------------------------------------------------------------

def _unreadable_states(tmp_path):
    bad = tmp_path / "unreadable.xml"
    bad.write_text('<ForceField><Residue name="XXX"><Protons><State index="0" g_k="0.0" proton_count="0">'
                   '<Atom name="A" charge="0.0"/></State></Protons></Residue></ForceField>')
    return str(bad)


def test_template_generator_is_not_copied(tmp_path):
    """A template generator is often a method of an object with its own caches and locks.

    This is the case in openmmforcefields. The copy that a load makes must not include the
    generator. A lock cannot be copied, and after a failed load a restored copy would no longer be
    the object that the caller uses."""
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
    # A load that registers a template and then fails is still undone, even with the lock.
    good, _charge = _hip_overlay(tmp_path)
    bad = tmp_path / "hip_bad.xml"
    bad.write_text(open(good).read().replace('g_k="111.0"', 'g_k="not a number"'))
    with pytest.raises(ValueError, match="g_k") as failure:
        forcefield.loadFile(str(bad))
    assert forcefield._templates["HIP"].overrideLevel == 0
    assert not getattr(failure.value, "__notes__", [])
    # The generator is still the object of the caller.
    assert [g.__self__ for g in forcefield._templateGenerators] == [generator]


def test_duplicate_template_error_names_both_files():
    """A duplicate residue template is refused with the names of the files that contain it.

    OpenMM names only the template. The water files in its amber14 folder define the cerium ion CE,
    which is also the name of an amber10 nucleotide. OpenMM's message does not explain this
    connection."""
    def notes(load):
        with pytest.raises(ValueError, match="Residue template .* already exists") as failure:
            load()
        return failure.value.__notes__

    (note,) = notes(lambda: CpHForceField("amber10-constph.xml", "amber14/tip3p.xml"))
    assert note == ("CE is a residue template of amber10-constph.xml and of amber14/tip3p.xml. With amber10-constph.xml, "
                    "use the water files in the top folder of OpenMM, such as tip3p.xml, and ions_jc_tip3p.xml for the ions.")
    (note,) = notes(lambda: CpHForceField(XML).loadFile("amber14/tip3p.xml"))
    assert note.startswith("CE is a residue template of amber14/tip3p.xml and of a file loaded before. With amber10")
    # The advice applies only to this clash. A file that is included by another one is also named.
    assert notes(lambda: CpHForceField("ff19SB-constph.xml", "amber19-all.xml")) == [
        "ALA is a residue template of ff19SB-constph.xml and of amber19/protein.ff19SB.xml."]
    assert notes(lambda: CpHForceField("spce.xml").loadFile(("tip3p.xml", "tip3p.xml"), resname_prefix="X")) == [
        "XHOH is a residue template of tip3p.xml and of tip3p.xml."]


def test_uncopyable_force_field_still_loads(tmp_path):
    """Some force fields cannot be copied, for example OpenMM's AMOEBA parameters.

    Such a force field is loaded without the possibility to undo, and a failed load says so."""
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


def test_path_object_includes_resolve_as_in_openmm(tmp_path, monkeypatch):
    """OpenMM finds an included file next to the including file only if that is given as a str.

    The states must be read from the file that OpenMM loaded, so a path object is passed on as a
    str."""
    folder = tmp_path / "d"
    folder.mkdir()
    (folder / "main.xml").write_text('<ForceField><Include file="inc.xml"/></ForceField>')
    (folder / "inc.xml").write_text(_PLAIN_ACID.format(protons=_ACID_PROTONS.format(g_k="7.0")))
    # A file of the same name in the working directory, with another template and no states.
    (tmp_path / "inc.xml").write_text(_PLAIN_ACID.format(protons="").replace('charge="-0.8"', 'charge="-0.3"'))
    monkeypatch.chdir(tmp_path)
    for main in (pathlib.Path("d/main.xml"), "d/main.xml"):
        forcefield = CpHForceField(main)
        assert forcefield._templates["ACD"].atoms[0].parameters["charge"] == -0.8
        assert forcefield.getResidueStates("ACD")[0].referenceEnergy == 7.0


def test_registered_template_must_fit_existing_states(tmp_path):
    template = CpHForceField(_write_ff(tmp_path, _PLAIN_ACID.format(protons=""), "template.xml"))._templates["ACD"]

    fits = CpHForceField(_write_ff(tmp_path, _ACID_STATES_ONLY, "states_only.xml"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fits.registerResidueTemplate(copy.deepcopy(template))
    assert fits.listTitratableResidues() == ["ACD"]

    other = copy.deepcopy(template)
    other.atoms[1].name = "HX"
    does_not_fit = CpHForceField(_write_ff(tmp_path, _ACID_STATES_ONLY, "states_only_again.xml"))
    with pytest.warns(UserWarning, match="has atoms that are not in its protonation states"):
        does_not_fit.registerResidueTemplate(other)
    assert does_not_fit.listTitratableResidues() == []
    # Each state must have exactly the atoms of the template. One atom more or less means another
    # residue.
    longer = copy.deepcopy(template)
    longer.addAtom(copy.deepcopy(template.atoms[1]))
    longer.atoms[2].name = "H2"
    shorter = CpHForceField(_write_ff(tmp_path, _PLAIN_ACID.format(protons="").replace(
        '<Atom name="H1" type="acid-H" charge="0.0"/>', "").replace('<Bond atomName1="O1" atomName2="H1"/>', ""),
        "shorter.xml"))._templates["ACD"]
    for k, (registered, reason) in enumerate(((longer, "has atoms that are not in its protonation states"),
                                             (shorter, "lacks atoms of its protonation states"))):
        forcefield = CpHForceField(_write_ff(tmp_path, _ACID_STATES_ONLY, f"states_only_{k}.xml"))
        with pytest.warns(UserWarning, match=rf"Residue 'ACD' loses its protonation states, because a template that "
                                             rf"was registered directly \(override level 0\) {reason}\."):
            forcefield.registerResidueTemplate(registered)
        assert forcefield.listTitratableResidues() == []
    # One state that lacks an atom of the template is enough for the first reason.
    uneven = _ACID_STATES_ONLY.replace('<Atom name="H1" charge="0.4" sigma="0.2" epsilon="0.2"/>', "")
    assert uneven != _ACID_STATES_ONLY
    forcefield = CpHForceField(_write_ff(tmp_path, uneven, "states_uneven.xml"))
    with pytest.warns(UserWarning, match=r"\(override level 0\) has atoms that are not in its protonation states\."):
        forcefield.registerResidueTemplate(copy.deepcopy(template))
    assert forcefield.listTitratableResidues() == []


def test_state_atoms_must_match_template_atoms(tmp_path):
    # Each state gives every atom of the residue its charge in that state. An atom that a state left
    # out would keep the charge of the template, whatever the other states say. The simulation could
    # then not distinguish a site with such states from one that does not fit its residue.
    whole = _ACID_PROTONS.format(g_k="0.0")
    part = whole.replace('<Atom name="O1" charge="-0.5"/><Atom name="H1" charge="0.4"/>',
                         '<Atom name="O1" charge="-0.5"/>')
    more = whole.replace('<Atom name="H1" charge="0.0"/>',
                         '<Atom name="H1" charge="0.0"/><Atom name="H2" charge="0.0" sigma="0.1" epsilon="0.0"/>')
    # Each atom must appear only once, because a second entry would overwrite the first.
    twice = whole.replace('<Atom name="O1" charge="-0.5"/><Atom name="H1" charge="0.4"/>',
                          '<Atom name="O1" charge="-0.5"/><Atom name="H1" charge="0.4"/><Atom name="O1" charge="9.0"/>')
    assert whole not in (part, more, twice)
    for k, (protons, message) in enumerate((
            (twice, r"^State 1 of residue 'ACD' contains the atom 'O1' twice\. A state must give one charge for each atom of its residue\.$"),
            (part, r"^State 1 of residue 'ACD' does not contain the atoms \['H1'\] of its template \(override level 0\)\. Every state must list all atoms of "
                   r"the residue with their charges, even if a charge is the same in all states\.$"),
            (more, r"^State 0 of residue 'ACD' contains the atoms \['H2'\], which the template of the residue \(override level 0\) does not have\.$"))):
        with pytest.raises(ValueError, match=message):
            CpHForceField(_write_ff(tmp_path, _PLAIN_ACID.format(protons=protons), f"refused_{k}.xml"))
        # A force field that fails to load such a file later stays unchanged.
        forcefield = CpHForceField(_write_ff(tmp_path, _PLAIN_ACID.format(protons=whole), f"whole_{k}.xml"))
        with pytest.raises(ValueError, match=message.replace("level 0", "level 1")):
            forcefield.loadFile(_write_ff(tmp_path, _PLAIN_ACID.format(protons=protons).replace(
                '<Residue name="ACD">', '<Residue name="ACD" override="1">'), f"over_{k}.xml"))
        assert [a.name for a in forcefield.getResidueStates("ACD")[1].atoms] == ["O1", "H1"]
    # the shipped force fields satisfy this rule
    for name in ("ff19SB-constph.xml", "amber10-constph.xml"):
        shipped = CpHForceField(name)
        for residue in shipped.listTitratableResidues():
            atoms = {atom.name for atom in shipped._templates[residue].atoms}
            assert all({atom.name for atom in state.atoms} == atoms for state in shipped.getResidueStates(residue))


def test_bonds_given_by_atom_index_are_read(tmp_path):
    # The older Amber files of OpenMM, such as amber99sbildn.xml, are like this. A titratable
    # residue that is added to one of them needs the bonds for the terms of its states.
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
def test_acid_with_uncharged_proton_is_refused(name, template, proton):
    # The ASH and GLH of amber10-constph.xml are the deprotonated residues with an uncharged proton.
    given = app.PDBFile(os.path.join(_DATA, "pdbs", f"ACE-{name}-NME.pdb"))
    acid = app.Modeller(given.topology, given.positions)
    acid.addHydrogens(pH=2.0, platform=mm.Platform.getPlatformByName("Reference"))
    assert proton in {a.name for a in acid.topology.atoms()}

    def charge(forcefield, topology):
        system = forcefield.createSystem(topology)                         # the forces live only as long as the System
        force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        return sum(force.getParticleParameters(i)[0]._value for i in range(system.getNumParticles()))

    amber10 = CpHForceField("amber10-constph.xml")
    message = (rf"do not titrate: {name} 2\. The residue templates of this force field for them \(ASH and GLH\) give this proton no charge\. Each "
               rf"residue would be simulated with the charge -1")
    with pytest.raises(ValueError, match=message):
        amber10.createSystem(acid.topology)
    with pytest.raises(ValueError, match=message):                        # also with a template that the caller names
        amber10.createSystem(acid.topology, residueTemplates={list(acid.topology.residues())[1]: template})
    with pytest.raises(ValueError, match=message):                        # Modeller also uses it to build its Systems
        app.Modeller(acid.topology, acid.positions).addSolvent(amber10, padding=0.5 * u.nanometer)
    assert charge(amber10, given.topology) == pytest.approx(-1.0, abs=1e-4)                   # the deprotonated form is accepted
    # A force field that has the acids is not refused, nor is this one after its template charges
    # are fixed.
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


def test_template_matches_may_be_a_list(monkeypatch):
    # From OpenMM 8.2 on, the templates can be a list in the order of the residues. createSystem()
    # must not call items() on it.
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


def test_uncharged_proton_error_names_five_acids():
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

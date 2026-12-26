"""
The table of reference energies as an object: made in memory, read from a file, written back.

A table holds a value for a residue's titratable protons, one for all of them (its default) or one
by one, and what it was calibrated for. Energies go in as quantities or as numbers in kJ/mol and
come out as numbers in kJ/mol. The files are those of ``protonica/data/reference_energies``, and
reading one and writing it back changes nothing.
"""
import copy
import io
import json
import math
import os
import subprocess
import sys
import warnings
from dataclasses import replace

import numpy as np
import pytest
from openmm import unit as u

from protonica import DATA_DIR
from protonica.referenceenergies import ReferenceEnergies
from protonica.tests._one_water import underALatticeSum
from protonica.tests._site_changes import changeAtoms

BUNDLED = sorted(str(path.relative_to(DATA_DIR / "reference_energies")).replace(os.sep, "/")
                 for path in (DATA_DIR / "reference_energies").glob("*/*.json"))

# What the calibration module's writer of files wrote for this table before the class took its place
# (protonica.calibration.writeReferenceEnergies at commit 3d61ab6), to the character.
AS_THE_WRITER_WROTE_IT = """{
  "metadata": {
    "model": "charge_accumulation",
    "model_description": "by hand",
    "forcefield": "other",
    "water_model": "tip3p",
    "units": "kJ/mol",
    "quantity": {
      "symbol": "Delta G_ref(A-,i)",
      "name": "reference deprotonation free energy (per titratable proton)",
      "definition": "G_ref(A-) - G_ref(AH): free energy of the deprotonated model compound relative to the protonated form.",
      "sign_convention": "Positive => deprotonation disfavored (AH more stable than A-)."
    },
    "conditions": {
      "temperature": 300.0,
      "ionic_strength": 0.15,
      "water_density": 32.3,
      "units": {
        "temperature": "K",
        "ionic_strength": "mol/L",
        "water_density": "nm^-3"
      }
    }
  },
  "residues": {
    "CYS": {
      "default": 1.5
    },
    "HIP": {
      "HD1": 2.0,
      "HE2": -3.25
    }
  }
}
"""


def _table():
    return ReferenceEnergies({"AS4": -160.8, "HIP": {"HD1": -79.9, "HE2": -66.6},
                              "LIG": {"default": 3.0, "H7": 4.0}},
                             forcefield="amber10", waterModel="tip3p", model="charge_accumulation")


def _written(table):
    out = io.StringIO()
    table.save(out)
    return out.getvalue()


# ---------------------------------------------------------------------------
# The files
# ---------------------------------------------------------------------------

def test_there_are_bundled_tables_to_read():
    assert "amber10_tip3p/charge_accumulation.json" in BUNDLED


@pytest.mark.parametrize("name", BUNDLED)
def test_a_bundled_table_is_read_by_its_name_and_written_back_to_the_character(name, tmp_path):
    raw = (DATA_DIR / "reference_energies" / name).read_text(encoding="utf-8")
    table = ReferenceEnergies.load(name)
    assert _written(table) == raw
    path = tmp_path / "copy.json"
    table.save(path)                                    # a path as well as an open file
    assert path.read_text(encoding="utf-8") == raw
    assert _written(ReferenceEnergies.load(str(path))) == raw
    with open(path, encoding="utf-8") as handle:
        assert _written(ReferenceEnergies.load(handle)) == raw
    # what it says about itself is the file's, and its folder's name
    parsed = json.loads(raw)
    assert name.split("/")[0] == f"{table.forcefield}_{table.waterModel}"
    assert table.model == parsed["metadata"]["model"] == name.split("/")[1][:-len(".json")]
    assert table.description == parsed["metadata"]["model_description"]
    assert table.temperature == parsed["metadata"]["conditions"]["temperature"]
    assert table.ionicStrength == parsed["metadata"]["conditions"]["ionic_strength"]
    assert table.asDict() == parsed


def test_the_shipped_tables_hold_the_energies_of_their_files():
    table = ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json")
    assert table.getReferenceEnergy("AS4") == -160.82745406463746
    assert table.getReferenceEnergy("HIP", proton="HD1") == -79.87398524343416
    assert table.getReferenceEnergy("HIP", proton="HE2") == -66.58570105426483
    assert (table.forcefield, table.waterModel, table.model) == ("amber10", "tip3p", "charge_accumulation")
    assert (table.temperature, table.ionicStrength) == (298.15, 0.0)
    hybrid = ReferenceEnergies.load("amber10_tip3p/hybrid_obc1.json")
    assert hybrid.model == "hybrid_obc1" and hybrid.ionicStrength == 0.1
    assert hybrid.asDict()["metadata"]["gb"]["carboxylate_radius_nm"] == 0.13


def test_a_file_here_is_read_before_a_bundled_table_of_its_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "amber10_tip3p").mkdir()
    ReferenceEnergies({"AS4": 1.0}).save(tmp_path / "amber10_tip3p" / "charge_accumulation.json")
    assert ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json").getReferenceEnergy("AS4") == 1.0
    assert ReferenceEnergies.load(os.path.join("amber10_tip3p", "hybrid_obc1.json")).model == "hybrid_obc1"


def test_a_name_that_is_no_file_and_no_bundled_table_is_refused_with_the_names_there_are(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError) as refusal:
        ReferenceEnergies.load("amber10_opc/charge_accumulation.json")
    assert "amber10_opc/charge_accumulation.json" in str(refusal.value)
    assert all(name in str(refusal.value) for name in BUNDLED)
    assert str(tmp_path / "amber10_opc" / "charge_accumulation.json") in str(refusal.value)   # where "here" is
    # an absolute path is looked for where it points, and nowhere else
    with pytest.raises(FileNotFoundError):
        ReferenceEnergies.load(str(tmp_path / "amber10_tip3p" / "charge_accumulation.json"))
    with pytest.raises(TypeError, match=r"a path or an open file, not from a dict \(ReferenceEnergies.fromDict\(\) "
                                        r"makes a table of a mapping\)\.$"):
        ReferenceEnergies.load({"metadata": {"units": "kJ/mol"}, "residues": {}})
    with pytest.raises(TypeError, match=r"a path or an open file, not from a int\.$"):
        ReferenceEnergies.load(3)
    with pytest.raises(TypeError, match="a path or an open file, not to a int"):
        ReferenceEnergies().save(3)


def test_a_table_made_in_memory_is_written_as_the_writer_wrote_it(tmp_path):
    from openmm import unit
    table = ReferenceEnergies({"CYS": {"default": 1.5}, "HIP": {"HD1": 2, "HE2": -3.25}},
                              forcefield="other", waterModel="tip3p", model="charge_accumulation",
                              temperature=300.0 * unit.kelvin, ionicStrength=150.0 * unit.millimolar,
                              waterDensity=32.3, description="by hand")
    assert _written(table) == AS_THE_WRITER_WROTE_IT
    path = tmp_path / "written.json"
    table.save(path)
    assert path.read_text(encoding="utf-8") == AS_THE_WRITER_WROTE_IT
    # what it writes is read back as the same table
    again = ReferenceEnergies.load(str(path))
    assert again.asDict() == table.asDict() and _written(again) == AS_THE_WRITER_WROTE_IT


def test_the_blank_table_says_nothing_about_itself_and_is_written_and_read():
    blank = ReferenceEnergies()
    assert blank.asDict()["residues"] == {}
    assert (blank.forcefield, blank.waterModel, blank.model) == (None, None, None)
    assert (blank.temperature, blank.ionicStrength, blank.description) == (None, None, "")
    assert blank.asDict()["metadata"]["units"] == "kJ/mol"
    again = ReferenceEnergies.load(io.StringIO(_written(blank)))
    assert again.asDict() == blank.asDict()
    assert repr(blank) == "ReferenceEnergies(forcefield=None, waterModel=None, model=None, residues=[])"
    assert repr(_table()) == ("ReferenceEnergies(forcefield='amber10', waterModel='tip3p', "
                              "model='charge_accumulation', residues=['AS4', 'HIP', 'LIG'])")


@pytest.mark.parametrize("payload, message", [
    ([1, 2], "Not a reference-energy table"),
    ({"residues": {}}, "Not a reference-energy table"),
    ({"metadata": {"units": "kJ/mol"}}, "Not a reference-energy table"),
    ({"metadata": {"units": "kJ/mol"}, "residues": []}, "Not a reference-energy table"),
    ({"metadata": {"units": "kJ/mol"}, "residues": {}, "notes": "x"}, "holds 'notes' beside"),
    ({"metadata": {"units": "kcal/mol"}, "residues": {}}, "declared in 'kcal/mol'; the acceptance expects 'kJ/mol'"),
    ({"metadata": {}, "residues": {}}, "declared in None"),
    ({"metadata": {"units": "kJ/mol"}, "residues": {"AS4": 1.5}}, "the entry of residue 'AS4' has to map"),
    ({"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": "1.5"}}}, "AS4:default has to be a finite number"),
    ({"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": True}}}, "AS4:default has to be a finite number"),
    ({"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": float("nan")}}}, "AS4:default has to be a finite number"),
    ({"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": None}}}, "AS4:default has to be a finite number"),
])
def test_a_file_that_is_not_in_the_schema_is_refused(payload, message):
    source = io.StringIO(json.dumps(payload))
    source.name = "broken.json"
    with pytest.raises(ValueError) as refusal:
        ReferenceEnergies.load(source)
    assert message in str(refusal.value) and "broken.json" in str(refusal.value)
    # ... and so is the same thing as a mapping, which is told apart from a file in the message
    if isinstance(payload, dict):
        with pytest.raises(ValueError) as refusal:
            ReferenceEnergies.fromDict(payload)
        assert message in str(refusal.value) and "the mapping" in str(refusal.value)


@pytest.mark.parametrize("conditions, message", [
    ({"temperature": 25.0, "units": {"temperature": "C"}}, "The temperature in {} is declared in 'C'; it is read in 'K'."),
    ({"ionic_strength": 100.0, "units": {"ionic_strength": "mmol/L"}},
     "The ionic strength in {} is declared in 'mmol/L'; it is read in 'mol/L'."),
    ({"temperature": "298.15"}, "The temperature in {} has to be a finite number, and is '298.15'."),
    ({"ionic_strength": True}, "The ionic strength in {} has to be a finite number, and is True."),
    ({"temperature": float("nan")}, "The temperature in {} has to be a finite number, and is nan."),
    ({"water_density": 0.0}, "The water density in {} has to be above zero, and is 0.0."),
    ({"ionic_strength": -1}, "The ionic strength in {} has to be zero or more, and is -1."),
])
def test_the_conditions_of_a_file_are_numbers_in_the_units_they_are_read_in(conditions, message, tmp_path):
    # A simulation compares the temperature with its own: 25 "C" was read as 25 K.
    payload = {"metadata": {"units": "kJ/mol", "conditions": conditions}, "residues": {"AS4": {"default": 1.5}}}
    path = tmp_path / "mine.json"
    path.write_text(json.dumps(payload))
    for made, shown in ((lambda: ReferenceEnergies.load(path), str(path)),
                        (lambda: ReferenceEnergies.fromDict(payload), "the mapping")):
        with pytest.raises(ValueError) as refusal:
            made()
        assert str(refusal.value) == message.format(shown)


@pytest.mark.parametrize("conditions", [
    None, {}, {"temperature": None, "ionic_strength": None}, {"temperature": 310, "units": "K"},
    {"temperature": 310.0, "ionic_strength": 0, "units": {"temperature": "K", "ionic_strength": "mol/L"}}])
def test_a_file_need_not_say_its_conditions_or_their_units(conditions):
    payload = {"metadata": {"units": "kJ/mol", "conditions": conditions}, "residues": {}}
    table = ReferenceEnergies.load(io.StringIO(json.dumps(payload)))
    assert table.temperature == (conditions or {}).get("temperature")
    assert table.ionicStrength == (conditions or {}).get("ionic_strength")


def test_a_file_that_is_no_json_is_refused_by_its_name(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"metadata": {"units": "kJ/mol"')
    source = io.StringIO("")
    source.name = "empty.json"
    for given, shown in ((path, str(path)), (source, "empty.json"), (io.StringIO("AS4 1.5"), "the file")):
        with pytest.raises(ValueError) as refusal:
            ReferenceEnergies.load(given)
        assert str(refusal.value).startswith(f"Not a reference-energy table: {shown} is not a JSON file (")


def test_a_file_keeps_the_records_and_the_order_it_came_with():
    payload = {"metadata": {"units": "kJ/mol", "note": "mine", "gb": {"saltcon_M": 0.1}, "forcefield": "x"},
               "residues": {"TYR": {"default": 1}, "AS4": {"HD21": 2.5, "default": 3.5}}}
    table = ReferenceEnergies.load(io.StringIO(json.dumps(payload)))
    assert list(table.asDict()["metadata"]) == ["units", "note", "gb", "forcefield"]
    assert list(table.asDict()["residues"]) == ["TYR", "AS4"]
    assert list(table.asDict()["residues"]["AS4"]) == ["HD21", "default"]
    assert table.forcefield == "x" and table.waterModel is None and table.temperature is None
    assert table.getReferenceEnergy("TYR") == 1.0 and isinstance(table.getReferenceEnergy("TYR"), float)
    assert json.loads(_written(table)) == payload


# ---------------------------------------------------------------------------
# The energies
# ---------------------------------------------------------------------------

def test_a_proton_takes_its_own_value_and_the_default_of_its_residue_otherwise():
    table = _table()
    assert table.getReferenceEnergy("AS4") == -160.8
    assert table.getReferenceEnergy("AS4", proton="HD21") == -160.8       # served by the default
    assert table.getReferenceEnergy("HIP", proton="HD1") == -79.9
    assert table.getReferenceEnergy("LIG", proton="H7") == 4.0            # its own before the default
    assert table.getReferenceEnergy("LIG", proton="H8") == 3.0
    assert table.getReferenceEnergy("LIG") == 3.0
    with pytest.raises(KeyError, match="has no default reference energy, only one for each of HD1, HE2"):
        table.getReferenceEnergy("HIP")
    with pytest.raises(KeyError, match="no reference energy for proton 'HD2' and no default"):
        table.getReferenceEnergy("HIP", proton="HD2")
    with pytest.raises(KeyError, match="no reference energy for residue 'ASP' .it holds AS4, HIP, LIG."):
        table.getReferenceEnergy("ASP")                                   # a residue goes by its site's key


def test_an_energy_is_set_for_a_residue_or_for_one_of_its_protons():
    table = ReferenceEnergies()
    table.setReferenceEnergy("AS4", -1.5)
    table.setReferenceEnergy("HIP", 2.5, proton="HD1")
    table.setReferenceEnergy("HIP", 3.5, "HE2")
    assert table.asDict()["residues"] == {"AS4": {"default": -1.5}, "HIP": {"HD1": 2.5, "HE2": 3.5}}
    table.setReferenceEnergy("AS4", 7)                                    # a value is replaced
    table.setReferenceEnergy("AS4", 8.0, proton="HD21")                   # and one of its own is added
    assert table.asDict()["residues"]["AS4"] == {"default": 7.0, "HD21": 8.0}
    assert table.getReferenceEnergy("AS4", proton="HD21") == 8.0
    assert table.getReferenceEnergy("AS4", proton="HD11") == 7.0


def test_energies_go_in_as_quantities_or_numbers_and_come_out_as_numbers_in_kj_per_mol():
    from openmm import unit
    table = ReferenceEnergies({"AS4": 1.0 * unit.kilocalorie_per_mole,
                               "HIP": {"HD1": 2.0 * unit.kilojoule_per_mole, "HE2": 3}})
    assert table.getReferenceEnergy("AS4") == pytest.approx(4.184)
    assert table.getReferenceEnergy("HIP", "HD1") == 2.0
    assert table.getReferenceEnergy("HIP", "HE2") == 3.0 and isinstance(table.getReferenceEnergy("HIP", "HE2"), float)
    table.setReferenceEnergy("LYS", -2.0 * unit.kilocalorie_per_mole)
    assert table.getReferenceEnergy("LYS") == pytest.approx(-8.368)
    assert not hasattr(table.getReferenceEnergy("LYS"), "unit")
    conditions = ReferenceEnergies(temperature=300.0 * unit.kelvin, ionicStrength=100.0 * unit.millimolar)
    assert conditions.temperature == 300.0 and conditions.ionicStrength == pytest.approx(0.1)
    assert ReferenceEnergies(temperature=310, ionicStrength=0.15).asDict()["metadata"]["conditions"] == {
        "temperature": 310.0, "ionic_strength": 0.15, "water_density": None,
        "units": {"temperature": "K", "ionic_strength": "mol/L", "water_density": "nm^-3"}}


@pytest.mark.parametrize("energy, error, message", [
    ("1.5", TypeError, "energy must be an openmm.unit quantity or a number"),
    (True, TypeError, "energy must be an openmm.unit quantity or a number"),
    (None, TypeError, "energy has to be given"),
    (float("nan"), ValueError, "energy must be finite"),
    (float("inf"), ValueError, "energy must be finite"),
])
def test_an_energy_that_is_no_finite_number_is_refused(energy, error, message):
    table = _table()
    before = table.asDict()
    with pytest.raises(error, match=message):
        table.setReferenceEnergy("AS4", energy)
    with pytest.raises(error, match=message):
        ReferenceEnergies({"AS4": energy})
    with pytest.raises(error, match=message):
        ReferenceEnergies({"AS4": {"HD21": energy}})
    assert table.asDict() == before


def test_an_energy_of_another_dimension_is_refused():
    from openmm import unit
    with pytest.raises(TypeError, match="energy must be a quantity compatible with kilojoule_per_mole"):
        _table().setReferenceEnergy("AS4", 1.0 * unit.kilojoule)          # not per mole
    with pytest.raises(TypeError, match="temperature must be a quantity compatible with kelvin"):
        ReferenceEnergies(temperature=1.0 * unit.nanometer)
    with pytest.raises(TypeError, match="ionicStrength must be a quantity compatible with molar"):
        ReferenceEnergies(ionicStrength=1.0 * unit.kelvin)


@pytest.mark.parametrize("call", [
    lambda table: table.setReferenceEnergy("", 1.0),
    lambda table: table.setReferenceEnergy(3, 1.0),
    lambda table: table.setReferenceEnergy("AS4", 1.0, proton=""),
    lambda table: table.setReferenceEnergy("AS4", 1.0, proton=2),
    lambda table: table.getReferenceEnergy(None),
    lambda table: table.getReferenceEnergy("AS4", proton=1),
    lambda table: ReferenceEnergies({3: 1.0}),
    lambda table: ReferenceEnergies({"AS4": {"": 1.0}}),
])
def test_a_residue_and_a_proton_are_given_by_name(call):
    table = _table()
    before = table.asDict()
    with pytest.raises(TypeError, match="must be given by name"):
        call(table)
    assert table.asDict() == before


def test_the_default_of_a_residue_can_be_spelt_out_where_its_protons_are_listed():
    spelt = ReferenceEnergies({"AS4": {"default": 1.5}, "GL4": {}})
    assert spelt.asDict()["residues"] == {"AS4": {"default": 1.5}, "GL4": {}}
    assert spelt.getReferenceEnergy("AS4") == ReferenceEnergies({"AS4": 1.5}).getReferenceEnergy("AS4") == 1.5
    with pytest.raises(KeyError, match="'GL4' has no default reference energy, only one for each of no proton"):
        spelt.getReferenceEnergy("GL4")
    with pytest.raises(TypeError, match="energies must map residues to energies, got list"):
        ReferenceEnergies([("AS4", 1.5)])


# ---------------------------------------------------------------------------
# What a table says about itself
# ---------------------------------------------------------------------------

def test_the_labels_are_strings_or_nothing():
    for keyword in ("forcefield", "waterModel", "model", "description"):
        with pytest.raises(TypeError, match=f"{keyword} must be a string or None, got int"):
            ReferenceEnergies(**{keyword: 3})
    table = ReferenceEnergies(forcefield="ff19sb", waterModel="opc", model="charge_accumulation",
                              description="how")
    assert (table.forcefield, table.waterModel, table.model, table.description) == (
        "ff19sb", "opc", "charge_accumulation", "how")
    for name in ("forcefield", "waterModel", "model", "description", "temperature", "ionicStrength"):
        with pytest.raises(AttributeError):
            setattr(table, name, "other")                                 # read only


def test_further_records_are_kept_as_they_are_and_those_of_the_keywords_are_refused():
    gb = {"model": "OBC1", "saltcon_M": 0.1, "carboxylate_radius_nm": 0.13}
    table = ReferenceEnergies({"AS4": 1.0}, model="hybrid_obc1", metadata={"gb": gb, "note": "x"})
    metadata = table.asDict()["metadata"]
    assert metadata["gb"] == gb and metadata["note"] == "x" and metadata["model"] == "hybrid_obc1"
    assert list(metadata)[-2:] == ["gb", "note"]                         # after the records of the keywords
    gb["saltcon_M"] = 0.5                                                 # the table took a copy
    assert table.asDict()["metadata"]["gb"]["saltcon_M"] == 0.1
    for record in ("model", "model_description", "forcefield", "water_model", "units", "conditions"):
        with pytest.raises(ValueError, match=f"metadata cannot hold '{record}'"):
            ReferenceEnergies(metadata={record: "x"})
    with pytest.raises(TypeError, match="metadata must be a mapping of further records, got str"):
        ReferenceEnergies(metadata="gb")


@pytest.mark.parametrize("record", [np.float32(1.0), {"solvent_dielectric": np.int64(80)}, {1.0, 2.0},
                                    [298.15 * u.kelvin], {("a", "b"): 1.0}])
def test_a_record_that_a_file_cannot_hold_is_refused_when_the_table_is_made(record):
    # Not when it is saved, which can be the end of a calibration.
    for made in (lambda: ReferenceEnergies({"AS4": 1.0}, metadata={"note": "x", "mine": record}),
                 lambda: ReferenceEnergies.fromDict({"metadata": {"units": "kJ/mol", "mine": record},
                                                     "residues": {}})):
        with pytest.raises(TypeError, match="The metadata of a table cannot hold this 'mine': a table is written "
                                            "as JSON, and "):
            made()


def test_a_table_that_cannot_be_written_leaves_the_file_that_was_there(tmp_path):
    # Opening a file for writing empties it, so everything is written out before it is opened.
    path = tmp_path / "mine.json"
    _table().save(path)
    before = path.read_text(encoding="utf-8")
    broken = _table()
    broken._metadata["mine"] = {1.0, 2.0}                                 # past the constructor's check
    with pytest.raises(TypeError, match="not JSON serializable"):
        broken.save(path)
    assert path.read_text(encoding="utf-8") == before
    handle = io.StringIO()
    with pytest.raises(TypeError, match="not JSON serializable"):
        broken.save(handle)
    assert handle.getvalue() == ""


def test_what_is_handed_out_and_a_copy_are_not_the_table():
    table = _table()
    handed = table.asDict()
    handed["residues"]["AS4"]["default"] = 0.0
    handed["residues"]["NEW"] = {"default": 1.0}
    handed["metadata"]["conditions"]["temperature"] = 1.0
    handed["metadata"]["forcefield"] = "changed"
    assert table.getReferenceEnergy("AS4") == -160.8 and "NEW" not in table.asDict()["residues"]
    assert table.temperature is None and table.forcefield == "amber10"
    for twin in (copy.deepcopy(table), copy.copy(table), table.copy()):
        assert twin == table
        twin.setReferenceEnergy("AS4", 5.0)
        assert table.getReferenceEnergy("AS4") == -160.8 and twin.getReferenceEnergy("AS4") == 5.0
    # the mapping a table is made from is not kept either
    given = {"AS4": {"default": 1.0}}
    made = ReferenceEnergies(given)
    given["AS4"]["default"] = 2.0
    assert made.getReferenceEnergy("AS4") == 1.0


def test_a_table_as_a_file_holds_it_is_made_with_fromDict_and_not_by_the_constructor():
    # asDict() and fromDict() are each other's inverse, and fromDict() takes what json.load() makes
    # of a file: every record of the metadata, in its order.
    table = _table()
    again = ReferenceEnergies.fromDict(table.asDict())
    assert again == table and again is not table and _written(again) == _written(table)
    for name in BUNDLED:
        with open(DATA_DIR / "reference_energies" / name, encoding="utf-8") as handle:
            text = handle.read()
        assert _written(ReferenceEnergies.fromDict(json.loads(text))) == text
        assert ReferenceEnergies.fromDict(json.loads(text)) == ReferenceEnergies.load(name)
    # the mapping is not kept
    given = table.asDict()
    made = ReferenceEnergies.fromDict(given)
    given["residues"]["AS4"]["default"] = 0.0
    given["metadata"]["forcefield"] = "changed"
    assert made == table
    with pytest.raises(TypeError, match="A table is made from a mapping .* not from a list"):
        ReferenceEnergies.fromDict([("AS4", 1.5)])
    # The constructor takes residues. Given the two blocks of a file it would make two residues of
    # them, without a word where the blocks are empty: it says where such a table is made.
    for blocks, named in [(table.asDict(), "'metadata' and 'residues'"),
                          ({"metadata": {}, "residues": {}}, "'metadata' and 'residues'"),
                          ({"residues": {}}, "'residues'"), ({"metadata": {"units": "kJ/mol"}}, "'metadata'")]:
        with pytest.raises(ValueError, match=f"this one holds {named}: a table as a file holds it, .* is made "
                                             r"with ReferenceEnergies.fromDict\(\)"):
            ReferenceEnergies(blocks)


def test_two_tables_are_equal_when_their_energies_and_their_metadata_are():
    table = _table()
    assert table == _table() and not (table != _table())
    other = _table()
    other.setReferenceEnergy("HIP", -66.5, proton="HE2")
    assert table != other
    more = _table()
    more.setReferenceEnergy("NEW", 1.0)
    assert table != more
    for keywords in ({"forcefield": "ff19sb"}, {"waterModel": "opc"}, {"model": "hybrid_obc1"},
                     {"temperature": 300.0}, {"metadata": {"note": "x"}}):
        labels = {"forcefield": "amber10", "waterModel": "tip3p", "model": "charge_accumulation", **keywords}
        assert ReferenceEnergies(table.asDict()["residues"], **labels) != table, keywords
    assert ReferenceEnergies(table.asDict()["residues"], forcefield="amber10", waterModel="tip3p",
                             model="charge_accumulation") == table
    assert table != table.asDict() and table != "amber10" and table is not None
    with pytest.raises(TypeError, match="unhashable"):
        hash(table)                                                       # a table can be changed
    # a copy is equal, and a table of its own
    twin = table.copy()
    assert twin == table and twin is not table
    twin.setReferenceEnergy("AS4", 5.0)
    assert twin != table and table.getReferenceEnergy("AS4") == -160.8


def test_a_table_takes_over_the_values_of_another_for_its_own_water_density(tmp_path):
    from protonica.calibration import ChannelCalibration
    bundled = ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json")
    own = ReferenceEnergies({"SEP": {"HA": 10.0, "HB": 20.0}, "CYS": -300.0}, forcefield="mine", waterModel="tip3p", model="charge_accumulation", temperature=298.15,
                            waterDensity=bundled.waterDensity - 2.0, description="by hand")
    own._calibrations = {"SEP": {"HA": ChannelCalibration(10.0, 0.1), "HB": ChannelCalibration(21.0, 0.2, 0.4, 20.0)}}
    table, before = bundled.copy(), own.copy()
    table.update(own)
    # A deprotonation costs 2.2235 kJ/mol less for each water molecule more in a nm^3: those boxes held two less than the ones of the table.
    assert table.getReferenceEnergy("SEP", "HA") == pytest.approx(10.0 - 4.447) and table.getReferenceEnergy("SEP", "HB") == pytest.approx(20.0 - 4.447)
    assert table.getReferenceEnergy("CYS") == pytest.approx(-300.0 - 4.447) and table.getReferenceEnergy("LYS") == bundled.getReferenceEnergy("LYS")
    measured = table.getChannelCalibration("SEP", "HB")
    assert (measured.deltaG, measured.std, measured.deltaGRefined, measured.fractionProtonated) == (pytest.approx(21.0 - 4.447), 0.2, pytest.approx(20.0 - 4.447), 0.4)
    assert table.getChannelCalibration("SEP", "HA").deltaGRefined is None
    assert own == before and own.getChannelCalibration("SEP", "HB").deltaG == 21.0 and table.waterDensity == bundled.waterDensity
    table.save(tmp_path / "both.json")
    record, = ReferenceEnergies.load(tmp_path / "both.json").asDict()["metadata"]["updates"]
    assert record == {"residues": ["SEP", "CYS"], "forcefield": "mine", "description": "by hand", "water_density": bundled.waterDensity - 2.0,
                      "added_kJ_per_mol": pytest.approx(-4.447)}
    # The sign is that of the offset of a box: at one density or the other, a run is corrected to one pKa.
    from protonica.calibration._tables import _atOneDensity
    assert _atOneDensity([(own.waterDensity, "tip3p"), (own.waterDensity + 4.0, "tip3p")])[1][0] == pytest.approx(-4.447)


def test_a_table_does_not_take_what_belongs_to_another_run():
    table = ReferenceEnergies({"CYS": -380.0}, waterModel="tip3p", model="charge_accumulation", temperature=298.15, waterDensity=32.0)
    for name, other in (("waterModel is tip3p in this one, and opc", {"waterModel": "opc"}), ("model is charge_accumulation in", {"model": "hybrid_obc1"}),
                        ("temperature is 298.15 in this one, and 310.0", {"temperature": 310.0})):
        with pytest.raises(ValueError, match=f"One run cannot have both tables: {name}"):
            table.update(ReferenceEnergies({"SEP": 1.0}, **other))
    table.update(ReferenceEnergies({"SEP": 1.0}, temperature=300.0, waterDensity=32.0))      # (as a run at 300 K takes this table)
    table = ReferenceEnergies({"CYS": -380.0}, waterModel="tip3p", model="charge_accumulation", temperature=298.15, waterDensity=32.0)
    with pytest.raises(TypeError, match=r"update\(\) takes a table, not a str: ReferenceEnergies.load\(\) reads one"):
        table.update("other.json")
    assert table.getResidues() == ["CYS"]
    with pytest.warns(UserWarning, match=r"Only one of the two tables says how much water.*by up to 0.8 if its boxes had not relaxed at constant pressure \(pressure=None\).$") as caught:
        table.update(ReferenceEnergies({"SEP": 1.0}))
    assert table.getReferenceEnergy("SEP") == 1.0 and caught[0].filename == __file__
    with pytest.warns(UserWarning, match="The pKa of runs with this table are not corrected for their box, because it is this one that does not say it"):
        ReferenceEnergies({"SEP": 1.0}).update(table)
    # (Those of the hybrid engine do not depend on the water of the box, and say nothing of it.)
    hybrid = ReferenceEnergies.load("amber10_tip3p/hybrid_obc1.json")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hybrid.update(ReferenceEnergies({"SEP": 1.0}, model=hybrid.model))
    assert hybrid.getReferenceEnergy("SEP") == 1.0
    # The energies of the hybrid engine are those of its settings, and not of how long it relaxes the water.
    gb = hybrid.asDict()["metadata"]["gb"]
    hybrid.update(ReferenceEnergies({"SEP": 2.0}, model=hybrid.model, metadata={"gb": {**gb, "relaxation_steps": 7, "box_salt_M": 0.3}}))
    for name, value in (("saltcon_M", 1.0), ("solute_dielectric", 2.0), ("carboxylate_radius_nm", 0.2)):
        with pytest.raises(ValueError, match=f"One run cannot have both tables: {name} of the Generalized Born model is .* in this one, and {value} in the other"):
            hybrid.update(ReferenceEnergies({"SEP": 3.0}, model=hybrid.model, metadata={"gb": {**gb, name: value}}))
    assert hybrid.getReferenceEnergy("SEP") == 2.0


def test_a_blank_table_becomes_one_like_the_other():
    # It named no water density, so the runs with it were not corrected for their box.
    bundled, blank = ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json"), ReferenceEnergies()
    blank.update(bundled)
    assert (blank.forcefield, blank.waterModel, blank.model, blank.temperature, blank.waterDensity) == (
        "amber10", "tip3p", "charge_accumulation", 298.15, bundled.waterDensity) and blank.asDict()["residues"] == bundled.asDict()["residues"]
    named = ReferenceEnergies(forcefield="mine", waterDensity=bundled.waterDensity + 1.0)                       # (what it says of itself stays)
    named.update(bundled)
    assert named.forcefield == "mine" and named.waterModel == "tip3p" and named.waterDensity == bundled.waterDensity + 1.0
    assert named.getReferenceEnergy("CYS") == pytest.approx(bundled.getReferenceEnergy("CYS") - 2.2235)
    assert bundled == ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json")


def test_the_residues_of_a_table_and_what_each_has_values_under_are_listed():
    table = _table()
    assert table.getResidues() == ["AS4", "HIP", "LIG"]
    assert table.getChannels("AS4") == ["default"] and table.getChannels("HIP") == ["HD1", "HE2"]
    assert table.getChannels("LIG") == ["default", "H7"]                  # in the order they were given
    table.setReferenceEnergy("TYR", 1.0)
    table.setReferenceEnergy("AS4", 2.0, proton="HD21")
    assert table.getResidues() == ["AS4", "HIP", "LIG", "TYR"] and table.getChannels("AS4") == ["default", "HD21"]
    table.getResidues().append("NEW")                                     # lists of their own
    table.getChannels("HIP").append("HX")
    assert table.getResidues() == ["AS4", "HIP", "LIG", "TYR"] and table.getChannels("HIP") == ["HD1", "HE2"]
    assert ReferenceEnergies().getResidues() == []
    assert ReferenceEnergies({"TYR": 1.0, "AS4": 2.0}).getResidues() == ["TYR", "AS4"]   # not by name
    with pytest.raises(KeyError, match="no reference energy for residue 'ASP' .it holds AS4, HIP, LIG, TYR."):
        table.getChannels("ASP")
    with pytest.raises(TypeError, match="must be given by name"):
        table.getChannels(None)


def _calibrated_table():
    """A table as the calibration returns it, with what was measured for each channel beside it."""
    from protonica.calibration import ChannelCalibration
    measured = {"CYS": {"default": ChannelCalibration(1.0, 0.1, 0.55, 1.5, 8.5)},
                "HIP": {"HD1": ChannelCalibration(2.0, 0.2), "HE2": ChannelCalibration(3.0, 0.3)}}
    table = ReferenceEnergies({residue: {key: channel.value for key, channel in channels.items()}
                               for residue, channels in measured.items()})
    table._calibrations = measured
    return table, measured


def test_what_a_calibration_measured_is_read_by_residue_and_proton():
    table, measured = _calibrated_table()
    assert table.getReferenceEnergy("CYS") == 1.5            # the refined value is the table's
    assert table.getChannelCalibration("CYS") is measured["CYS"]["default"]
    # looked up as a value is: the residue's default answers for a proton without a channel
    assert table.getChannelCalibration("CYS", proton="HG") is measured["CYS"]["default"]
    assert table.getChannelCalibration("HIP", proton="HE2") is measured["HIP"]["HE2"]
    for residue, proton, named in (("HIP", None, "HIP:default"), ("HIP", "HZ1", "HIP:HZ1"), ("AS4", None, "AS4:default")):
        with pytest.raises(KeyError, match=rf"no calibration of {named} is kept with this table \(it has "
                                           r"CYS:default, HIP:HD1, HIP:HE2\)"):
            table.getChannelCalibration(residue, proton)
    with pytest.raises(TypeError, match="A residue must be given by name"):
        table.getChannelCalibration(3)


def test_what_a_calibration_measured_stays_what_it_was_and_is_not_written():
    table, measured = _calibrated_table()
    table.setReferenceEnergy("CYS", 7.0)
    assert table.getChannelCalibration("CYS").value == 1.5 and table.getReferenceEnergy("CYS") == 7.0
    # a copy has it as well, its own; a file does not hold it, and a table that is read has none
    copied = table.copy()
    assert copied.getChannelCalibration("CYS") == measured["CYS"]["default"]
    assert copied.getChannelCalibration("CYS") is not measured["CYS"]["default"]
    assert set(table.asDict()) == {"metadata", "residues"}
    again = ReferenceEnergies.load(io.StringIO(_written(table)))
    assert again == table                                    # (nor is it compared)
    for other in (again, ReferenceEnergies({"CYS": 7.0}), ReferenceEnergies.fromDict(table.asDict())):
        with pytest.raises(KeyError, match="no calibration of CYS:default is kept with this table .it has none: it was "
                                           "made by hand or read from a file, which does not hold them"):
            other.getChannelCalibration("CYS")


def test_the_module_is_imported_without_openmm():
    code = ("import sys; import protonica.referenceenergies as m; "
            "t = m.ReferenceEnergies.load('amber10_tip3p/charge_accumulation.json'); "
            "t.setReferenceEnergy('AS4', 1.0); assert t.getReferenceEnergy('AS4') == 1.0; "
            "assert 'openmm' not in sys.modules, 'openmm was imported'")
    root = os.path.dirname(os.path.dirname(os.path.abspath(str(DATA_DIR))))
    done = subprocess.run([sys.executable, "-B", "-c", code], cwd=root, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# ---------------------------------------------------------------------------
# The water model of a system, recognized from one of its molecules
# ---------------------------------------------------------------------------

def _waters(files, count=2, name="HOH"):
    """``count`` water molecules as the force field of ``files`` makes them: topology and System."""
    from openmm import Vec3, app, unit
    forcefield = app.ForceField(*files)
    topology = app.Topology()
    chain = topology.addChain()
    positions = []
    for i in range(count):
        residue = topology.addResidue(name, chain)
        oxygen = topology.addAtom("O", app.element.oxygen, residue)
        for hydrogen in ("H1", "H2"):
            topology.addBond(oxygen, topology.addAtom(hydrogen, app.element.hydrogen, residue))
        positions += [Vec3(i, 0, 0), Vec3(i + 0.09572, 0, 0), Vec3(i - 0.024, 0.0927, 0)]
    modeller = app.Modeller(topology, positions * unit.nanometer)
    modeller.addExtraParticles(forcefield)                   # the sites of a four- or five-point water
    return modeller.topology, forcefield.createSystem(modeller.topology)


# Every file of OpenMM that brings one of the eight models: by itself, and with Amber's ions.
_WATER_FILES = {
    "tip3p": ["tip3p.xml", "amber14/tip3p.xml", "amber19/tip3p.xml"],
    "tip3pfb": ["tip3pfb.xml", "amber14/tip3pfb.xml", "amber19/tip3pfb.xml"],
    "spce": ["spce.xml", "amber14/spce.xml", "amber19/spce.xml"],
    "opc3": ["opc3.xml", "amber14/opc3.xml", "amber19/opc3.xml"],
    "tip4pew": ["tip4pew.xml", "amber14/tip4pew.xml", "amber19/tip4pew.xml"],
    "tip4pfb": ["tip4pfb.xml", "amber14/tip4pfb.xml", "amber19/tip4pfb.xml"],
    "opc": ["opc.xml", "amber14/opc.xml", "amber19/opc.xml"],
    "tip5p": ["tip5p.xml"],
}


def test_the_table_of_water_models_is_the_eight_of_openmm():
    from protonica.referenceenergies import WATER_MODELS
    assert sorted(WATER_MODELS) == sorted(_WATER_FILES)
    assert {name: row[0] for name, row in WATER_MODELS.items()} == {
        "tip3p": 3, "tip3pfb": 3, "spce": 3, "opc3": 3, "tip4pew": 4, "tip4pfb": 4, "opc": 4, "tip5p": 5}


@pytest.mark.parametrize("model, file", [(model, file) for model, files in _WATER_FILES.items()
                                         for file in files])
def test_each_water_model_is_recognized_as_the_installed_openmm_builds_it(model, file):
    # The table is read against OpenMM's own files, so that a model whose numbers a release of
    # OpenMM changes is found here and not in a run that takes another model's table.
    from protonica.referenceenergies import waterModelOf
    topology, system = _waters([file])
    assert waterModelOf(topology, system) == (model, model)


@pytest.mark.parametrize("file, particles", [
    ("charmm36/water.xml", 3), ("charmm36/spce.xml", 3), ("charmm36/tip4pew.xml", 4),
    ("charmm36/tip5p.xml", 5), ("charmm36/tip4p2005.xml", 4), ("swm4ndp.xml", 5),
])
def test_a_water_that_is_none_of_the_table_is_described_and_not_guessed(file, particles):
    # The waters of the CHARMM files keep the oxygen's Lennard-Jones terms out of the
    # NonbondedForce, so their numbers there are no model's; a polarizable water is none either.
    from protonica.referenceenergies import waterModelOf
    name, found = waterModelOf(*_waters([file]))
    assert name is None
    assert found.startswith(f"a water of {particles} particles with hydrogen charges of ")
    assert found.endswith("which is none of tip3p, tip3pfb, spce, opc3, tip4pew, tip4pfb, opc, tip5p")


def test_the_water_is_read_from_the_first_water_residue_whatever_it_is_called():
    from openmm import app
    from protonica.referenceenergies import waterModelOf
    topology, system = _waters(["spce.xml"], name="HOH")
    for residue in topology.residues():
        residue.name = "WAT"                                 # as an Amber topology calls it
    assert waterModelOf(topology, system) == ("spce", "spce")
    # a solute before the water is passed over: only a residue of a water's name is read
    solute = app.Topology()
    chain = solute.addChain()
    solute.addAtom("NA", app.element.sodium, solute.addResidue("NA", chain))
    assert waterModelOf(solute, system) == (None, "no water (no residue of a water's name in the topology)")


def test_a_water_within_the_tolerance_of_a_model_is_that_model_and_one_outside_is_not():
    # tip3pfb and spce, the two closest models, differ by 1e-3 in the hydrogen's charge.
    from openmm import NonbondedForce
    from protonica.referenceenergies import waterModelOf
    topology, system = _waters(["spce.xml"])
    nonbonded = next(force for force in system.getForces() if isinstance(force, NonbondedForce))
    first = list(next(topology.residues()).atoms())

    def scaled(index, charge=1.0, sigma=1.0, epsilon=1.0):
        q, s, e = nonbonded.getParticleParameters(first[index].index)
        nonbonded.setParticleParameters(first[index].index, q * charge, s * sigma, e * epsilon)

    scaled(1, charge=1 + 5e-5), scaled(0, sigma=1 - 5e-5, epsilon=1 + 5e-5)
    assert waterModelOf(topology, system)[0] == "spce"
    for change in (dict(index=1, charge=1 + 3e-4), dict(index=0, sigma=1 + 3e-4), dict(index=0, epsilon=1 + 3e-4)):
        scaled(**change)
        assert waterModelOf(topology, system)[0] is None, change
        scaled(change.pop("index"), **{name: 1 / factor for name, factor in change.items()})
        assert waterModelOf(topology, system)[0] == "spce"
    # one hydrogen of the two is not enough
    scaled(2, charge=0.9)
    name, found = waterModelOf(topology, system)
    assert name is None and "0.4238" in found and "0.38142" in found


def test_what_is_no_water_model_is_said_in_words():
    from openmm import System, app
    from protonica.referenceenergies import waterModelOf
    topology, system = _waters(["tip3p.xml"], count=3)
    assert waterModelOf(topology, System()) == (None, "water in a System without a NonbondedForce")
    # the last water residue has an atom more than the first
    last = list(topology.residues())[-1]
    extra = topology.addAtom("M", None, last)
    assert waterModelOf(topology, system) == (
        None, "water residues that do not all have 3 atoms, as the first has")
    # a first water residue whose atoms are not an oxygen and two hydrogens by element
    odd = app.Topology()
    residue = odd.addResidue("HOH", odd.addChain())
    for name in ("O", "H1", "H2"):
        odd.addAtom(name, app.element.oxygen if name == "O" else None, residue)
    assert waterModelOf(odd, system) == (
        None, "a water residue (HOH) with 1 oxygen and 0 hydrogen atoms by element")
    assert extra.residue is last


def test_the_numbers_of_a_model_on_another_number_of_particles_are_none_of_them():
    from openmm import NonbondedForce
    from protonica.referenceenergies import WATER_MODELS, waterModelOf
    topology, system = _waters(["tip4pew.xml"])              # four particles to a molecule
    nonbonded = next(force for force in system.getForces() if isinstance(force, NonbondedForce))
    _particles, charge, sigma, epsilon = WATER_MODELS["tip3p"]
    for atom in next(topology.residues()).atoms():
        if atom.element is not None:
            nonbonded.setParticleParameters(atom.index, *((-2 * charge, sigma, epsilon)
                                                           if atom.element.symbol == "O" else (charge, 1.0, 0.0)))
    name, found = waterModelOf(topology, system)
    assert name is None and found.startswith("a water of 4 particles with hydrogen charges of 0.417 and 0.417 e")


# ---------------------------------------------------------------------------
# The force field of titration sites, and the table that is found for a simulation
# ---------------------------------------------------------------------------

_AMBER10, _FF19SB = "amber10-constph.xml", "ff19SB-constph.xml"


def _site(key, sources, proton="H", family=None):
    """A site of two states read from ``sources``, whose ``proton`` has a charge in the first only."""
    from protonica.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite
    states = [ProtonationState(atoms=[Atom(proton, 0, NonBondedParams(charge, 0.1, 0.0))], protonCount=count,
                               source=source)
              for (charge, count), source in zip(((0.4, 1), (0.0, 0)), sources)]
    return TitrationSite(residueIndex=0, residueName=key, protonationStates=states, family=family)


def test_the_functions_that_find_a_table_are_public():
    import protonica.referenceenergies as module
    assert module.__all__ == ["ReferenceEnergies", "findReferenceEnergies", "forceFieldOf", "waterModelOf"]


def test_a_table_records_how_much_of_its_boxes_was_water(tmp_path):
    from openmm import unit
    for given in (32.3, 32.3 / unit.nanometer**3, 0.0323 / unit.angstrom**3):
        table = ReferenceEnergies({"AS4": -160.0}, waterDensity=given)
        assert table.waterDensity == pytest.approx(32.3)
        table.save(str(tmp_path / "table.json"))
        assert ReferenceEnergies.load(str(tmp_path / "table.json")).waterDensity == pytest.approx(32.3)
    assert ReferenceEnergies().waterDensity is None
    with pytest.raises(TypeError, match="waterDensity must be a quantity compatible with nanometer"):
        ReferenceEnergies(waterDensity=32.3 * unit.nanometer)
    assert ReferenceEnergies(ionicStrength=0.0).ionicStrength == 0.0
    for given, said in (({"waterDensity": math.nan}, "water density has to be a finite number, and is nan"),
                        ({"waterDensity": 0}, "water density has to be above zero, and is 0"),
                        ({"waterDensity": -32.3}, "water density has to be above zero, and is -32.3"),
                        ({"temperature": 0.0}, "temperature has to be above zero"),
                        ({"temperature": math.inf}, "temperature has to be a finite number"),
                        ({"ionicStrength": -0.1}, "ionic strength has to be zero or more, and is -0.1")):
        with pytest.raises(ValueError, match=said):
            ReferenceEnergies(**given)
    # The bundled ones of the NCMC engine say it. That of the hybrid engine does not depend on it.
    assert ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json").waterDensity == 32.3
    assert ReferenceEnergies.load("ff19sb_opc/charge_accumulation.json").waterDensity == 32.6
    assert ReferenceEnergies.load("amber10_tip3p/hybrid_obc1.json").waterDensity is None


@pytest.mark.parametrize("model, file, packed", [
    ("tip3p", "tip3p.xml", "tip3p"), ("tip3pfb", "amber14/tip3pfb.xml", "tip3p"), ("spce", "amber14/spce.xml", "spce"),
    ("opc3", "amber19/opc3.xml", "tip3p"), ("tip4pew", "amber14/tip4pew.xml", "tip4pew"), ("tip4pfb", "amber14/tip4pfb.xml", "tip4pew"),
    ("opc", "amber19/opc.xml", "tip4pew"), ("tip5p", "tip5p.xml", "tip5p"),
])
def test_each_water_raises_the_potential_by_the_second_moment_of_its_charges(model, file, packed):
    # sum(q r^2) / (6 eps0) of a molecule as the force field holds it, with 138.935 kJ/mol nm = 1 / (4 pi eps0).
    import openmm as mm
    from openmm import app, unit
    from protonica.referenceenergies import WATER_DENSITIES, WATER_MODELS, WATER_POTENTIALS, waterModelOf
    assert list(WATER_POTENTIALS) == list(WATER_DENSITIES) == list(WATER_MODELS)
    assert 0.97 < 18.015 * WATER_DENSITIES[model] / 602.214 < 1.01                          # g/cm^3
    forcefield = app.ForceField(file)
    modeller = app.Modeller(app.Topology(), [] * unit.nanometer)
    modeller.addSolvent(forcefield, model=packed, boxSize=mm.Vec3(1.9, 1.9, 1.9) * unit.nanometer)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer)
    assert waterModelOf(modeller.topology, system)[0] == model
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(modeller.positions)
    context.applyConstraints(1e-7)
    context.computeVirtualSites()
    positions = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    nonbonded = next(force for force in system.getForces() if isinstance(force, mm.NonbondedForce))
    atoms = [atom.index for atom in next(modeller.topology.residues()).atoms()]
    moment = sum(nonbonded.getParticleParameters(atom)[0]._value * float(((positions[atom] - positions[atoms[0]]) ** 2).sum())
                 for atom in atoms)
    assert WATER_POTENTIALS[model] == pytest.approx(moment * 138.935456 * 4.0 * math.pi / 6.0, rel=2e-4, abs=1e-4)


def test_the_force_field_of_sites_is_the_bundled_file_all_their_states_were_read_from():
    from protonica.referenceenergies import forceFieldOf
    assert forceFieldOf([_site("CYS", [_AMBER10] * 2)]) == ("amber10", "amber10")
    assert forceFieldOf([_site("CYS", [_FF19SB] * 2), _site("LYS", [_FF19SB] * 2)]) == ("ff19sb", "ff19sb")
    assert forceFieldOf(iter([_site("CYS", [_AMBER10] * 2)])) == ("amber10", "amber10")       # any iterable


@pytest.mark.parametrize("sites, found", [
    (lambda: [], "no titration site"),
    (lambda: [_site("CYS", [None, None]), _site("LYS", [_AMBER10, None]), _site("CYS", [None, None])],
     "states made by hand, which record no file they were read from (those of CYS, LYS)"),
    (lambda: [_site("CYS", [_AMBER10] * 2), _site("ONE", [None] * 2, family="MINE")],
     "states made by hand, which record no file they were read from (those of MINE)"),
    (lambda: [_site("CYS", ["/data/mine.xml"] * 2)],
     "states read from /data/mine.xml, which is not a bundled constant-pH force field"),
    (lambda: [_site("CYS", ["/data/amber10-constph.xml"] * 2)],                       # a path is no bundled name
     "states read from /data/amber10-constph.xml, which is not a bundled constant-pH force field"),
    (lambda: [_site("CYS", ["<open file>"] * 2)],
     "states read from <open file>, which is not a bundled constant-pH force field"),
    (lambda: [_site("CYS", [_FF19SB] * 2), _site("LYS", [_AMBER10] * 2)],
     "states read from 2 files (amber10-constph.xml, ff19SB-constph.xml)"),
    (lambda: [_site("CYS", [_AMBER10, "/data/mine.xml"])],
     "states read from 2 files (/data/mine.xml, amber10-constph.xml)"),
    (lambda: [_site("CYS", [_AMBER10 + " (Lennard-Jones parameters of SH from another file)"] * 2)],
     "states read from amber10-constph.xml (Lennard-Jones parameters of SH from another file), which are not "
     "the states of that file alone"),
    (lambda: [_site("CYS", ["/data/mine.xml (Lennard-Jones parameters of SH from another file)"] * 2)],
     "states read from /data/mine.xml (Lennard-Jones parameters of SH from another file), which is not a "
     "bundled constant-pH force field"),
])
def test_sites_that_are_not_those_of_one_bundled_file_have_no_force_field_and_words_for_why(sites, found):
    from protonica.referenceenergies import forceFieldOf
    assert forceFieldOf(sites()) == (None, found)


def test_the_table_of_a_simulation_is_found_from_its_sites_its_water_and_its_engine():
    from protonica.hybrid import HybridGBEngine
    from protonica.ncmc import NCMCEngine
    from protonica.referenceenergies import findReferenceEnergies
    topology, system = _waters(["tip3p.xml"])
    underALatticeSum(system)
    sites = [_site("CYS", [_AMBER10] * 2, proton="HG"), _site("HIP", [_AMBER10] * 2, proton="HD1")]
    found = findReferenceEnergies(sites, topology, system, NCMCEngine())
    assert found == ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json")
    again = findReferenceEnergies(iter(sites), topology, system, NCMCEngine())
    assert again == found and again is not found                 # a table of the caller's own
    hybrid = findReferenceEnergies(sites, topology, system, HybridGBEngine())
    assert hybrid == ReferenceEnergies.load("amber10_tip3p/hybrid_obc1.json")
    # without sites there is nothing to look up: an empty table, whatever the rest is
    assert findReferenceEnergies([], None, None, None) == ReferenceEnergies()


def test_a_table_is_found_only_if_it_holds_every_titratable_proton_of_the_sites():
    # By the acceptance's own account of what a move reads: the value of the proton, or the
    # default of its residue. Histidine has a value for each of its two protons and no default.
    from protonica.ncmc import NCMCEngine
    from protonica.referenceenergies import findReferenceEnergies
    topology, system = _waters(["tip3p.xml"])
    underALatticeSum(system)

    def find(*sites):
        return findReferenceEnergies(list(sites), topology, system, NCMCEngine())
    find(_site("CYS", [_AMBER10] * 2, proton="HX"))             # the default of CYS serves any proton
    find(_site("HIP", [_AMBER10] * 2, proton="HE2"))
    with pytest.raises(ValueError, match=r"^The bundled table amber10_tip3p/charge_accumulation\.json holds no "
                                         r"reference energy for HIP:HX, DG:H1, which titrate in this simulation "
                                         r"\(the table holds AS4, CYS, GL4, HIP, LYS, TYR\)\. Leave their "
                                         r"residues out of the titration, or pass a table that holds them as "
                                         r"referenceEnergies=\.$"):
        find(_site("HIP", [_AMBER10] * 2, proton="HX"), _site("CYS", [_AMBER10] * 2, proton="HG"),
             _site("DG", [_AMBER10] * 2, proton="H1"), _site("DG", [_AMBER10] * 2, proton="H1"))
    # a site goes by its family where it has one, not by the name of its residue
    with pytest.raises(ValueError, match=r"holds no reference energy for NTERM:H, which"):
        find(_site("CYS", [_AMBER10] * 2, family="NTERM"))
    find(_site("NCYS", [_AMBER10] * 2, family="CYS"))
    # an atom that keeps its charge in every state is no titratable proton, and needs no value
    site = _site("DG", [_AMBER10] * 2, proton="H1")
    changeAtoms(site, lambda _state, _place, atom: replace(atom, nonbondedParams=replace(atom.nonbondedParams, charge=0.4)))
    find(site)


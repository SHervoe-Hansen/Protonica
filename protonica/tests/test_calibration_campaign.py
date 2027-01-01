"""
Tests for a calibration campaign that many jobs share.

They cover its tasks and table, how the tasks are shared, what a stopped job leaves behind, and the
command with its settings file.
"""
import io
import json
import math
import os
import pathlib
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
import types
import warnings

import numpy as np
import openmm as mm
import pytest
from openmm import Platform, app
from openmm import unit as u

import protonica.calibration._campaign as campaigns
import protonica.calibration._claims as claims
import protonica.calibration._windows as windows
from protonica.calibration import (
    CalibrationCampaign,
    CalibrationProtocol,
    MbarChargingResult,
    buildPeptide,
    buildSolvatedModelCompound,
    calibrateReferenceEnergies,
    chargingFreeEnergyMBAR,
    combineChannel,
    discoverModelCompounds,
)
from protonica.calibration._charging import _protocolOf
from protonica.calibration._compounds import _structureToDict, _solvatedCompound, _structureFromDict
from protonica.calibration._validation import _titrate
from protonica.calibration._windows import KeptPieces, writeWhole
from protonica.cphforcefield import CpHForceField
from protonica.cphsimulation import CpHSimulation
from protonica.referenceenergies import ReferenceEnergies
from protonica.tests.test_calibration import _toy_charge_sim

_FILES = ["amber10-constph.xml", "tip3p.xml"]
_TINY = CalibrationProtocol(numWindows=3, equilibrationSteps=4, productionSteps=40, sampleInterval=4, numBootstrap=10, seed=1)
_BOX = {"padding": 0.9, "nonbondedCutoff": 0.7, "minimizeIterations": 10, "equilibrationSteps": 5, "barostatInterval": 5}
_CPU = {"platform": Platform.getPlatformByName("CPU"), "platformProperties": {"Threads": "1"}}


def _campaign(directory, structures=("CYS",), **settings):
    return CalibrationCampaign(directory, list(structures) if isinstance(structures, tuple) else structures, _FILES,
                               **{"protocol": _TINY, "solvation": _BOX, "seed": 7, **settings})


# ---------------------------------------------------------------------------
# One campaign from its structures to its table
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """Run a campaign of two compounds with five free energies and as little sampling as possible."""
    path = tmp_path_factory.mktemp("campaign") / "two"
    campaign = _campaign(path, ("CYS", "ASP"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                              # about windows that are too short and barely overlap
        campaign.table = campaign.run(verbose=False, **_CPU)
    campaign.path = path
    return campaign


def _results(campaign):
    return [json.loads((campaign.path / f"task_{task.index:03d}" / "result.json").read_text()) for task in campaign.tasks]


def test_campaign_has_one_task_per_state_pair(done):
    assert [(task.index, task.compound, task.residue, task.channel, task.protonatedState, task.deprotonatedState, task.side)
            for task in done.tasks] == [(0, "CYS", "CYS", "default", 0, 1, "protonated"),
                                        *((k, "ASP", "AS4", "default", k, 0, "protonated") for k in range(1, 5))]
    assert str(done.tasks[2]) == "ASP (AS4, state 2 to 0)"
    assert "5 of 5 tasks done" in repr(done)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_campaign_table_is_built_from_task_results(done, tmp_path):
    results, table = _results(done), done.getReferenceEnergies()
    acid = combineChannel([one["deltaG"] for one in results[1:]], [one["std"] for one in results[1:]], 298.15)
    waters = {name: done._record["compounds"][name]["waters"] for name in ("CYS", "ASP")}
    densities = {"CYS": waters["CYS"] / results[0]["volumeMean"], "AS4": waters["ASP"] / np.mean([one["volumeMean"] for one in results[1:]])}
    assert table.waterDensity == pytest.approx(np.mean(list(densities.values())))
    # Each box has its own water content, and the energies are given for the water density of the
    # table. The correction is 2.2235 kJ/mol for each additional water molecule per nm^3.
    assert abs(densities["CYS"] - densities["AS4"]) > 0.01
    for residue, measured in (("CYS", results[0]["deltaG"]), ("AS4", acid[0])):
        assert table.getReferenceEnergy(residue) == pytest.approx(measured + 2.2235 * (densities[residue] - table.waterDensity))
    assert table.getChannelCalibration("AS4").std == pytest.approx(acid[1])
    assert (table.forcefield, table.waterModel, table.model, table.temperature) == ("amber10", "tip3p", "charge_accumulation", 298.15)
    record = table.asDict()["metadata"]["calibration"]
    assert record["channels"]["AS4:default"]["tasks"] == [1, 2, 3, 4] and set(record["channels"]["AS4:default"]["symmetry"]) >= {"syn", "anti"}
    assert sorted(task["proton"] for task in record["tasks"][1:]) == ["HD11", "HD12", "HD21", "HD22"]
    assert record["settings"]["protocol"]["numWindows"] == 3 and record["tasks"][0]["versions"]["openmm"] == record["versions"]["openmm"]
    # The run that finished the last task returned and wrote the table. It is an ordinary table.
    assert done.table == table == ReferenceEnergies.load(done.path / "reference_energies.json")
    table.save(tmp_path / "again.json")
    assert ReferenceEnergies.load(tmp_path / "again.json") == table


def test_unreliable_task_results_warn(done, tmp_path):
    shutil.copytree(done.path, tmp_path / "c")
    campaign = CalibrationCampaign(tmp_path / "c")

    def said(overlaps, energies):
        for task, overlap, deltaG in zip(campaign.tasks[1:], overlaps, energies):
            path = tmp_path / "c" / f"task_{task.index:03d}" / "result.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), "overlapMin": overlap, "deltaG": deltaG, "std": 0.1}))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            campaign.getReferenceEnergies()
        assert all(one.filename == __file__ for one in caught)
        return [str(one.message) for one in caught if "AS4" in str(one.message)]
    oxygen = [task["proton"][:3] for task in _results(done)[1:]]
    assert said([0.3] * 4, [-100.0] * 4) == []
    assert [one[:77] for one in said([0.3, 0.02, 0.3, 0.02], [-100.0] * 4)] == [
        "AS4:default: two neighboring windows of task 2, 4 hardly overlap, so its free"]
    assert [one[:98] for one in said([0.3] * 4, [-100.0 if one == "HD1" else -104.0 for one in oxygen])] == [
        "AS4:default: the two oxygens of the acid are equivalent, but they gave different free energies (\"s"]


def test_table_is_refused_while_tasks_are_missing(tmp_path):
    campaign = _campaign(tmp_path / "c", ("HIS",))
    with pytest.raises(ValueError, match=r"2 of 2 tasks are not finished: 0 \(HIS \(HIP:HD1, state 0 to 2\)\), 1.*wrong values"):
        campaign.getReferenceEnergies()


def test_status_reports_done_tasks_and_results(done, capsys):
    assert [one.state for one in done.getStatus()] == ["done"] * 5 and all(one.progress == 1.0 for one in done.getStatus())
    done.printStatus()
    printed = capsys.readouterr().out
    assert "5 done ━━━" in printed and "too small, use more windows" in printed
    assert f"{_results(done)[0]['deltaG']:9.2f} ± {_results(done)[0]['std']:.2f} kJ/mol" in printed


def test_campaign_is_opened_by_directory_alone(done, monkeypatch):
    monkeypatch.chdir(os.path.dirname(done.directory))
    again = CalibrationCampaign("two")
    monkeypatch.chdir("/")
    assert again.tasks == done.tasks and again.protocol == _TINY and all(one.state == "done" for one in again.getStatus())
    for settings, named in ({"protocol": "production"}, "protocol"), ({"temperature": 298.15 * u.kelvin, "seed": 7}, "temperature, seed"), \
            ({"forcefieldFiles": _FILES}, "forcefieldFiles"):        # they would be ignored
        with pytest.raises(TypeError, match=f"^{named} cannot be given without structures"):
            CalibrationCampaign(done.directory, **settings)


@pytest.mark.parametrize("change, said", [
    ({"temperature": 310.0 * u.kelvin}, "temperature is 298.15 there and 310.0 here"),
    ({"pressure": None}, "pressure is 1.0 there and not set here"),
    ({"solvation": {**_BOX, "padding": 10.0 * u.angstrom}}, "solvation: padding is 0.9 there and 1.0 here"),
    ({"protocol": "quick"}, "protocol: numWindows is 3 there and 8 here"),
    ({"pKas": {"CYS": 8.0}}, "pKas: CYS is not set there and 8.0 here"),
    ({"structures": ("CYS",)}, "structures: ASP is ACE-ASP-NME.pdb there and not set here"),
    ({"structures": {name: {"file": discoverModelCompounds()[name], "residues": ["2"]} for name in ("CYS", "ASP")}},
     "structures: residues of ASP is not set there and ['2'] here"),
    ({"seed": 8}, "seed is 7 there and 8 here")])
def test_campaign_with_other_settings_is_refused(done, change, said):
    with pytest.raises(ValueError, match="was created with other settings:.*") as refused:
        _campaign(done.directory, **{"structures": ("CYS", "ASP"), **change})
    assert said in str(refused.value)
    _campaign(done.directory, ("CYS", "ASP"), seed=None)             # no seed is requested here


# ---------------------------------------------------------------------------
# The contents of a campaign
# ---------------------------------------------------------------------------

def test_campaign_keeps_copies_of_user_files(tmp_path):
    mine = tmp_path / "mine"
    mine.mkdir()
    ff = mine / "my_ff.xml"
    ff.write_bytes(open(CpHForceField._resolveXmlPath("amber10-constph.xml"), "rb").read())
    pdb = mine / "cys.pdb"
    pdb.write_bytes(open(discoverModelCompounds()["CYS"], "rb").read())
    settings = {"protocol": _TINY, "solvation": _BOX, "forcefield": "mine"}
    campaign = CalibrationCampaign(tmp_path / "c", {"mine": str(pdb)}, [str(ff), "tip3p.xml"], **settings)
    assert campaign.tasks[0].compound == "mine" and campaign._record["labels"]["forcefield"] == "mine"
    text = ff.read_text()
    ff.write_text(text.replace("</ForceField>", "<!-- another --></ForceField>"))
    with pytest.raises(ValueError, match=r"forcefieldFiles: the content of a file has changed\. Use another directory for the new settings.*To "
                                         r"continue the existing campaign, open it with its directory only"):
        CalibrationCampaign(tmp_path / "c", {"mine": str(pdb)}, [str(ff), "tip3p.xml"], **settings)
    ff.unlink()
    pdb.rename(mine / "moved.pdb")
    with pytest.raises(FileNotFoundError, match=r"These files no longer exist: .*cys\.pdb, .*my_ff\.xml\. .*its directory only"):
        CalibrationCampaign(tmp_path / "c", {"mine": str(pdb)}, [str(ff), "tip3p.xml"], **settings)
    assert CalibrationCampaign(tmp_path / "c")._simulation("mine", start=False).system.getNumParticles() > 300
    # A file that includes other files stays in its place, because the included files are found
    # relative to it.
    (mine / "core.xml").write_text(text)
    ff.write_text('<ForceField><Include file="core.xml"/></ForceField>')
    other = CalibrationCampaign(tmp_path / "d", {"mine": str(mine / "moved.pdb")}, [str(ff), "tip3p.xml"], **settings)
    assert other._file("my_ff.xml") == str(ff) and [one for one in os.listdir(tmp_path / "d" / other._record["files"]) if one.endswith("ml")] == []
    (mine / "core.xml").write_text(text.replace('charge="0.4157"', 'charge="0.4158"').replace('charge="-0.4157"', 'charge="-0.4158"'))
    with pytest.raises(ValueError, match=r"The versions are the same, so another file must have changed\. The campaign has no copies of the files "
                                         r"that a force-field file includes"):
        other.run(verbose=False, **_CPU)


def test_structure_is_restored_from_its_record():
    forcefield = CpHForceField(*_FILES)
    made = _solvatedCompound(app.PDBFile(discoverModelCompounds()["ASP"]), forcefield, padding=0.9)
    again = _structureFromDict(json.loads(json.dumps(_structureToDict(made.topology, made.positions))))
    assert np.array_equal(np.array(again.positions.value_in_unit(u.nanometer)), np.array(made.positions.value_in_unit(u.nanometer)))
    for one, other in ((made.topology, again.topology),):
        assert [(a.name, a.element, a.id, a.residue.name, a.residue.id, a.residue.chain.id) for a in one.atoms()] == \
            [(a.name, a.element, a.id, a.residue.name, a.residue.id, a.residue.chain.id) for a in other.atoms()]
        assert [(a.index, b.index) for a, b in one.bonds()] == [(a.index, b.index) for a, b in other.bonds()]
        assert np.array_equal(np.array(one.getPeriodicBoxVectors()._value), np.array(other.getPeriodicBoxVectors()._value))
    again.addTitratableHydrogens(forcefield, pH=None)
    assert [site.referenceKey for site in again.getTitrationSites()] == ["AS4"] and again.topology.getNumAtoms() == made.topology.getNumAtoms()


@pytest.mark.parametrize("settings, error, said", [
    ({"structures": ("CYS", "XYZ")}, ValueError, r"Protonica has no compound XYZ\. The bundled compounds are ASP, CYS,.*NTERM"),
    ({"solvation": {"engine": None}}, TypeError, "does not accept engine"),
    ({"solvation": {"pinBoxAfterEquilibration": True}}, TypeError, "does not accept pinBoxAfterEquilibration"),
    ({"solvation": {"padding": 1.0 * u.kelvin}}, TypeError, "padding must be a quantity compatible with nanometer"),
    ({"protocol": "best"}, ValueError, r"There is no schedule 'best'\. The schedules are 'quick', 'standard', 'production'"),
    ({"neutralize": "no"}, TypeError, "neutralize must be True or False, not 'no'"),
    ({"structures": ()}, ValueError, "A campaign needs at least one compound, but structures= is empty"),
    ({"structures": {}}, ValueError, "A campaign needs at least one compound, but structures= is empty"),
    ({"structures": {"CYS": {"path": "x.pdb"}}}, ValueError, 'a mapping with "file" and optionally "residues"')])
def test_refused_campaign_leaves_no_files(tmp_path, settings, error, said):
    with pytest.raises(error, match=said):
        _campaign(tmp_path / "c", **settings)
    assert not (tmp_path / "c" / "campaign.json").exists() and not list((tmp_path / "c").glob("made-*") if (tmp_path / "c").exists() else [])


def test_concurrent_creation_makes_one_campaign(tmp_path):
    made, barrier = [], threading.Barrier(4)

    def make(seed):
        barrier.wait()
        made.append(CalibrationCampaign(tmp_path / "c", ["CYS"], _FILES, protocol=_TINY, solvation=_BOX))
    crowd = [threading.Thread(target=make, args=(seed,)) for seed in range(4)]
    [one.start() for one in crowd]
    [one.join() for one in crowd]
    assert len(made) == 4 and len({one._record["seed"] for one in made}) == 1
    assert sorted(os.listdir(tmp_path / "c")) == ["campaign.json", made[0]._record["files"]]


def test_interrupted_creation_leaves_whole_campaign_or_none(tmp_path, monkeypatch):
    # If the campaign was not created, its files are removed again. It counts as created if the
    # interruption comes when campaign.json already exists.
    stop = {"at": 0, "seen": 0}

    def interrupted(path, *arguments, **settings):
        def line(frame, event, _argument):
            if event == "line":
                stop["seen"] += 1
                if stop["seen"] == stop["at"]:
                    raise KeyboardInterrupt
            return line
        if not path.endswith("campaign.json"):
            return writeWhole(path, *arguments, **settings)
        sys.settrace(lambda frame, event, _argument: line if frame.f_code is writeWhole.__code__ else None)
        try:
            return writeWhole(path, *arguments, **settings)
        finally:
            sys.settrace(None)
    monkeypatch.setattr(campaigns, "writeWhole", interrupted)
    monkeypatch.setattr(CalibrationCampaign, "_simulation", lambda self, *_arguments, real=CalibrationCampaign._simulation, kept=[], **settings:
                        kept[0] if kept else kept.append(real(self, *_arguments, **settings)) or kept[0])        # one simulation is enough for all calls
    whole, before = 0, sys.gettrace()
    try:
        for at in range(1, 40):
            stop.update(at=at, seen=0)
            directory = tmp_path / str(at)
            try:
                _campaign(directory)
            except KeyboardInterrupt:
                pass
            if stop["seen"] < at:
                break
            there = [name for name in os.listdir(directory) if not name.endswith(".tmp")]        # an unfinished temporary file may remain
            assert not there or sorted(there) == ["campaign.json", CalibrationCampaign(directory)._record["files"]], at
            whole += bool(there)
    finally:
        sys.settrace(before)
    assert at > 10 and 0 < whole < at - 1


def test_leftover_tasks_of_another_campaign_are_refused(tmp_path):
    # The results in the task folders do not say which campaign they belong to.
    _campaign(tmp_path / "c")
    os.makedirs(tmp_path / "c" / "task_000")
    _campaign(tmp_path / "c")
    os.remove(tmp_path / "c" / "campaign.json")
    with pytest.raises(ValueError, match=r"contains the tasks of a campaign whose campaign\.json is missing"):
        _campaign(tmp_path / "c")


def test_campaign_settings_are_applied_to_simulations(tmp_path, monkeypatch):
    own = {"padding": 0.8, "nonbondedCutoff": 7.0 * u.angstrom, "friction": 2.0 / u.picosecond, "timestep": 1.0 * u.femtosecond, "rigidWater": False,
           "minimize": False, "barostatInterval": 7, "equilibrationSteps": 0}
    campaign = _campaign(tmp_path / "c", temperature=310.0, pressure=2.0 * u.bar, solvation=own)
    simulation = campaign._simulation("CYS", platform=Platform.getPlatformByName("Reference"), seed=11)
    barostat, = (force for force in simulation.system.getForces() if isinstance(force, mm.MonteCarloBarostat))
    force, = (force for force in simulation.system.getForces() if isinstance(force, mm.NonbondedForce))
    assert (barostat.getDefaultPressure() / u.bar, barostat.getDefaultTemperature() / u.kelvin, barostat.getFrequency()) == (2.0, 310.0, 7)
    assert force.getCutoffDistance() / u.nanometer == pytest.approx(0.7) and simulation.temperature == 310.0 and simulation.seed == 11
    assert simulation.integrator.getStepSize() / u.picosecond == pytest.approx(0.001) and simulation.compoundIntegrator.getIntegrator(0).getFriction() * u.picosecond == 2.0
    assert simulation.system.getNumConstraints() < 2.5 * campaign._record["compounds"]["CYS"]["waters"]       # rigid water has three constraints per molecule
    free = _campaign(tmp_path / "d", pressure=None)._simulation("CYS", start=False, **_CPU)
    assert free.context.getPlatform().getPropertyValue(free.context, "Threads") == "1"
    assert not [force for force in free.system.getForces() if isinstance(force, mm.MonteCarloBarostat)]


def test_compound_box_has_requested_salt_and_ions(tmp_path):
    campaign = CalibrationCampaign(tmp_path / "c", ["LYS"], [*_FILES, "ions_jc_tip3p.xml"], protocol=_TINY, ionicStrength=0.4, neutralize=True,
                                   solvation={**_BOX, "positiveIon": "K+", "negativeIon": "Cl-"}, model="co-ion")
    names = [residue.name for residue in campaign._simulation("LYS", start=False).topology.residues() if residue.name != "HOH"][3:]
    assert set(names) == {"K", "CL"} and names.count("CL") == names.count("K") + 1             # one extra counterion for the charge of the lysine


def test_box_is_relaxed_at_start_and_not_on_resume(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path / "c", ("CYS",), pressure=2.0 * u.bar)
    real, asked = campaigns._simulationOf, []

    def simulationOf(*arguments, **settings):
        asked.append({name: settings.get(name) for name in ("minimize", "minimizeIterations", "equilibrationSteps", "pressure", "barostatInterval")})
        return real(*arguments, **{**settings, "equilibrationSteps": 0, "minimize": False})
    monkeypatch.setattr(campaigns, "_simulationOf", simulationOf)
    campaign._simulation("CYS", start=True)
    campaign._simulation("CYS", start=False)
    box = {"minimizeIterations": 10, "pressure": 2.0, "barostatInterval": 5}
    assert asked == [{"minimize": True, "equilibrationSteps": 5, **box}, {"minimize": False, "equilibrationSteps": 0, **box}]


def test_compounds_sharing_a_table_entry_are_refused(tmp_path):
    # Two compounds with the same site key would be combined as if they were two states of one acid.
    # The error would be small and go unnoticed.
    cysteine = discoverModelCompounds()["CYS"]
    with pytest.raises(ValueError, match="other: its site has the key CYS, which a site of one also has"):
        _campaign(tmp_path / "c", {"one": cysteine, "other": cysteine})
    assert os.listdir(tmp_path / "c") == []


def test_structure_without_titration_site_is_refused(tmp_path):
    alanine = tmp_path / "ala.pdb"
    alanine.write_text("".join(line for line in open(discoverModelCompounds()["CYS"]) if line[12:16].strip() not in ("SG", "HG"))
                       .replace("CYS", "ALA").replace(" HB2 ALA", " HB1 ALA").replace(" HB3 ALA", " HB2 ALA"))
    with pytest.raises(ValueError, match="^mine: The model compound has no titration site"):
        _campaign(tmp_path / "c", {"mine": str(alanine)})


def test_contradicting_label_warns_at_creation(tmp_path):
    with pytest.warns(UserWarning) as caught:
        CalibrationCampaign(tmp_path / "c", ["CYS"], _FILES, protocol=_TINY, solvation=_BOX, waterModel="opc", neutralize=True)
    assert [one.filename for one in caught] == [__file__] * 2
    assert "gets no label for its model" in str(caught[0].message) and "gets the label waterModel='opc'" in str(caught[1].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                               # raised only once, by the process that creates the campaign
        CalibrationCampaign(tmp_path / "c", ["CYS"], _FILES, protocol=_TINY, solvation=_BOX, waterModel="opc", neutralize=True)


def test_fingerprint_depends_on_atom_names():
    # Two compounds can by chance have the same System, so the fingerprint also depends on the atom
    # names.
    from protonica.calibration._windows import fingerprintOf
    names = ["CB", "SG"]

    def named():
        topology = app.Topology()
        residue = topology.addResidue("CYS", topology.addChain())
        for name in names:
            topology.addAtom(name, None, residue)
        return types.SimpleNamespace(system=mm.System(), topology=topology)
    first = fingerprintOf(named())
    assert fingerprintOf(named()) == first
    names[0] = "CA"
    assert fingerprintOf(named()) != first


def test_hydrogen_definitions_are_loaded_from_copies(tmp_path, monkeypatch):
    (tmp_path / "xyz_hydrogens.xml").write_text("<Residues/>")
    loaded = []
    monkeypatch.setattr(app.Modeller, "loadHydrogenDefinitions", staticmethod(lambda file: loaded.append(str(file))))
    campaign = _campaign(tmp_path / "c", hydrogenDefinitions=[str(tmp_path / "xyz_hydrogens.xml")])
    copy = campaign._path(campaign._record["files"], "xyz_hydrogens.xml")
    assert loaded and set(loaded) == {copy} and os.path.exists(copy)
    del loaded[:]
    CalibrationCampaign(tmp_path / "c")._simulation("CYS", start=False)
    assert loaded == [copy]


def test_fingerprint_ignores_rounding_and_seeds():
    from protonica.calibration._windows import fingerprintOf
    simulation = _toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0]
    first, force = fingerprintOf(simulation), simulation.system.getForce(0)
    simulation.system.addForce(mm.MonteCarloBarostat(1.0, 300.0))
    seeded = fingerprintOf(simulation)
    simulation.system.getForce(simulation.system.getNumForces() - 1).setRandomNumberSeed(5)
    assert fingerprintOf(simulation) == seeded != first
    charge, sigma, epsilon = force.getParticleParameters(0)
    for change, same in ((1e-14, True), (1e-7, False)):
        force.setParticleParameters(0, charge, sigma * (1.0 + change), epsilon)
        assert (fingerprintOf(simulation) == seeded) == same


def test_a_directory_without_a_campaign_is_not_opened(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"There is no campaign in.*nowhere\. To create one, give the structures"):
        CalibrationCampaign(tmp_path / "nowhere")
    assert not (tmp_path / "nowhere").exists()


def test_chain_termini_can_be_compounds(tmp_path):
    # The neutral amine of proline has two states, so its channel has two tasks on the side without
    # the proton. The campaign is opened again with the same settings, as every job does, and the
    # OpenMM files must still be found.
    for _ in range(2):
        campaign = CalibrationCampaign(tmp_path / "c", ["NTERM_PRO", "TYR"], ["ff19SB-constph.xml", "amber19/opc.xml"], protocol=_TINY,
                                       solvation={"waterModel": "tip4pew", "padding": 0.8, "nonbondedCutoff": 0.7})
    assert [(task.residue, task.protonatedState, task.deprotonatedState, task.side) for task in campaign.tasks] == [
        ("NTERM_PRO", 0, 1, "deprotonated"), ("NTERM_PRO", 0, 2, "deprotonated"), ("TYR", 0, 1, "protonated")]
    assert campaign._record["labels"] == {"forcefield": "ff19sb", "waterModel": "opc", "model": "charge_accumulation"}


@pytest.mark.parametrize("pressure", [1.0, None])
def test_deprotonated_microstates_are_combined_correctly(tmp_path, monkeypatch, pressure):
    # At 310 K, the two states of the neutral amine are combined through the mean of exp(-G/RT). The
    # four states of an acid are combined through exp(+G/RT).
    campaign = CalibrationCampaign(tmp_path / "c", ["NTERM_PRO"], ["ff19SB-constph.xml", "amber19/opc.xml"], protocol=_TINY, temperature=310.0,
                                   pressure=pressure, solvation={**_BOX, "waterModel": "tip4pew", "padding": 0.8})
    monkeypatch.setattr(campaigns, "chargingFreeEnergyMBAR", lambda simulation, protonated, deprotonated, *_arguments, **_settings: MbarChargingResult(
        -300.0 - 3.0 * deprotonated, 0.1, 0.5, 100.0, 10, 2, -300.0, volumeMean=20.0, volumeSD=0.1))
    table = campaign.run(verbose=False, **_CPU)
    RT = 8.31446261815324e-3 * 310.0
    combined = -RT * math.log(0.5 * (math.exp(303.0 / RT) + math.exp(306.0 / RT)))
    assert table.getReferenceEnergy("NTERM_PRO") == pytest.approx(combined) and table.temperature == 310.0
    assert table.waterDensity == (None if pressure is None else pytest.approx(campaign._record["compounds"]["NTERM_PRO"]["waters"] / 20.0))
    record = table.asDict()["metadata"]["calibration"]
    assert len({task["proton"] for task in record["tasks"]}) == 2    # which of the two hydrogens is left in each state


def test_one_pka_for_several_protons_is_refused(tmp_path, monkeypatch):
    # A single value for all of them would be the free energy of losing both protons.
    monkeypatch.setattr(campaigns, "_channelKeys", lambda simulation, site: ["default", "HD1"])
    with pytest.raises(ValueError, match="Give each of its protons its own"):
        _campaign(tmp_path / "c", ("HIS",))


def test_pka_can_be_given_per_proton(tmp_path):
    campaign = _campaign(tmp_path / "c", ("HIS", "ASP"), pKas={"HIP": {"HD1": 6.0, "HE2": 6.9}, "AS4": 3.9})
    simulation = campaign._simulation("HIS", start=False)
    assert [simulation.getReferencePKa("HIP", proton=proton) for proton in ("HD1", "HE2")] == [6.0, 6.9]
    assert campaign._simulation("ASP", start=False).getReferencePKa("AS4") == 3.9
    with pytest.raises(ValueError, match="pKas= contains CYS, but the sites of the structures have the keys HIP, AS4"):
        _campaign(tmp_path / "d", ("HIS", "ASP"), pKas={"CYS": 3.9})
    with pytest.raises(ValueError, match=r"pKas= must be the keys of the titration sites\. The key of ASP is AS4"):
        _campaign(tmp_path / "d", ("HIS", "ASP"), pKas={"ASP": 3.9})


def test_one_site_of_structure_can_be_selected(tmp_path):
    peptide = tmp_path / "two.pdb"
    source = app.PDBFile(discoverModelCompounds()["CYS"])
    modeller = app.Modeller(source.topology, source.positions)
    modeller.add(source.topology, source.positions + [2.0, 0.0, 0.0] * u.nanometer)
    for residue in list(modeller.topology.residues())[3:]:
        residue.id = str(int(residue.id) + 10)
    with open(peptide, "w") as file:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, file, keepIds=True)
    campaign = _campaign(tmp_path / "c", {"second": {"file": str(peptide), "residues": ["12"]}})
    simulation = campaign._simulation("second", start=False)
    assert len(campaign.tasks) == 1 and [list(simulation.topology.residues())[site.residueIndex].id for site in simulation.titrationSites] == ["12"]
    with pytest.raises(ValueError, match=r"residues=\['7'\] must contain the ids of residues of the structure"):
        _campaign(tmp_path / "d", {"second": {"file": str(peptide), "residues": ["7"]}})


def test_residue_selection_does_not_match_ions(tmp_path):
    # The residues are numbered on from the preceding residues, whatever the residue ids of the
    # compound are.
    lines = [line for line in open(discoverModelCompounds()["CYS"]) if line.startswith(("ATOM", "HETATM"))]
    (tmp_path / "cys.pdb").write_text("".join(f"{line[:22]}{int(line[22:26]) + 183:4d}{line[26:]}" for line in lines))
    peptide = {"file": str(tmp_path / "cys.pdb"), "residues": ["185"]}
    campaign = CalibrationCampaign(tmp_path / "c", {"CYS": peptide}, [*_FILES, "ions_jc_tip3p.xml"], protocol=_TINY, solvation=_BOX, ionicStrength=0.6)
    simulation = campaign._simulation("CYS", start=False)
    assert "185" in [residue.id for residue in simulation.topology.residues() if residue.name in ("NA", "CL")]
    assert [site.residueIndex for site in simulation.titrationSites] == [1]


@pytest.mark.parametrize("settings, error, said", [
    ({"numWindows": 1}, ValueError, "numWindows must be at least 2, not 1"), ({"sampleInterval": -5}, ValueError, "sampleInterval must be at least 0"),
    ({"productionSteps": 2.5}, TypeError, r"productionSteps must be a whole number, not 2\.5"), ({"numWindows": True}, TypeError, "numWindows must be a whole number"),
    ({"equilibrationSteps": "3"}, TypeError, "equilibrationSteps must be a whole number, not '3'"), ({"numBootstrap": None}, TypeError, "numBootstrap")])
def test_protocol_refuses_non_integer_counts(settings, error, said):
    with pytest.raises(error, match=said):
        CalibrationProtocol(**settings)


def test_step_counts_accept_scientific_notation():
    own = CalibrationProtocol.preset("production", productionSteps=2e7, numWindows=np.int64(16))
    assert (own.productionSteps, own.numWindows, own.seed) == (20_000_000, 16, None) and type(own.productionSteps) is type(own.numWindows) is int


def test_presets_give_named_protocols():
    assert CalibrationProtocol.preset("production").productionSteps == 50_000_000
    own = CalibrationProtocol.preset("quick", numWindows=12, seed=4)
    assert (own.numWindows, own.productionSteps, own.numSamples, own.seed) == (12, 50_000, 100, 4)
    # A protocol built without a preset differs from the default protocol of a calibration only in
    # the arguments given to it.
    assert CalibrationProtocol() == CalibrationProtocol.preset("standard") == _protocolOf(None)
    standard = CalibrationProtocol(numWindows=32)
    assert (standard.productionSteps, standard.equilibrationSteps, standard.numSamples, standard.validationIterations, standard.validationMDSteps) == (
        500_000, 10_000, 1000, 500, 5_000)
    assert CalibrationProtocol(productionSteps=0).numSamples == CalibrationProtocol(productionSteps=3, sampleInterval=0).numSamples - 2 == 1


# ---------------------------------------------------------------------------
# Many processes
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def seven(tmp_path_factory):
    """Return a campaign of seven tasks with nothing done, and the simulations of its compounds."""
    campaign = _campaign(tmp_path_factory.mktemp("campaign") / "seven", ("CYS", "ASP", "HIS"))
    return campaign, {name: campaign._simulation(name, start=False) for name in ("CYS", "ASP", "HIS")}


@pytest.fixture
def quick(monkeypatch, tmp_path, seven):
    """Return a campaign of seven tasks whose free energies are random numbers that take a moment to
    compute. A claim becomes silent after a minute, so this only happens if a test wants it."""
    shutil.copytree(seven[0].directory, tmp_path / "c")
    campaign, calls, lock = CalibrationCampaign(tmp_path / "c"), [], threading.Lock()

    class Simulation:
        """A stand-in for a simulation of a campaign that is not sampled."""
        def __init__(self, compound, seed):
            self.compound, self.seed, real = compound, seed, seven[1][compound]
            self.titrationSites, self.topology, self.context, self.integrator = real.titrationSites, real.topology, real.context, real.integrator

    def estimate(simulation, protonated, deprotonated, protocol, *, siteIndex, directory, progress):
        task = next(one for one in campaign.tasks if (one.compound, one.protonatedState, one.deprotonatedState) == (simulation.compound, protonated, deprotonated))
        with lock:
            calls.append(task.index)
        estimate.what(task)
        progress(132, 132)
        return MbarChargingResult(-100.0 - task.index, 0.1, 0.5, 100.0, 10, 2, -100.0, volumeMean=20.0, volumeSD=0.1)

    estimate.what = lambda task: time.sleep(0.02)
    monkeypatch.setattr(CalibrationCampaign, "_simulation", lambda self, compound, *, seed=None, **_settings: Simulation(compound, seed))
    monkeypatch.setattr(campaigns, "fingerprintOf", lambda simulation: campaign._record["compounds"][simulation.compound]["fingerprint"])
    monkeypatch.setattr(campaigns, "chargingFreeEnergyMBAR", estimate)
    monkeypatch.setattr(claims, "BEAT", 0.05)
    monkeypatch.setattr(claims, "SILENT", 60.0)
    campaign.calls, campaign.estimate = calls, estimate
    return campaign


def _silence(claim):
    """Date the last sign of life of a claim one hour back."""
    os.utime(os.path.join(claim.folder, "alive"), (time.time() - 3600.0,) * 2)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_processes_share_the_tasks_and_no_task_is_done_twice(quick):
    crowd = [threading.Thread(target=CalibrationCampaign(quick.directory).run, kwargs={"verbose": False}) for _ in range(6)]
    for one in crowd:
        one.start()
    for one in crowd:
        one.join()
    assert sorted(quick.calls) == list(range(7))
    assert all(one.state == "done" for one in quick.getStatus())
    assert ReferenceEnergies.load(os.path.join(quick.directory, "reference_energies.json")).getResidues() == ["CYS", "AS4", "HIP"]


def test_only_one_concurrent_claim_succeeds(tmp_path):
    for round_ in range(30):
        before = claims.claimsOf(str(tmp_path / "task"))
        got, barrier = [], threading.Barrier(8)

        def reach():
            barrier.wait()
            try:
                got.append(claims.Claim(str(tmp_path / "task"), before[-1] if before else None))
            except FileExistsError:
                pass

        crowd = [threading.Thread(target=reach) for _ in range(8)]
        [one.start() for one in crowd]
        [one.join() for one in crowd]
        assert len(got) == 1 and os.path.basename(got[0].folder) == f"{round_ + 1:04d}"


@pytest.fixture
def fineTimes(tmp_path):
    """Shorten the heartbeat intervals of the claims to fractions of a second.

    Lustre records file times only to the second. That does not matter for the ten minutes of a real
    campaign."""
    for k in range(3):
        (tmp_path / f"dated_{k}").write_text("")
        time.sleep(0.01)
    if all(os.stat(tmp_path / f"dated_{k}").st_mtime % 1.0 == 0.0 for k in range(3)):
        pytest.skip("this file system dates files by the second")


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_dead_claim_is_taken_over_and_old_owner_stops(quick, fineTimes, monkeypatch):
    # The owner of the task never gives a sign of life, because its thread is not started.
    begin = time.monotonic()
    dead = claims.Claim(quick._folder(quick.tasks[0]))
    assert quick.getStatus()[0].state == "running"
    monkeypatch.setattr(claims, "SILENT", 0.6)
    quick.run(verbose=False)
    assert time.monotonic() - begin > claims.SILENT * 0.9 and sorted(quick.calls) == list(range(7))      # the task was waited for
    assert [os.path.basename(one) for one in claims.claimsOf(dead.task)] == ["0001", "0002"]
    with pytest.raises(claims.TakenOver):
        dead.progressed()


def test_stale_claim_is_taken_over_at_once(quick, monkeypatch):
    # No job should wait ten minutes for a job that was killed yesterday.
    _silence(claims.Claim(quick._folder(quick.tasks[0])))
    monkeypatch.setattr(campaigns.time, "sleep", lambda seconds: pytest.fail("waited"))
    quick.estimate.what = lambda task: None
    assert quick.getStatus()[0].state == "waiting"
    quick.run(0, verbose=False)
    assert quick.calls == [0]


def test_task_finished_before_claim_is_not_rerun(quick, monkeypatch):
    real, path = claims.Claim, os.path.join(quick._folder(quick.tasks[0]), "result.json")

    def claimed(folder, after=None):
        if folder == quick._folder(quick.tasks[0]):
            os.makedirs(folder)
            writeWhole(path, lambda file: json.dump({"nsPerDay": 1.0, "deltaG": -1.0, "std": 0.1, "overlapMin": 0.5}, file))
        return real(folder, after)
    monkeypatch.setattr(claims, "Claim", claimed)
    quick.run(0, verbose=False)
    assert quick.calls == [] and os.path.exists(os.path.join(quick._folder(quick.tasks[0]), "0001", "left.json"))


def test_task_resumed_after_all_windows_reports_no_speed(quick, monkeypatch, capsys):
    monkeypatch.setattr(KeptPieces, "count", lambda self: _TINY.numWindows)
    quick.run(0)
    assert "ns/day" not in capsys.readouterr().out and math.isnan(quick.getStatus()[0].nsPerDay)
    campaigns._printPlan(quick)
    assert "ns/day" not in capsys.readouterr().out


def test_single_task_run_reports_overall_progress(quick, capsys):
    assert quick.run(2) is None
    assert "\n1 of 7 tasks are done.\n" in capsys.readouterr().out


def test_process_retries_after_losing_a_claim(quick, monkeypatch):
    real, late = claims.Claim, [True]

    def claimed(folder, after=None):
        if late and late.pop():
            raise FileExistsError(folder)
        return real(folder, after)
    monkeypatch.setattr(claims, "Claim", claimed)
    monkeypatch.setattr(claims, "BEAT", 0.01)
    quick.run(0, verbose=False)
    assert quick.calls == [0]


def test_failed_progress_write_does_not_stop_task(quick, monkeypatch):
    real, asked = campaigns.writeWhole, []

    def full(path, *arguments, **settings):
        if path.endswith("progress.json"):
            asked.append(path)
            raise OSError(28, "No space left on device")
        return real(path, *arguments, **settings)
    monkeypatch.setattr(campaigns, "writeWhole", full)
    monkeypatch.setattr(claims.Claim, "progressed", lambda self, real=claims.Claim.progressed: real(self) if len(asked) else asked.append("") or (_ for _ in ()).throw(OSError(5, "away")))
    quick.run(0, verbose=False)
    quick.run(1, verbose=False)
    assert [one.state for one in quick.getStatus()[:2]] == ["done", "done"] and len(asked) > 1


def test_process_rechecks_other_claims_after_each_task(quick, monkeypatch):
    # The owner of task 0 is alive when this process starts with task 1. It gives a sign of life and
    # then dies while this process works on task 1. This process does the other tasks and then waits,
    # until the owner has been silent for long enough.
    owner, pause = claims.Claim(quick._folder(quick.tasks[0])), time.sleep
    owner.__enter__()

    def outlives(task):
        if quick.calls == [1]:
            first, limit = claims.lastSignOf(owner.folder), time.monotonic() + 30.0
            while claims.lastSignOf(owner.folder) == first and time.monotonic() < limit:
                pause(0.01)
            owner._over.set()                                        # its thread ends without writing anything, as if it were killed
            owner._thread.join()
    quick.estimate.what = outlives
    monkeypatch.setattr(campaigns.time, "sleep", lambda seconds: _silence(owner))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert quick.run(verbose=False) is not None and quick.calls == [*range(1, 7), 0]


def test_claim_with_wrong_date_is_taken_over(quick, monkeypatch, capsys):
    # The last sign of life of a dead claim is dated one hour ahead, because the clock was wrong. This
    # process then measures the silence with its own clock.
    dead, now = claims.Claim(quick._folder(quick.tasks[0])), [0.0]
    os.utime(os.path.join(dead.folder, "alive"), (time.time() + 3600.0,) * 2)

    def passes(seconds):
        now[0] += seconds
        assert now[0] < 10.0 * claims.SILENT, "the claim is never given up"
    monkeypatch.setattr(claims, "BEAT", 10.0)
    monkeypatch.setattr(campaigns.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(campaigns.time, "sleep", passes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert quick.run() is not None and quick.calls == [*range(1, 7), 0] and now[0] > claims.SILENT
    assert capsys.readouterr().out.count("all remaining tasks belong to other processes") == 1


def test_failures_can_be_cleared_concurrently(tmp_path):
    for round_ in range(20):
        folder, errors, barrier = str(tmp_path / str(round_)), [], threading.Barrier(6)
        claim = claims.Claim(folder)
        writeWhole(os.path.join(claim.folder, "failed.json"), lambda file: file.write("{}"))

        def aside():
            try:
                barrier.wait()
                claims.putAsideFailuresOf(folder)
                assert claims.failuresOf(folder) == []
            except Exception as error:
                errors.append(error)
        crowd = [threading.Thread(target=aside) for _ in range(6)]
        [one.start() for one in crowd]
        [one.join() for one in crowd]
        assert errors == [] and sorted(os.listdir(claim.folder)) == ["alive", "left.json", "owner.json"]


@pytest.mark.parametrize("settings, error, said", [
    ({"platformProperties": {"DeviceIndex": "0"}}, ValueError, "Select this platform with platform="),
    ({"platform": Platform.getPlatformByName("Reference"), "platformProperties": {"DeviceIndex": "0"}}, mm.OpenMMException, "DeviceIndex")])
def test_platform_error_is_not_recorded_as_task_failure(quick, settings, error, said):
    with pytest.raises(error, match=said):
        quick.run(verbose=False, **settings)
    assert quick.calls == [] and not os.path.exists(quick._folder(quick.tasks[0]))


def test_process_that_loses_its_task_continues_with_next(quick, monkeypatch, capsys):
    others = []

    def overtaken(task):
        if quick.calls == [0]:
            others.append(claims.Claim(quick._folder(task), claims.claimsOf(quick._folder(task))[-1]))
    quick.estimate.what = overtaken
    # When only this task is left, this process waits, until the other one has been silent in turn.
    monkeypatch.setattr(campaigns.time, "sleep", lambda seconds: _silence(others[0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        thread = threading.Thread(target=quick.run)
        thread.start()
        thread.join()
    said = capsys.readouterr().out
    assert "another process has taken over this task" in said and quick.calls == [*range(7), 0]
    assert not os.path.exists(os.path.join(quick._folder(quick.tasks[0]), "0001", "failed.json"))


def test_process_exits_when_all_tasks_have_live_owners(quick, capsys):
    # The seven owners work until this process has returned. If it waited for them, it would find all
    # tasks done after 20 seconds and return a table.
    over = threading.Event()
    quick.estimate.what = lambda task: over.wait(20.0)
    crowd = [threading.Thread(target=quick.run, args=(task,), kwargs={"verbose": False}) for task in quick.tasks]
    [one.start() for one in crowd]
    while len(quick.calls) < 7:
        time.sleep(0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            assert CalibrationCampaign(quick.directory).run() is None
        finally:
            over.set()
            [one.join() for one in crowd]
    assert sorted(quick.calls) == list(range(7))
    said = capsys.readouterr().out
    assert said.count("all remaining tasks belong to other processes") == 1 and "0 of 7 tasks are done, and none is left for this process.\n" in said


def test_hung_calculation_stops_heartbeat(tmp_path, monkeypatch, fineTimes):
    monkeypatch.setattr(claims, "BEAT", 0.02)

    def beats(within):
        """Return whether the claim gives a new sign of life within some seconds."""
        first, limit = claims.lastSignOf(claim.folder), time.monotonic() + within
        while time.monotonic() < limit:
            if claims.lastSignOf(claim.folder) > first:
                return True
            time.sleep(0.005)
        return False
    with claims.Claim(str(tmp_path / "task")) as claim:
        for _ in range(2):
            assert beats(10.0)
            claim._progressed -= 2.0 * claims.STUCK                  # there was no progress for so long
            assert any(not beats(0.2) for _ in range(50))            # the last sign may still be on its way
            claim.progressed()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_failed_task_is_recorded_and_retried_on_another_node(quick, monkeypatch, capsys):
    host = ["node1"]
    monkeypatch.setattr(claims, "whoAmI", lambda: {"host": host[0], "process": 1, "job": None, "time": "now"})

    def fails(task):
        if task.index == 3:
            raise ArithmeticError("the energy is no number")
    quick.estimate.what = fails
    quick.run()
    said = capsys.readouterr().out
    assert quick.calls == list(range(7)) and "Failed: 3 (the tracebacks are in their folders). Another node tries them once more" in said
    assert [one.state for one in quick.getStatus()] == ["done"] * 3 + ["waiting"] + ["done"] * 3
    quick.printStatus()
    assert "use run(retry=True) or --retry" in capsys.readouterr().out                       # there may be no other node
    quick.run(verbose=False)                                         # this node already had its attempt
    host[0] = "node2"
    with pytest.raises(ValueError, match="1 of 7 tasks are not finished"):
        quick.getReferenceEnergies()
    quick.run(verbose=False)
    host[0] = "node3"                                                # two failed nodes are enough to blame the task
    quick.run(verbose=False)
    assert quick.calls == [*range(7), 3] and quick.getStatus()[3].state == "failed"
    capsys.readouterr()
    quick.printStatus()
    printed = capsys.readouterr().out
    assert "6 done, 1 failed" in printed and "ArithmeticError: the energy is no number" in printed and "--retry" in printed
    assert "in fails" in json.load(open(os.path.join(quick._folder(quick.tasks[3]), "0001", "failed.json")))["traceback"]
    quick.estimate.what = lambda task: None
    quick.run(retry=True, verbose=False)
    assert quick.getStatus()[3].state == "done"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_alternating_failures_do_not_stop_process(quick):
    def fails(task):
        if task.index % 2:
            raise ArithmeticError("the energy is no number")
    quick.estimate.what = fails
    assert quick.run(verbose=False) is None and quick.calls == list(range(7))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_first_result_of_task_is_kept(quick):
    # The process that was taken to be dead had only the final steps left to do.
    path = os.path.join(quick._folder(quick.tasks[0]), "result.json")
    quick.estimate.what = lambda task: writeWhole(path, lambda file: file.write("{}")) if task.index == 0 else None
    quick.run(0, verbose=False)
    assert open(path).read() == "{}"


@pytest.mark.parametrize("keep", [True, False])
def test_samples_of_done_task_are_kept_only_on_request(quick, keep):
    folder = quick._folder(quick.tasks[0])
    for number in ("0001", "0002"):
        claim = claims.Claim(folder, (claims.claimsOf(folder) or [None])[-1])
        open(os.path.join(claim.folder, f"window_00{int(number)}.npz"), "wb").close()
        writeWhole(os.path.join(claim.folder, "left.json"), lambda file: file.write("{}"))
    quick.run(0, keepSamples=keep, verbose=False)
    left = [(folder, name) for folder in os.listdir(folder) if folder.isdigit() for name in os.listdir(os.path.join(quick._folder(quick.tasks[0]), folder))
            if name.startswith("window")]
    assert sorted(left) == ([("0001", "window_001.npz"), ("0002", "window_002.npz")] if keep else [])


def test_process_stops_after_two_failures_in_a_row(quick):
    def broken(task):
        raise OSError("no such device")
    quick.estimate.what = broken
    with pytest.raises(RuntimeError, match=r"Task 1 failed, like the task before it\. The traceback is in.*task_001/0001"):
        quick.run(verbose=False)
    assert quick.calls == [0, 1]
    with pytest.raises(RuntimeError, match="Task 5 failed. The traceback"):
        quick.run(5, verbose=False)


def test_changed_system_stops_campaign_without_failing_task(quick, monkeypatch):
    monkeypatch.setattr(campaigns, "fingerprintOf", lambda simulation: "another")
    quick._record["versions"]["openmm"] = "8.4"
    with pytest.raises(ValueError, match=r"The System of CYS differs from the one that this campaign was created with\. The campaign was created "
                                         r"with.*OpenMM 8\.4, and this is"):
        quick.run(verbose=False)
    assert quick.calls == [] and all(one.state == "waiting" and one.note == "" for one in quick.getStatus())


@pytest.fixture
def asked(quick, monkeypatch):
    """Record the arguments of each simulation of a quick campaign as (seed, whether to relax the
    box)."""
    calls, real = [], CalibrationCampaign._simulation

    def simulation(self, compound, *, seed=None, start=True, **settings):
        calls.append((seed, start))
        return real(self, compound, seed=seed)
    monkeypatch.setattr(CalibrationCampaign, "_simulation", simulation)
    return calls


def test_each_task_and_claim_gets_its_own_seed(quick, asked):
    def fails(task):
        raise ArithmeticError("a coordinate is no number")
    quick.estimate.what = fails
    for task in (0, 1):
        with pytest.raises(RuntimeError):
            quick.run(task, verbose=False)
    quick.run(0, verbose=False)                                      # nothing, because this host already had its attempt
    with pytest.raises(RuntimeError):
        quick.run(0, retry=True, verbose=False)
    seeds = [seed for seed, _ in asked]
    assert len(seeds) == len(set(seeds)) == 3 and all(0 < seed < 2**31 for seed in seeds)
    assert seeds == [random.Random(f"7 task_{task:03d} {claim}").randrange(1, 2**31) for task, claim in ((0, "0001"), (1, "0001"), (0, "0002"))]


def test_box_is_relaxed_unless_a_window_can_be_resumed(quick, asked, monkeypatch):
    # A window file that cannot be read does not count as a window. Otherwise the calculation would
    # start from the box as it was packed.
    for content in (b"", None):
        claim = claims.Claim(quick._folder(quick.tasks[0]), (claims.claimsOf(quick._folder(quick.tasks[0])) or [None])[-1])
        if content is None:
            np.savez(os.path.join(claim.folder, "window_000.npz"), settings="{}", energies=[], volumes=[], box=[], positions=[], velocities=[])
        else:
            open(os.path.join(claim.folder, "window_000.npz"), "wb").close()
        writeWhole(os.path.join(claim.folder, "left.json"), lambda file: file.write("{}"))
        quick.run(0, verbose=False)
        result = quick._folder(quick.tasks[0]) + "/result.json"
        assert json.load(open(result))["windowsFromBefore"] == (content is None)
        os.remove(result)
    assert [start for _, start in asked] == [True, False]


def test_claim_time_is_taken_from_file_system(tmp_path, monkeypatch):
    # The clock of a node can be wrong, so the signs of life in the folder are not dated with it.
    now = time.time()
    monkeypatch.setattr(claims.time, "time", lambda: 0.0)
    assert claims.clockOf(str(tmp_path)) == pytest.approx(now, abs=60.0)


def test_task_progress_reports_speed_and_time_left(quick, monkeypatch):
    for name in ("PBS_JOBID", "SLURM_JOB_ID", "LSB_JOBID", "JOB_ID"):
        monkeypatch.delenv(name, raising=False)                      # the tests may run in a job themselves
    clock = [1000.0]
    monkeypatch.setattr(campaigns.time, "monotonic", lambda: clock[0])
    claim = claims.Claim(quick._folder(quick.tasks[0]))
    progress = quick._telling(claim, 0.5, lambda done: (done - 10) * 0.5, "CUDA")
    read = lambda: json.load(open(os.path.join(claim.folder, "progress.json")))
    clock[0] += 3600.0
    progress(30, 110)                                                # 20 ns of its own in one hour is 240 ns/day, with 40 ns left to do
    assert (read()["done"], read()["total"], read()["nsPerDay"], read()["hoursLeft"]) == (30, 110, pytest.approx(240.0), pytest.approx(4.0))
    clock[0] += 5.0
    progress(31, 110)
    assert read()["done"] == 30                                      # not updated at every step
    progress(110, 110)
    assert read()["done"] == 110 and read()["hoursLeft"] == 0.0
    status = quick.getStatus()[0]
    assert (status.state, status.progress, status.note) == ("running", 1.0, f"on {claims.whoAmI()['host']} with CUDA")


def test_task_speed_counts_only_windows_of_this_process(quick, monkeypatch):
    # Two of the windows come from the previous process.
    clock, asked = [0.0], []
    monkeypatch.setattr(campaigns.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(campaigns, "_TELLING", 0.0)
    monkeypatch.setattr(KeptPieces, "count", lambda self: 2)
    protocol, claim = quick.protocol, claims.Claim(quick._folder(quick.tasks[0]))
    perWindow = protocol.equilibrationSteps + protocol.productionSteps

    def estimate(simulation, protonated, deprotonated, protocol, *, siteIndex, directory, progress):
        clock[0] += 86400.0
        progress(3 * perWindow, protocol.numWindows * perWindow)
        asked.append(json.load(open(os.path.join(claim.folder, "progress.json"))))
        raise ZeroDivisionError
    monkeypatch.setattr(campaigns, "chargingFreeEnergyMBAR", estimate)
    with pytest.raises(ZeroDivisionError):
        quick._work(quick.tasks[0], _CPU["platform"], _CPU["platformProperties"], claim)
    ns = perWindow * 2e-6                                            # one window in a day
    assert asked[0]["nsPerDay"] == pytest.approx(ns) and asked[0]["hoursLeft"] == pytest.approx(24.0 * (protocol.numWindows - 3)) and asked[0]["platform"] == "CPU"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_titration_speed_uses_computed_steps(titrating, monkeypatch):
    # Half of the sweeps run a switch, which takes eight times as long as the dynamics between
    # sweeps. Here the first sweeps run none. The reported speed must not assume that they ran their
    # share.
    clock, told = [0.0], []
    monkeypatch.setattr(campaigns.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(campaigns, "_TELLING", 0.0)
    counts = types.SimpleNamespace(numSwitches=0)
    monkeypatch.setattr(CpHSimulation, "getTitrationStatistics", lambda self: counts)

    def titrate(self):
        switched = clock[0] >= 100.0
        counts.numSwitches += switched
        clock[0] += 10.0 + 40000.0 * switched                        # 5 steps and 20,000 steps, at 2 steps per second
        titrated(self)
    titrated = CpHSimulation.titrate
    monkeypatch.setattr(CpHSimulation, "titrate", titrate)
    monkeypatch.setattr(campaigns, "writeWhole", lambda path, write, **_: told.append(json.loads(_written(write))) if path.endswith("progress.json") else
                        writeWhole(path, write, **_))
    titrating.validate("CYS", verbose=False, **_CPU)
    speed = 86400.0 * 0.5 * 2e-6                                      # (ns/day)
    assert len(told) == 1000 and told[4]["nsPerDay"] == pytest.approx(speed) and told[-1]["nsPerDay"] == pytest.approx(speed)
    assert counts.numSwitches > 900 and told[500]["nsPerDay"] == pytest.approx(speed)
    assert told[4]["hoursLeft"] == pytest.approx(995 * 10005 * 2e-6 / speed * 24.0) and told[4]["platform"] == "CPU"


def _written(write):
    file = io.StringIO()
    write(file)
    return file.getvalue()


def test_status_can_be_read_without_write_access(quick, monkeypatch):
    assert claims.clockOf(quick.directory) == pytest.approx(time.time(), abs=60.0) and not [one for one in os.listdir(quick.directory) if "clock" in one]
    writable = open

    def readOnly(path, mode="r", *arguments, **settings):
        if "r" not in mode:
            raise PermissionError(path)
        return writable(path, mode, *arguments, **settings)
    monkeypatch.setattr("builtins.open", readOnly)
    assert {one.state for one in quick.getStatus()} == {"waiting"}


# ---------------------------------------------------------------------------
# The compounds titrated with the table
# ---------------------------------------------------------------------------

@pytest.fixture
def titrating(done, tmp_path, monkeypatch):
    """Return a campaign with a finished table, whose sweeps draw states at random.

    The states of cysteine correspond to a pKa of 8.4 and those of the acid to a pKa of 4.1."""
    shutil.copytree(done.path, tmp_path / "c")
    drawn, lock = random.Random(3), threading.Lock()

    def titrate(self):
        site, = self.titrationSites
        weights = [1.0, 10.0 ** (self.pH - 8.4)] if site.referenceKey == "CYS" else [10.0 ** (self.pH - 4.1), 0.25, 0.25, 0.25, 0.25]
        with lock:
            site.currentState = drawn.choices(range(len(weights)), weights)[0]
        campaign.what(site.referenceKey)
    monkeypatch.setattr(CpHSimulation, "titrate", titrate)
    monkeypatch.setattr(CpHSimulation, "step", lambda self, steps: None)
    with open(tmp_path / "c" / "campaign.json") as file:
        record = json.load(file)
    record["settings"]["protocol"].update(validationIterations=1000, validationMDSteps=5)
    (tmp_path / "c" / "campaign.json").write_text(json.dumps(record))
    campaign = CalibrationCampaign(tmp_path / "c")
    campaign.what = lambda residue: None
    return campaign


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_campaign_compounds_are_titrated_with_its_table(titrating, capsys):
    assert titrating.getValidation() == []
    titrating.printStatus()
    assert "titrated with the table" not in capsys.readouterr().out
    found = titrating.validate(**_CPU)
    table = titrating.getReferenceEnergies()
    assert [(one.compound, one.residue, one.referencePKa, one.pH) for one in found] == [("CYS", "CYS", 8.5, 8.5), ("ASP", "AS4", 4.0, 4.0)]
    for one, pKa in zip(found, (8.4, 4.1)):
        assert abs(one.pKa - pKa) < 5.0 * one.pKaSD and one.numSamples == 900          # the box did not relax, so nothing is corrected
        assert one.referenceEnergy == pytest.approx(table.getReferenceEnergy(one.residue))
    said = capsys.readouterr().out
    assert "titration 1: ASP (pH 4.00)" in said and re.search(r"^  AS4 +4\.00 ", said, re.M) and "not corrected for the box, because" in said
    assert repr(CalibrationCampaign(titrating.directory).getValidation()) == repr(found)       # an unknown offset is nan
    titrating.printStatus()
    assert "titrated with the table: 2 of 2 compounds" in capsys.readouterr().out
    result = json.load(open(os.path.join(titrating._sites()["ASP", 0], "result.json")))
    assert result["nsPerDay"] == pytest.approx(86400.0 * 1000 * 5 * 2e-6 / result["seconds"])   # the sweeps do nothing here and run no switch
    assert len(result["states"]) == 1000 and set(result["states"]) == {0, 1, 2, 3, 4} and not list((pathlib.Path(titrating.directory)).rglob("stretch_*"))
    before = [os.stat(os.path.join(folder, "result.json")).st_mtime_ns for folder in titrating._sites().values()]
    assert repr(titrating.validate(verbose=False, **_CPU)) == repr(found)                      # nothing is done twice
    assert before == [os.stat(os.path.join(folder, "result.json")).st_mtime_ns for folder in titrating._sites().values()]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_stopped_titration_is_resumed_by_next_process(titrating, monkeypatch, capsys):
    monkeypatch.setattr(campaigns, "_TELLING", 0.0)
    sweeps = []

    def stops(residue):
        sweeps.append(residue)
        if len(sweeps) == 350:
            raise KeyboardInterrupt
    titrating.what = stops
    with pytest.raises(KeyboardInterrupt):
        titrating.validate("ASP", verbose=False, **_CPU)
    capsys.readouterr()
    titrating.printStatus()
    said = capsys.readouterr().out.partition("titrated with the table: 0 of 2 compounds")[2]
    assert "  1  ASP " in said and "waiting   35 %" in said
    assert titrating.validate("ASP", **_CPU) is None                 # cysteine is not titrated yet
    assert "1 of 2 titrations are done." in capsys.readouterr().out
    result = json.load(open(os.path.join(titrating._sites()["ASP", 0], "result.json")))
    assert (result["sweepsFromBefore"], len(result["states"]), len(sweeps)) == (300, 1000, 1050)
    assert [one.compound for one in titrating.getValidation()] == ["ASP"]


def test_impossible_titration_is_refused_before_running(titrating, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="1 of 1 tasks are not finished"):
        _campaign(tmp_path / "d").validate(**_CPU)
    with pytest.raises(ValueError, match=r"The campaign has no compound LYS\. Its compounds are CYS, ASP"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        titrating.validate("LYS", **_CPU)
    record = titrating._read("campaign.json")
    record["compounds"]["ASP"]["pKas"] = [None]
    writeWhole(titrating._path("campaign.json"), lambda file: json.dump(record, file))
    with pytest.raises(ValueError, match=r"ASP has no model pKa.*Add it to the settings of the campaign \(pKas="), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        titrating.validate(**_CPU)
    assert not os.path.exists(titrating._sites()["CYS", 0])


def test_missing_pka_can_be_given_later(tmp_path, monkeypatch):
    # The free energies do not depend on it. A missing value is reported when the campaign is
    # created, and not later, when the free energies are done and the titrations start.
    template = re.search(r'<Residue name="CYS">.*?</Residue>', open(CpHForceField._resolveXmlPath("amber10-constph.xml"), encoding="utf-8").read(), re.S)[0]
    (tmp_path / "xyz.xml").write_text(f"<ForceField><Residues>{template.replace('CYS', 'XYZ')}</Residues></ForceField>")
    (tmp_path / "source.pdb").write_text(open(discoverModelCompounds()["CYS"], encoding="utf-8").read().replace("CYS", "XYZ"))
    files = ["amber10-constph.xml", "tip3p.xml", str(tmp_path / "xyz.xml")]
    peptide = buildPeptide(["ACE", "XYZ", "NME"], residueFiles={"XYZ": str(tmp_path / "source.pdb")}, forcefield=CpHForceField(*files))
    with open(tmp_path / "xyz.pdb", "w") as file:
        app.PDBFile.writeFile(peptide.topology, peptide.positions, file, keepIds=True)

    def opened(**settings):
        return CalibrationCampaign(tmp_path / "c", {"CYS": discoverModelCompounds()["CYS"], "XYZ": str(tmp_path / "xyz.pdb")}, files,
                                   **{"protocol": _TINY, "solvation": _BOX, "seed": 7, **settings})
    with pytest.warns(UserWarning, match=r'Protonica has no model pKa for XYZ, and none was given.*pKas=\{"XYZ": 4\.5\}.*it later') as caught:
        campaign = opened()
    assert [one.filename for one in caught if "model pKa" in str(one.message)] == [__file__] and campaign._record["compounds"]["XYZ"]["pKas"] == [None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                               # the warning comes at creation and not again
        opened()
        # Changing this pKa would need other tasks for the protons of the residue. Nothing else may
        # change with the pKa.
        for settings, said in (({"pKas": {"XYZ": {"HG": 4.5}}}, "XYZ is not set there"), ({"pKas": {"XYZ": 4.5}, "seed": 8}, "seed is 7 there"),
                               ({"pKas": {"XYZ": 4.5, "CYS": 8.0}}, "CYS is not set there")):
            with pytest.raises(ValueError, match=said):
                opened(**settings)
        assert CalibrationCampaign(tmp_path / "c")._record["settings"]["pKas"] == {}
        opened(pKas={"XYZ": 4.5})
        # A process that opened the campaign earlier reads the pKa again when its titrations start.
        assert campaign._record["compounds"]["XYZ"]["pKas"] == [None]
        monkeypatch.setattr(CalibrationCampaign, "getReferenceEnergies", lambda self: None)
        monkeypatch.setattr(CalibrationCampaign, "_share", lambda self, jobs, *_: shared.extend(job.what for job in jobs))
        shared = []
        assert campaign.validate(verbose=False, **_CPU) is None and shared == ["CYS (pH 8.50)", "XYZ (pH 4.50)"]
        campaign = CalibrationCampaign(tmp_path / "c")
        assert campaign._record["settings"]["pKas"] == {"XYZ": 4.5} and campaign._halfPoint("XYZ", 0) == 4.5
        assert campaign._simulation("XYZ", start=False).getReferencePKas()["XYZ"] == {"default": 4.5}
        with pytest.raises(ValueError, match=r"XYZ is 4\.5 there and 5\.0 here"):
            opened(pKas={"XYZ": 5.0})
        assert opened()._record["settings"]["pKas"] == {"XYZ": 4.5}  # a job without it in its settings still runs


def test_process_stops_after_repeated_titration_failures(titrating):
    def broken(residue):
        raise OSError("no such device")
    titrating.what = broken
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match=r"Titration 1 failed, like the task before it\. The traceback is in.*titration_01/0001"):
            titrating.validate(verbose=False, **_CPU)


# ---------------------------------------------------------------------------
# Stopped calculations
# ---------------------------------------------------------------------------

class _Stop(Exception):
    pass


def _stopIn(window, protocol):
    perWindow = protocol.equilibrationSteps + protocol.numSamples * protocol.sampleInterval

    def progress(done, total):
        if done > (window + 0.5) * perWindow:
            raise _Stop
    return progress


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_stopped_estimate_resumes_after_last_window(tmp_path):
    protocol = CalibrationProtocol(numWindows=5, equilibrationSteps=10, productionSteps=200, sampleInterval=2, numBootstrap=5, seed=1)
    charges = {"q_prot": (0.3, 0.3), "q_deprot": (0.0, 0.0), "r": 0.4}
    with pytest.raises(_Stop):
        chargingFreeEnergyMBAR(_toy_charge_sim(**charges)[0], 1, 0, protocol, directory=str(tmp_path / "w"), progress=_stopIn(2, protocol))
    assert sorted(os.listdir(tmp_path / "w")) == ["window_000.npz", "window_001.npz"]
    with np.load(tmp_path / "w" / "window_001.npz") as window:
        ended, first = window["positions"].copy(), [np.load(tmp_path / "w" / f"window_00{k}.npz")["energies"].copy() for k in (0, 1)]
    simulation, seen = _toy_charge_sim(**charges)[0], []
    real = simulation.context.setPositions
    simulation.context.setPositions = lambda positions: seen.append(np.array(positions)) or real(positions)
    done = []
    result = chargingFreeEnergyMBAR(simulation, 1, 0, protocol, directory=str(tmp_path / "w"), progress=lambda steps, total: done.append((steps, total)))
    assert np.array_equal(seen[0], ended)                            # starts where the second window ended
    assert done[0][0] == 2 * 210 + 10 and done[-1] == (1050, 1050) and result.framesPerWindow == 100
    for k in (0, 1):
        assert np.array_equal(np.load(tmp_path / "w" / f"window_00{k}.npz")["energies"], first[k])
    # With all windows present, only the estimate remains. One box is made larger here to check that
    # the volumes are taken from all windows.
    with np.load(tmp_path / "w" / "window_000.npz") as window:
        content = {name: window[name] for name in window.files}
    np.savez(tmp_path / "w" / "window_000.npz", **{**content, "volumes": 2.0 * content["volumes"]})
    again = chargingFreeEnergyMBAR(_toy_charge_sim(**charges)[0], 1, 0, protocol, directory=str(tmp_path / "w"),
                                   progress=lambda *_: pytest.fail("sampled"))
    assert (again.deltaG, again.std, again.volumeMean) == (result.deltaG, result.std, pytest.approx(1.2 * result.volumeMean))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_windows_of_another_calculation_are_refused(tmp_path):
    protocol = CalibrationProtocol(numWindows=3, equilibrationSteps=2, productionSteps=8, sampleInterval=2, numBootstrap=0)
    chargingFreeEnergyMBAR(_toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0], 1, 0, protocol, directory=str(tmp_path))
    for make, states, other, said in (
            (dict(q_prot=(0.3, 0.3), q_deprot=(0.1, 0.0)), (1, 0), protocol, "system is"),
            (dict(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0)), (0, 1), protocol, r"states is \[1, 0\] there and \[0, 1\] here"),
            (dict(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0)), (1, 0), CalibrationProtocol(
                numWindows=3, equilibrationSteps=2, productionSteps=16, sampleInterval=2, numBootstrap=0), "samples is 4 there and 8 here")):
        with pytest.raises(ValueError, match=f"contains window files of another calculation .*{said}"):
            chargingFreeEnergyMBAR(_toy_charge_sim(**make, r=0.4)[0], *states, other, directory=str(tmp_path))


def test_window_settings_record_volume_and_other_site_states(monkeypatch):
    # The free energy is for one box volume, and a box of another size has another value. The same
    # holds for a site next to one that has lost its proton.
    class Asked(Exception):
        pass

    def asked(simulation, siteIndex=0):
        def read(self, settings):
            raise Asked(json.dumps(settings))
        monkeypatch.setattr(KeptPieces, "read", read)
        with pytest.raises(Asked) as found:
            chargingFreeEnergyMBAR(simulation, 1, 0, _TINY, siteIndex=siteIndex, directory="x")
        return json.loads(str(found.value))
    assert asked(_toy_charge_sim()[0])["volume"] is None             # this system has no box
    for pressure in (None, 1.0):
        boxed = buildSolvatedModelCompound(app.PDBFile(discoverModelCompounds()["CYS"]), CpHForceField(*_FILES), padding=0.7, nonbondedCutoff=0.6, minimize=False,
                                           pressure=pressure, referenceEnergies=ReferenceEnergies(), platform=Platform.getPlatformByName("Reference"))
        volume = boxed.context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3)
        kept = types.SimpleNamespace(read=lambda settings: (_ for _ in ()).throw(Asked(json.dumps(settings))))
        with pytest.raises(Asked) as titration:                      # the same holds for a titration
            _titrate(boxed, 8.5, _TINY, kept)
        for settings in (asked(boxed), json.loads(str(titration.value))):
            assert settings["volume"] == (None if pressure else pytest.approx(volume)) and volume > 3.0
    from protonica.tests.test_calibration_switching import _CHARGES, _chargeInAWell
    three = _chargeInAWell(charges=(_CHARGES, _CHARGES, _CHARGES))
    three.setProtonationStates([1, 0, 0])
    assert [asked(three, k)["otherSites"] for k in range(3)] == [[0, 0], [1, 0], [1, 0]]
    system = mm.System()
    system.addParticle(1.0)
    system.setDefaultPeriodicBoxVectors(*np.diag([2.0, 3.0, 4.0]))
    force, barostat = mm.NonbondedForce(), mm.MonteCarloBarostat(1.0, 300.0)
    force.addParticle(0.0, 1.0, 0.0)
    force.setNonbondedMethod(force.CutoffPeriodic)
    system.addForce(force)
    simulation = types.SimpleNamespace(system=system, context=mm.Context(system, mm.VerletIntegrator(0.001), Platform.getPlatformByName("Reference")))
    simulation.context.setPeriodicBoxVectors(*np.diag([2.0, 3.0, 5.0]))
    assert windows.fixedVolumeOf(simulation) == pytest.approx(30.0)
    system.addForce(barostat)
    assert windows.fixedVolumeOf(simulation) is None
    barostat.setFrequency(0)                                         # as in a box with a fixed volume
    assert windows.fixedVolumeOf(simulation) == pytest.approx(30.0)


def test_similar_pinned_volumes_count_as_one_box(tmp_path):
    simulation = _toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0]
    KeptPieces(str(tmp_path)).read({"volume": 10.0})
    first = KeptPieces(str(tmp_path))
    first.read({"volume": 10.0, "RT": 2.0})
    first.write(0, simulation.context, energies=np.zeros(3))
    for volume in (10.0, 10.05, 9.95):
        assert len(KeptPieces(str(tmp_path)).read({"volume": volume, "RT": 2.0})) == 1
    for settings, said in (({"volume": 10.2, "RT": 2.0}, r"volume is 10\.0 there and 10\.2 here"), ({"volume": 9.8, "RT": 2.0}, "volume is 10.0"),
                           ({"volume": None, "RT": 2.0}, r"volume is 10\.0 there and None here"), ({"volume": 10.0, "RT": 2.001}, "RT is 2.0 there"),
                           ({"RT": 2.0}, r"volume is 10\.0 there and None here")):
        with pytest.raises(ValueError, match=said):
            KeptPieces(str(tmp_path)).read(settings)
    # A record that was saved before a setting was added to it does not contradict that setting.
    assert len(KeptPieces(str(tmp_path)).read({"volume": 10.0, "RT": 2.0, "otherSites": [1]})) == 1


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_window_that_cannot_be_read_is_sampled_again(tmp_path):
    protocol = CalibrationProtocol(numWindows=4, equilibrationSteps=2, productionSteps=8, sampleInterval=2, numBootstrap=0)
    run = lambda progress=None: chargingFreeEnergyMBAR(_toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0], 1, 0, protocol,
                                                       directory=KeptPieces(str(tmp_path / "own"), [str(tmp_path / "earlier")]), progress=progress)
    run()
    os.rename(tmp_path / "own", tmp_path / "earlier")
    content = (tmp_path / "earlier" / "window_002.npz").read_bytes()
    at = content.index(b"positions.npy") + 200                       # in the array data after the header
    for damaged in (b"", content[:len(content) // 2], content[:at] + bytes([content[at] ^ 1]) + content[at + 1:]):
        # as after a node failure, a full disk or a flipped bit
        (tmp_path / "earlier" / "window_002.npz").write_bytes(damaged)
        done = []
        run(lambda steps, total: done.append(steps))
        assert done[0] == 2 * 10 + 2 and sorted(os.listdir(tmp_path / "own")) == ["window_002.npz", "window_003.npz"]
        assert (tmp_path / "earlier" / "window_002.npz").read_bytes() == damaged       # files of another process are not touched
        for name in os.listdir(tmp_path / "own"):
            os.remove(tmp_path / "own" / name)


def test_window_with_nan_is_not_kept(tmp_path, monkeypatch):
    protocol = CalibrationProtocol(numWindows=4, equilibrationSteps=2, productionSteps=8, sampleInterval=2, numBootstrap=0)
    simulation = _toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0]

    def explodes(done, total):
        if done == 12:                                               # in the second window
            simulation.context.setPositions([[math.nan] * 3] * simulation.system.getNumParticles())
    with pytest.raises(mm.OpenMMException, match="NaN"):
        chargingFreeEnergyMBAR(simulation, 1, 0, protocol, directory=str(tmp_path), progress=explodes)
    assert os.listdir(tmp_path) == ["window_000.npz"]
    # OpenMM itself does not check this energy for NaN.
    simulation = _toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0]
    monkeypatch.setattr(simulation, "_RT", lambda: math.nan * u.kilojoule_per_mole)
    with pytest.raises(mm.OpenMMException, match="Energy is NaN in the window at lambda = 0"):
        chargingFreeEnergyMBAR(simulation, 1, 0, protocol)


def test_saved_piece_restores_final_state(tmp_path):
    simulation = _toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0]
    places, speeds, box = np.array([[0.1, 0.2, 0.3], [0.5, 0.2, 0.1]]), np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]]), np.diag([3.0, 4.0, 5.0])
    simulation.context.setPeriodicBoxVectors(*box)
    simulation.context.setPositions(places)
    simulation.context.setVelocities(speeds)
    pieces = KeptPieces(str(tmp_path))
    assert pieces.read({"what": "this"}) == []
    pieces.write(0, simulation.context, energies=np.arange(3.0))
    other, again = _toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0].context, KeptPieces(str(tmp_path))
    assert again.read({"what": "this"})[0]["energies"].tolist() == [0.0, 1.0, 2.0]
    again.goOn(other)
    state = other.getState(getPositions=True, getVelocities=True)
    assert np.allclose(state.getPositions(asNumpy=True)._value, places) and np.allclose(state.getVelocities(asNumpy=True)._value, speeds)
    assert np.allclose(np.array(state.getPeriodicBoxVectors()._value), box)


def test_window_with_nan_final_state_is_not_kept(tmp_path):
    # With mbarStride, the last samples of a window are not evaluated.
    simulation = _toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0]
    simulation.context.setPositions([[math.nan] * 3] * simulation.system.getNumParticles())
    with pytest.raises(mm.OpenMMException, match="NaN"):
        KeptPieces(str(tmp_path / "w")).write(0, simulation.context, energies=np.zeros((1, 3)))
    assert os.listdir(tmp_path / "w") == []


def test_slow_calculation_reports_progress_every_minute(monkeypatch):
    # One 25th of a window can take hours on a slow machine. A process waiting for a sign of life
    # would then assume that this one is dead.
    now = [0.0]
    monkeypatch.setattr("protonica.calibration._charging.time.monotonic", lambda: now.__setitem__(0, now[0] + 25.0) or now[0])
    protocol, told = CalibrationProtocol(numWindows=2, equilibrationSteps=1, productionSteps=100, sampleInterval=1, numBootstrap=0), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chargingFreeEnergyMBAR(_toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0], 1, 0, protocol, progress=lambda done, total: told.append(done))
    assert told == sorted(told) and told[-1] == 202 and len(told) > 60


def test_write_is_atomic_and_can_keep_first_file(tmp_path):
    path = tmp_path / "x.json"

    def fails(file):
        file.write("half")
        assert not path.exists()
        raise OSError("the disk is full")
    with pytest.raises(OSError):
        writeWhole(str(path), fails)
    assert os.listdir(tmp_path) == []
    assert writeWhole(str(path), lambda file: file.write("one"), replace=False) is True
    assert writeWhole(str(path), lambda file: file.write("two"), replace=False) is False and path.read_text() == "one"
    assert writeWhole(str(path), lambda file: file.write("three")) is True and path.read_text() == "three" and os.listdir(tmp_path) == ["x.json"]


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

_SETTINGS = """
forcefieldFiles = ["amber10-constph.xml", "tip3p.xml"]
structures = ["CYS"]
seed = 3
[protocol]
numWindows = 6
equilibrationSteps = 4
productionSteps = 400
sampleInterval = 4
numBootstrap = 10
[solvation]
padding = 0.9
nonbondedCutoff = 0.7
minimizeIterations = 10
equilibrationSteps = 5
barostatInterval = 5
"""


def _command(*arguments, **settings):
    return [sys.executable, "-W", "ignore", "-m", "protonica", "calibrate", *map(str, arguments)]


def test_terminated_job_releases_task_for_next_job(tmp_path):
    # A scheduler ends a job with SIGTERM. The next job then finds the task free at once and
    # continues after the existing windows.
    settings = tmp_path / "small.toml"
    settings.write_text(_SETTINGS)
    environment = {**os.environ, "OPENMM_CPU_THREADS": "1"}
    process = subprocess.Popen(_command(settings, "--platform", "CPU"), env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    first = tmp_path / "small" / "task_000" / "0001"
    limit = time.monotonic() + 300.0
    while not (first / "window_001.npz").exists() and process.poll() is None and time.monotonic() < limit:
        time.sleep(0.02)
    process.send_signal(signal.SIGTERM)
    said, _ = process.communicate(timeout=300)
    assert process.returncode == 143 and (first / "left.json").exists(), said
    there = len(list(first.glob("window_*.npz")))
    # If the task were not free, the second job would wait for ten minutes.
    second = subprocess.run(_command(settings, "--platform", "CPU", "--output", tmp_path / "table.json"), env=environment, capture_output=True, text=True, timeout=500)
    assert second.returncode == 0 and "All tasks are done" in second.stdout, second.stdout + second.stderr
    result = json.loads((tmp_path / "small" / "task_000" / "result.json").read_text())
    assert result["windowsFromBefore"] == there >= 2
    assert not list((tmp_path / "small").rglob("window_*"))          # the samples are deleted once the result is written
    assert ReferenceEnergies.load(tmp_path / "table.json").getReferenceEnergy("CYS") == pytest.approx(result["deltaG"])
    assert "CYS " in second.stdout and f"{result['deltaG']:.2f} ± {result['std']:.2f} kJ/mol" in second.stdout


def test_command_prints_plan_and_status(tmp_path, capsys):
    settings = tmp_path / "small.toml"
    settings.write_text(_SETTINGS)
    before = signal.getsignal(signal.SIGTERM)
    assert campaigns.main([str(settings), "--status"]) == 1 and "small yet. Create it with --plan, or start a run." in capsys.readouterr().err
    assert not (tmp_path / "small").exists()
    assert campaigns.main([str(settings), "--plan"]) == 0
    planned = capsys.readouterr().out
    assert "small: 1 tasks of 0.004848 ns" in planned and "0  CYS (CYS, state 0 to 1)" in planned and "Each task has 6 windows of 0.0008 ns" in planned
    assert campaigns.main([str(settings), "--status"]) == 0 and "1 waiting" in capsys.readouterr().out
    assert campaigns.main([str(tmp_path / "small"), "--status"]) == 0 and "1 waiting" in capsys.readouterr().out     # opened by its directory
    assert campaigns.main([str(settings), "--task", "3"]) == 1 and "--task 3: the tasks are numbered from 0 to 0." in capsys.readouterr().err
    settings.write_text(_SETTINGS.replace("seed = 3", "seed = 4"))
    assert campaigns.main([str(settings), "--status"]) == 1 and "seed is 3 there and 4 here" in capsys.readouterr().err
    assert signal.getsignal(signal.SIGTERM) is before


def test_plan_and_status_print_campaign_conditions(tmp_path, capsys):
    settings = tmp_path / "small.toml"
    settings.write_text(_SETTINGS.replace("seed = 3", "seed = 3\ntemperature = 310.0"))
    assert campaigns.main([str(settings), "--plan"]) == 0
    planned = capsys.readouterr().out
    assert re.search(r"small: 1 tasks of 0.004848 ns, 0.004848 ns in total ━━━\n  310 K, 1 bar, no salt, tip3p, boxes of \d\d\d atoms\n", planned)
    assert [campaigns._long(ns) for ns in (0.004848, 24.48, 999.9, 1000.4, 69629.0)] == ["0.004848 ns", "24.48 ns", "999.9 ns", "1,000 ns", "69,629 ns"]
    assert "The expected time is shown here as soon as a task has started." in planned
    campaign = CalibrationCampaign(tmp_path / "small")
    with open(os.path.join(claims.Claim(campaign._folder(campaign.tasks[0])).folder, "progress.json"), "w") as file:
        json.dump({"done": 1, "total": 2, "nsPerDay": 0.004848, "hoursLeft": 12.0, "platform": "CUDA"}, file)
    campaigns.main([str(settings), "--plan"])
    assert "a task takes 1 day" in capsys.readouterr().out.replace("24 h", "1 day")
    campaigns.main([str(settings), "--status"])
    said = capsys.readouterr().out
    assert "\n  310 K, 1 bar, no salt, tip3p, boxes of " in said and " with CUDA" in said
    record = campaign._record
    record["settings"].update(pressure=None, ionicStrength=0.15)
    record["compounds"]["CYS"].update(water=None)
    record["compounds"]["other"] = {"atoms": 12345, "water": "opc"}
    assert re.fullmatch(r"310 K, boxes without pressure relaxation, 0.15 mol/L of salt, a custom water model and opc, boxes of \d\d\d to 12,345 atoms", campaign._conditions())


@pytest.mark.parametrize("setting, said", [
    ("temperature = 25", "temperature = 25: a number without a unit is in K here, so this value is probably wrong. Is it in degrees Celsius"),
    ("pressure = 101325.0", "pressure = 101325: .* is in bar here.* Is it in Pa"), ("ionicStrength = 150", "ionicStrength = 150: .* is in mol/L here.* Is it in mmol/L"),
    ("[solvation]\npadding = 12", "padding = 12: .* is in nm here.* Is it in angstrom"), ("[solvation]\ntimestep = 2", "timestep = 2: .* is in ps here.* Is it in fs"),
    ("[solvation]\nnonbondedCutoff = 9", "nonbondedCutoff = 9: .* is in nm here")])
def test_implausible_number_is_refused(tmp_path, capsys, monkeypatch, setting, said):
    monkeypatch.setattr(campaigns, "_solvatedCompound", lambda *_, **__: pytest.fail("a box of any size is built"))
    (tmp_path / "s.toml").write_text('forcefieldFiles = ["amber10-constph.xml", "tip3p.xml"]\nstructures = ["CYS"]\n' + setting + "\n")
    assert campaigns.main([str(tmp_path / "s.toml"), "--plan"]) == 1
    assert re.search(f"error: {said}", capsys.readouterr().err) and not (tmp_path / "s").exists()


def test_plausibility_check_accepts_quantities_with_units(monkeypatch):
    import protonica.calibration._compounds as compounds
    from protonica.calibration._compounds import _checkNumbers
    monkeypatch.setattr(compounds, "_solvatedCompound", lambda *_, **__: pytest.fail("a box is built, and sampled for hours"))
    _checkNumbers(temperature=25.0 * u.kelvin, padding=12.0 * u.nanometer, pressure=None, timestep=0.004, waterModel="opc", minimize=True, ionicStrength=0)
    for name, value in (("temperature", 199.0), ("temperature", 801), ("pressure", -1.0), ("ionicStrength", 10.5), ("padding", -0.1)):
        with pytest.raises(ValueError, match=f"{name} = "):
            _checkNumbers(**{name: value})
    with pytest.raises(ValueError, match="temperature = 25"):
        calibrateReferenceEnergies({"CYS": discoverModelCompounds()["CYS"]}, _FILES, temperature=25)


def test_window_without_samples_is_refused(tmp_path):
    empty = CalibrationProtocol(productionSteps=100)
    for ask in (lambda: _campaign(tmp_path / "c", protocol=empty), lambda: calibrateReferenceEnergies({}, _FILES, protocol=empty)):
        with pytest.raises(ValueError, match=r"A window of 100 steps \(productionSteps\) contains no sample, because a sample is taken every 500 "
                                             r"steps \(sampleInterval\)"):
            ask()
    assert not (tmp_path / "c").exists() and _protocolOf(CalibrationProtocol(productionSteps=500)).numSamples == 1


def test_interrupted_command_says_task_is_given_back(tmp_path, monkeypatch, capsys):
    (tmp_path / "small.toml").write_text(_SETTINGS)
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        assert campaigns.main([str(tmp_path / "small.toml")]) == 130
    except KeyboardInterrupt:                                        # it would end the test run
        pytest.fail("a traceback")
    assert capsys.readouterr().err == "\nStopped. The task is released, and the next start continues after its last finished window.\n"


def test_process_reports_its_platform(tmp_path, capsys, monkeypatch):
    campaign = _campaign(tmp_path / "c")
    monkeypatch.setattr(campaign, "_share", lambda *_: None)
    campaign.run(platform=_CPU["platform"])
    assert "0 of 1 tasks are done. This process computes with CPU.\n" in capsys.readouterr().out
    monkeypatch.setattr(campaigns, "inMixedPrecision", lambda platform, properties: (_CPU["platform"] if platform is None else platform, {}))
    campaign.run()
    assert "computes with CPU. No GPU works here. To get an error in this case, select a GPU platform, for example with --platform CUDA." in capsys.readouterr().out
    gpu = types.SimpleNamespace(getName=lambda: "CUDA")
    monkeypatch.setattr(campaigns, "inMixedPrecision", lambda platform, properties: (gpu, {}))
    campaign.run()
    assert "This process computes with CUDA.\n" in capsys.readouterr().out


def test_second_sigterm_does_not_block_task_release(tmp_path, monkeypatch):
    (tmp_path / "small.toml").write_text(_SETTINGS)
    seen = []

    def run(self, task=None, **settings):
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5.0)
        except SystemExit:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.01)
            seen.append("given back")
            raise
    monkeypatch.setattr(CalibrationCampaign, "run", run)
    with pytest.raises(SystemExit) as stop:
        campaigns.main([str(tmp_path / "small.toml")])
    assert stop.value.code == 143 and seen == ["given back"]


@pytest.mark.parametrize("error", [RuntimeError("Task 1 failed, like the task before it."), mm.OpenMMException("no device")])
def test_gpu_error_under_mpi_does_not_exit_with_failure(tmp_path, monkeypatch, capsys, error):
    # mpirun ends all its processes if one of them exits with an error.
    for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE", "SLURM_NTASKS"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "small.toml").write_text(_SETTINGS)

    def run(self, task=None, **settings):
        raise error
    monkeypatch.setattr(CalibrationCampaign, "run", run)
    assert campaigns.main([str(tmp_path / "small.toml")]) == 1 and capsys.readouterr().err == f"error: {error}\n"
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    assert campaigns.main([str(tmp_path / "small.toml")]) == 0 and capsys.readouterr().err == f"error: {error}\n"


def test_exit_code_reports_failed_tasks(tmp_path, monkeypatch):
    for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE", "SLURM_NTASKS"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "small.toml").write_text(_SETTINGS)
    asked = []
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: asked.append(settings["retry"]))
    assert campaigns.main([str(tmp_path / "small.toml")]) == 0       # others are still working on the tasks
    claim = claims.Claim(str(tmp_path / "small" / "task_000"))
    writeWhole(os.path.join(claim.folder, "failed.json"), lambda file: file.write('{"host": "node1", "error": "NaN"}'))
    assert campaigns.main([str(tmp_path / "small.toml"), "--retry"]) == 1 and asked == [False, True]
    monkeypatch.setenv("SLURM_NTASKS", "2")
    assert campaigns.main([str(tmp_path / "small.toml")]) == 0       # an error would end the other processes


def test_unfinished_table_is_not_written(tmp_path, monkeypatch, capsys):
    (tmp_path / "small.toml").write_text(_SETTINGS)
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: None)
    assert campaigns.main([str(tmp_path / "small.toml"), "--output", str(tmp_path / "t.json")]) == 0
    assert "t.json is not written yet, because the table is only complete when all tasks are done" in capsys.readouterr().out and not (tmp_path / "t.json").exists()


def test_validate_option_titrates_compounds(tmp_path, monkeypatch, capsys):
    (tmp_path / "small.toml").write_text(_SETTINGS)
    asked = []
    monkeypatch.setattr(CalibrationCampaign, "validate", lambda self, compound=None, **settings: asked.append(settings))
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: None)
    assert campaigns.main([str(tmp_path / "small.toml"), "--validate"]) == 0 and asked == []
    assert "titrated when all tasks are done. Start this command again at that time" in capsys.readouterr().out
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: ReferenceEnergies())
    assert campaigns.main([str(tmp_path / "small.toml")]) == 0 and asked == []
    monkeypatch.setattr(CalibrationCampaign, "_printTasks", lambda self, file: asked.append("tasks"))
    monkeypatch.setattr(CalibrationCampaign, "_printTitrations", lambda self, file: asked.append("titrations"))
    assert campaigns.main([str(tmp_path / "small.toml"), "--validate", "--retry", "--platform", "CPU"]) == 0
    assert asked.pop() == "tasks"                                    # validate() reports on the titrations itself
    assert [(one["retry"], one["platform"].getName()) for one in asked] == [(True, "CPU")]


def test_example_output_is_a_valid_settings_file(tmp_path, capsys):
    assert campaigns.main(["--example"]) == 0
    text = capsys.readouterr().out
    path = tmp_path / "example.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match=r"the file.*my_ff\.xml does not exist\. Paths are relative to the settings file"):
        campaigns._settingsFrom(str(path))                           # the force field is the one setting without a usable example
    (tmp_path / "my_ff.xml").write_text("<ForceField/>")
    settings = campaigns._settingsFrom(str(path))
    assert settings["directory"] == str(tmp_path / "my_calibration") and settings["protocol"] == "production" and len(settings["structures"]) == 6
    # The commented-out lines in the file are valid settings too.
    lines = text.splitlines()
    hidden = "\n".join(line[2:] for line in lines if line.startswith("# ") and ("=" in line or line.startswith("# [")))
    shown = "\n".join(line for line in lines if not line.startswith(("structures", "protocol")))
    whole = tomllib.loads(shown + "\n" + hidden)
    path.write_text(text.replace('\nprotocol = "production"', "\n# the other").replace("\n# protocol = {", "\nprotocol = {"))
    assert campaigns._settingsFrom(str(path))["protocol"] == CalibrationProtocol.preset("production", numWindows=32)
    assert set(whole["structures"]) == {"XYZ", "TAIL"} and whole["pKas"] == {"XYZ": 4.5} and set(whole["solvation"]) <= set(campaigns._SOLVATION)


def test_settings_file_paths_and_values_are_read_correctly(tmp_path, monkeypatch):
    (tmp_path / "mine.xml").write_text("<ForceField/>")
    (tmp_path / "a.pdb").write_text("")
    path = tmp_path / "s.toml"
    head = 'forcefieldFiles = ["mine.xml", "tip3p.xml"]\n'
    path.write_text(head + 'pressure = false\n[structures]\nA = "a.pdb"\nB = {file = "a.pdb", residues = ["3"], termini = true}\n'
                    '[protocol]\npreset = "quick"\nseed = 5\n')
    settings = campaigns._settingsFrom(str(path))
    assert settings == {
        "directory": str(tmp_path / "s"), "forcefieldFiles": [str(tmp_path / "mine.xml"), "tip3p.xml"], "pressure": None,
        "structures": {"A": str(tmp_path / "a.pdb"), "B": {"file": str(tmp_path / "a.pdb"), "residues": ["3"], "termini": True}},
        "protocol": CalibrationProtocol.preset("quick", seed=5)}
    path.write_text(head + 'structures = ["CYS"]\n[protocol]\nnumWindows = 32\n')
    assert campaigns._settingsFrom(str(path))["protocol"] == CalibrationProtocol.preset("standard", numWindows=32)
    path.write_text('forcefieldFiles = "mine.xml"\nstructures = "CYS"\n')
    assert campaigns._settingsFrom(str(path))["forcefieldFiles"] == [str(tmp_path / "mine.xml")]
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "here.xml").write_text("<ForceField/>")
    monkeypatch.chdir(tmp_path / "elsewhere")
    # The file names of OpenMM contain folders. A file of the same name that happens to be in the
    # working directory must not be used.
    (tmp_path / "elsewhere" / "tip3p.xml").write_text("<ForceField/>")
    path.write_text('forcefieldFiles = ["ff19SB-constph.xml", "amber19/opc.xml", "tip3p.xml"]\nstructures = "CYS"\n')
    theirs = campaigns._settingsFrom(str(path))["forcefieldFiles"]
    assert theirs[:2] == ["ff19SB-constph.xml", "amber19/opc.xml"] and os.path.join("openmm", "app", "data") in theirs[2]
    for name in ("here.xml", "sub/none.xml"):                        # one file in the working directory and one that does not exist
        path.write_text(f'forcefieldFiles = ["{name}"]\nstructures = ["CYS"]\n')
        with pytest.raises(ValueError, match=f"the file .*{name} does not exist. Paths are relative to the settings file"):
            campaigns._settingsFrom(str(path))
    for text, said in ((head + 'structures = ["CYS"]\ntemprature = 300.0\n', "s.toml contains unknown settings: temprature"), (head, r"s\.toml must contain structures"),
                       ("structures = [\n", r"s\.toml is not a valid settings file"),
                       (head + 'structures = ["CYS"]\n[protocol]\nwindows = 3\n', r"\[protocol\] contains unknown fields: windows\. The fields are preset and")):
        path.write_text(text)
        with pytest.raises(ValueError, match=said):
            campaigns._settingsFrom(str(path))


@pytest.mark.parametrize("environment, device", [({}, "0"), ({"SLURM_LOCALID": "2"}, "2"), ({"OMPI_COMM_WORLD_LOCAL_RANK": "5"}, "1")])
def test_gpus_of_node_are_distributed_over_processes(monkeypatch, tmp_path, environment, device):
    for name in ("OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID", "MPI_LOCALRANKID", "PMI_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    (tmp_path / "small.toml").write_text(_SETTINGS)
    asked, gpu = [], object()
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: asked.append((settings["platform"], settings["platformProperties"])))
    monkeypatch.setattr(campaigns, "_gpuPlatform", lambda: gpu)
    assert campaigns.main([str(tmp_path / "small.toml"), "--gpus-per-node", "4"]) == 0 and asked == [(gpu, {"DeviceIndex": device})]


def test_fastest_gpu_platform_is_chosen(monkeypatch, tmp_path, capsys):
    # OpenMM applies platform properties only if the platform is named, so the command must name
    # one.
    platforms = [types.SimpleNamespace(getPropertyNames=lambda names=names: names, getSpeed=lambda speed=speed: speed, name=name)
                 for name, names, speed in (("CPU", ("Threads",), 10), ("OpenCL", ("DeviceIndex",), 50), ("CUDA", ("DeviceIndex",), 100))]
    monkeypatch.setattr(campaigns.mm.Platform, "getNumPlatforms", lambda: len(platforms))
    monkeypatch.setattr(campaigns.mm.Platform, "getPlatform", platforms.__getitem__)
    assert campaigns._gpuPlatform().name == "CUDA"
    del platforms[1:]
    (tmp_path / "small.toml").write_text(_SETTINGS)
    assert campaigns.main([str(tmp_path / "small.toml"), "--gpus-per-node", "4"]) == 1
    assert "error: --gpus-per-node: OpenMM has no GPU platform on this machine" in capsys.readouterr().err
    assert not (tmp_path / "small" / "task_000").exists()

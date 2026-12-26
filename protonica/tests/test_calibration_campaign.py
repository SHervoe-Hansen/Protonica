"""
The calibration that many jobs share: its tasks and its table, how the tasks are shared out, what a job that is stopped leaves,
and the command with its file of settings.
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
    """A campaign of two compounds that is done: five free energies from as little sampling as there can be."""
    path = tmp_path_factory.mktemp("campaign") / "two"
    campaign = _campaign(path, ("CYS", "ASP"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                              # (of windows that are too short, and hardly overlap)
        campaign.table = campaign.run(verbose=False, **_CPU)
    campaign.path = path
    return campaign


def _results(campaign):
    return [json.loads((campaign.path / f"task_{task.index:03d}" / "result.json").read_text()) for task in campaign.tasks]


def test_a_campaign_has_a_task_for_each_pair_of_states_that_the_table_needs(done):
    assert [(task.index, task.compound, task.residue, task.channel, task.protonatedState, task.deprotonatedState, task.side)
            for task in done.tasks] == [(0, "CYS", "CYS", "default", 0, 1, "protonated"),
                                        *((k, "ASP", "AS4", "default", k, 0, "protonated") for k in range(1, 5))]
    assert str(done.tasks[2]) == "ASP (AS4, state 2 to 0)"
    assert "5 of 5 tasks done" in repr(done)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_table_of_a_campaign_is_made_of_the_results_of_its_tasks(done, tmp_path):
    results, table = _results(done), done.getReferenceEnergies()
    acid = combineChannel([one["deltaG"] for one in results[1:]], [one["std"] for one in results[1:]], 298.15)
    waters = {name: done._record["compounds"][name]["waters"] for name in ("CYS", "ASP")}
    densities = {"CYS": waters["CYS"] / results[0]["volumeMean"], "AS4": waters["ASP"] / np.mean([one["volumeMean"] for one in results[1:]])}
    assert table.waterDensity == pytest.approx(np.mean(list(densities.values())))
    # Each box holds its own share of water, and the energies are given for that of the table: 2.2235 kJ/mol for one more per nm^3.
    assert abs(densities["CYS"] - densities["AS4"]) > 0.01
    for residue, measured in (("CYS", results[0]["deltaG"]), ("AS4", acid[0])):
        assert table.getReferenceEnergy(residue) == pytest.approx(measured + 2.2235 * (densities[residue] - table.waterDensity))
    assert table.getChannelCalibration("AS4").std == pytest.approx(acid[1])
    assert (table.forcefield, table.waterModel, table.model, table.temperature) == ("amber10", "tip3p", "charge_accumulation", 298.15)
    record = table.asDict()["metadata"]["calibration"]
    assert record["channels"]["AS4:default"]["tasks"] == [1, 2, 3, 4] and set(record["channels"]["AS4:default"]["symmetry"]) >= {"syn", "anti"}
    assert sorted(task["proton"] for task in record["tasks"][1:]) == ["HD11", "HD12", "HD21", "HD22"]
    assert record["settings"]["protocol"]["numWindows"] == 3 and record["tasks"][0]["versions"]["openmm"] == record["versions"]["openmm"]
    # The run that did the last task gave it and wrote it, and it is a table as any other.
    assert done.table == table == ReferenceEnergies.load(done.path / "reference_energies.json")
    table.save(tmp_path / "again.json")
    assert ReferenceEnergies.load(tmp_path / "again.json") == table


def test_what_tells_that_a_result_is_not_to_be_trusted_is_said(done, tmp_path):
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
    assert [one[:90] for one in said([0.3] * 4, [-100.0 if one == "HD1" else -104.0 for one in oxygen])] == [
        "AS4:default: the two oxygens of the acid are equal and gave different free energies (\"symm"]


def test_a_table_is_not_made_while_a_task_is_missing(tmp_path):
    campaign = _campaign(tmp_path / "c", ("HIS",))
    with pytest.raises(ValueError, match=r"2 of 2 tasks are not done: 0 \(HIS \(HIP:HD1, state 0 to 2\)\), 1 .*wrong values"):
        campaign.getReferenceEnergies()


def test_the_status_says_what_is_done_and_what_came_of_it(done, capsys):
    assert [one.state for one in done.getStatus()] == ["done"] * 5 and all(one.progress == 1.0 for one in done.getStatus())
    done.printStatus()
    printed = capsys.readouterr().out
    assert "5 done ━━━" in printed and "too little: take more windows" in printed
    assert f"{_results(done)[0]['deltaG']:9.2f} ± {_results(done)[0]['std']:.2f} kJ/mol" in printed


def test_a_campaign_is_opened_by_its_directory_alone_from_anywhere(done, monkeypatch):
    monkeypatch.chdir(os.path.dirname(done.directory))
    again = CalibrationCampaign("two")
    monkeypatch.chdir("/")
    assert again.tasks == done.tasks and again.protocol == _TINY and all(one.state == "done" for one in again.getStatus())
    for settings, named in ({"protocol": "production"}, "protocol"), ({"temperature": 298.15 * u.kelvin, "seed": 7}, "temperature, seed"), \
            ({"forcefieldFiles": _FILES}, "forcefieldFiles"):        # (they would not be heeded)
        with pytest.raises(TypeError, match=f"^{named} without structures"):
            CalibrationCampaign(done.directory, **settings)


@pytest.mark.parametrize("change, said", [
    ({"temperature": 310.0 * u.kelvin}, "temperature is 298.15 there, and 310.0 here"),
    ({"pressure": None}, "pressure is 1.0 there, and not set here"),
    ({"solvation": {**_BOX, "padding": 10.0 * u.angstrom}}, "solvation: padding is 0.9 there, and 1.0 here"),
    ({"protocol": "quick"}, "protocol: numWindows is 3 there, and 8 here"),
    ({"pKas": {"CYS": 8.0}}, "pKas: CYS is not set there, and 8.0 here"),
    ({"structures": ("CYS",)}, "structures: ASP is ACE-ASP-NME.pdb there, and not set here"),
    ({"structures": {name: {"file": discoverModelCompounds()[name], "residues": ["2"]} for name in ("CYS", "ASP")}},
     "structures: residues of ASP is not set there, and ['2'] here"),
    ({"seed": 8}, "seed is 7 there, and 8 here")])
def test_a_campaign_with_other_settings_needs_a_directory_of_its_own(done, change, said):
    with pytest.raises(ValueError, match="was made with other settings: .*") as refused:
        _campaign(done.directory, **{"structures": ("CYS", "ASP"), **change})
    assert said in str(refused.value)
    _campaign(done.directory, ("CYS", "ASP"), seed=None)             # (which asks for none)


# ---------------------------------------------------------------------------
# What a campaign is made of
# ---------------------------------------------------------------------------

def test_a_campaign_keeps_copies_of_the_files_that_are_yours(tmp_path):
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
    with pytest.raises(ValueError, match="forcefieldFiles: a file has another content.*Opened by its directory alone, the campaign goes on"):
        CalibrationCampaign(tmp_path / "c", {"mine": str(pdb)}, [str(ff), "tip3p.xml"], **settings)
    ff.unlink()
    pdb.rename(mine / "moved.pdb")
    with pytest.raises(FileNotFoundError, match="There is no .*cys.pdb, .*my_ff.xml any more. .* opened by its directory alone"):
        CalibrationCampaign(tmp_path / "c", {"mine": str(pdb)}, [str(ff), "tip3p.xml"], **settings)
    assert CalibrationCampaign(tmp_path / "c")._simulation("mine", start=False).system.getNumParticles() > 300
    # A file that includes others stays where it is, since these are found from there.
    (mine / "core.xml").write_text(text)
    ff.write_text('<ForceField><Include file="core.xml"/></ForceField>')
    other = CalibrationCampaign(tmp_path / "d", {"mine": str(mine / "moved.pdb")}, [str(ff), "tip3p.xml"], **settings)
    assert other._file("my_ff.xml") == str(ff) and [one for one in os.listdir(tmp_path / "d" / other._record["files"]) if one.endswith("ml")] == []
    (mine / "core.xml").write_text(text.replace('charge="0.4157"', 'charge="0.4158"').replace('charge="-0.4157"', 'charge="-0.4158"'))
    with pytest.raises(ValueError, match="The versions are the same, so a file has another content that the campaign has no copy of"):
        other.run(verbose=False, **_CPU)


def test_a_structure_comes_back_from_its_record_as_it_was():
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
    ({"structures": ("CYS", "XYZ")}, ValueError, "Protonica has no compound XYZ. It has ASP, CYS, .*NTERM"),
    ({"solvation": {"engine": None}}, TypeError, "has no place for engine"),
    ({"solvation": {"pinBoxAfterEquilibration": True}}, TypeError, "has no place for pinBoxAfterEquilibration"),
    ({"solvation": {"padding": 1.0 * u.kelvin}}, TypeError, "padding must be a quantity compatible with nanometer"),
    ({"protocol": "best"}, ValueError, "There is no schedule 'best'. There are 'quick', 'standard', 'production'"),
    ({"neutralize": "no"}, TypeError, "neutralize is True or False, not 'no'"),
    ({"structures": ()}, ValueError, "A campaign needs a compound: structures= is empty"),
    ({"structures": {}}, ValueError, "A campaign needs a compound: structures= is empty"),
    ({"structures": {"CYS": {"path": "x.pdb"}}}, ValueError, 'has "file" and, where it is needed, "residues"')])
def test_what_no_campaign_can_be_made_of_is_refused_and_leaves_nothing(tmp_path, settings, error, said):
    with pytest.raises(error, match=said):
        _campaign(tmp_path / "c", **settings)
    assert not (tmp_path / "c" / "campaign.json").exists() and not list((tmp_path / "c").glob("made-*") if (tmp_path / "c").exists() else [])


def test_of_the_processes_that_make_a_campaign_at_once_one_is_right(tmp_path):
    made, barrier = [], threading.Barrier(4)

    def make(seed):
        barrier.wait()
        made.append(CalibrationCampaign(tmp_path / "c", ["CYS"], _FILES, protocol=_TINY, solvation=_BOX))
    crowd = [threading.Thread(target=make, args=(seed,)) for seed in range(4)]
    [one.start() for one in crowd]
    [one.join() for one in crowd]
    assert len(made) == 4 and len({one._record["seed"] for one in made}) == 1
    assert sorted(os.listdir(tmp_path / "c")) == ["campaign.json", made[0]._record["files"]]


def test_a_campaign_is_whole_or_not_there_wherever_its_making_is_interrupted(tmp_path, monkeypatch):
    # Its files are taken away again if it was not made. It was, if the interruption comes when campaign.json is there already.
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
                        kept[0] if kept else kept.append(real(self, *_arguments, **settings)) or kept[0])        # (one is enough for all of them)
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
            there = [name for name in os.listdir(directory) if not name.endswith(".tmp")]        # (one that was not finished may stay)
            assert not there or sorted(there) == ["campaign.json", CalibrationCampaign(directory)._record["files"]], at
            whole += bool(there)
    finally:
        sys.settrace(before)
    assert at > 10 and 0 < whole < at - 1


def test_the_tasks_of_another_campaign_are_not_taken_over(tmp_path):
    # (Their results do not say what they were for.)
    _campaign(tmp_path / "c")
    os.makedirs(tmp_path / "c" / "task_000")
    _campaign(tmp_path / "c")
    os.remove(tmp_path / "c" / "campaign.json")
    with pytest.raises(ValueError, match="has the tasks of a campaign whose campaign.json is gone"):
        _campaign(tmp_path / "c")


def test_the_settings_of_a_campaign_are_those_of_its_simulations(tmp_path, monkeypatch):
    own = {"padding": 0.8, "nonbondedCutoff": 7.0 * u.angstrom, "friction": 2.0 / u.picosecond, "timestep": 1.0 * u.femtosecond, "rigidWater": False,
           "minimize": False, "barostatInterval": 7, "equilibrationSteps": 0}
    campaign = _campaign(tmp_path / "c", temperature=310.0, pressure=2.0 * u.bar, solvation=own)
    simulation = campaign._simulation("CYS", platform=Platform.getPlatformByName("Reference"), seed=11)
    barostat, = (force for force in simulation.system.getForces() if isinstance(force, mm.MonteCarloBarostat))
    force, = (force for force in simulation.system.getForces() if isinstance(force, mm.NonbondedForce))
    assert (barostat.getDefaultPressure() / u.bar, barostat.getDefaultTemperature() / u.kelvin, barostat.getFrequency()) == (2.0, 310.0, 7)
    assert force.getCutoffDistance() / u.nanometer == pytest.approx(0.7) and simulation.temperature == 310.0 and simulation.seed == 11
    assert simulation.integrator.getStepSize() / u.picosecond == pytest.approx(0.001) and simulation.compoundIntegrator.getIntegrator(0).getFriction() * u.picosecond == 2.0
    assert simulation.system.getNumConstraints() < 2.5 * campaign._record["compounds"]["CYS"]["waters"]       # (rigid water has three each)
    free = _campaign(tmp_path / "d", pressure=None)._simulation("CYS", start=False, **_CPU)
    assert free.context.getPlatform().getPropertyValue(free.context, "Threads") == "1"
    assert not [force for force in free.system.getForces() if isinstance(force, mm.MonteCarloBarostat)]


def test_the_box_of_a_compound_has_the_salt_and_the_ions_that_were_asked_for(tmp_path):
    campaign = CalibrationCampaign(tmp_path / "c", ["LYS"], [*_FILES, "ions_jc_tip3p.xml"], protocol=_TINY, ionicStrength=0.4, neutralize=True,
                                   solvation={**_BOX, "positiveIon": "K+", "negativeIon": "Cl-"}, model="co-ion")
    names = [residue.name for residue in campaign._simulation("LYS", start=False).topology.residues() if residue.name != "HOH"][3:]
    assert set(names) == {"K", "CL"} and names.count("CL") == names.count("K") + 1             # (one for the charge of the lysine)


def test_a_task_begins_in_a_relaxed_box_and_goes_on_without_relaxing_it(tmp_path, monkeypatch):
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


def test_two_compounds_of_one_entry_of_the_table_are_two_campaigns(tmp_path):
    # Their free energies would be combined as if they were two states of one acid, with a small error and no sign of it.
    cysteine = discoverModelCompounds()["CYS"]
    with pytest.raises(ValueError, match="other: its site goes by CYS, as one of one does"):
        _campaign(tmp_path / "c", {"one": cysteine, "other": cysteine})
    assert os.listdir(tmp_path / "c") == []


def test_a_structure_in_which_nothing_titrates_is_refused(tmp_path):
    alanine = tmp_path / "ala.pdb"
    alanine.write_text("".join(line for line in open(discoverModelCompounds()["CYS"]) if line[12:16].strip() not in ("SG", "HG"))
                       .replace("CYS", "ALA").replace(" HB2 ALA", " HB1 ALA").replace(" HB3 ALA", " HB2 ALA"))
    with pytest.raises(ValueError, match="^mine: The model compound has no titration site"):
        _campaign(tmp_path / "c", {"mine": str(alanine)})


def test_what_a_label_contradicts_is_said_where_the_campaign_is_made(tmp_path):
    with pytest.warns(UserWarning) as caught:
        CalibrationCampaign(tmp_path / "c", ["CYS"], _FILES, protocol=_TINY, solvation=_BOX, waterModel="opc", neutralize=True)
    assert [one.filename for one in caught] == [__file__] * 2
    assert "gets no label for its model" in str(caught[0].message) and "labelled waterModel='opc'" in str(caught[1].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                               # (once, by the process that makes it)
        CalibrationCampaign(tmp_path / "c", ["CYS"], _FILES, protocol=_TINY, solvation=_BOX, waterModel="opc", neutralize=True)


def test_the_names_of_the_atoms_are_in_the_fingerprint():
    # (Two compounds can have one System by accident, and a state is found by the names.)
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


def test_the_files_with_the_hydrogens_of_a_residue_are_loaded_from_their_copies(tmp_path, monkeypatch):
    (tmp_path / "xyz_hydrogens.xml").write_text("<Residues/>")
    loaded = []
    monkeypatch.setattr(app.Modeller, "loadHydrogenDefinitions", staticmethod(lambda file: loaded.append(str(file))))
    campaign = _campaign(tmp_path / "c", hydrogenDefinitions=[str(tmp_path / "xyz_hydrogens.xml")])
    copy = campaign._path(campaign._record["files"], "xyz_hydrogens.xml")
    assert loaded and set(loaded) == {copy} and os.path.exists(copy)
    del loaded[:]
    CalibrationCampaign(tmp_path / "c")._simulation("CYS", start=False)
    assert loaded == [copy]


def test_two_systems_have_one_fingerprint_if_they_differ_by_rounding_or_seeds():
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
    with pytest.raises(FileNotFoundError, match="There is no campaign in .*nowhere. Give the structures"):
        CalibrationCampaign(tmp_path / "nowhere")
    assert not (tmp_path / "nowhere").exists()


def test_the_ends_of_a_chain_are_compounds_too(tmp_path):
    # The neutral amine of proline has two states for one, so its channel has two tasks on the side without the proton.
    # (Asked for again with its settings, as every job does: the files of OpenMM are not missed.)
    for _ in range(2):
        campaign = CalibrationCampaign(tmp_path / "c", ["NTERM_PRO", "TYR"], ["ff19SB-constph.xml", "amber19/opc.xml"], protocol=_TINY,
                                       solvation={"waterModel": "tip4pew", "padding": 0.8, "nonbondedCutoff": 0.7})
    assert [(task.residue, task.protonatedState, task.deprotonatedState, task.side) for task in campaign.tasks] == [
        ("NTERM_PRO", 0, 1, "deprotonated"), ("NTERM_PRO", 0, 2, "deprotonated"), ("TYR", 0, 1, "protonated")]
    assert campaign._record["labels"] == {"forcefield": "ff19sb", "waterModel": "opc", "model": "charge_accumulation"}


@pytest.mark.parametrize("pressure", [1.0, None])
def test_the_states_of_the_form_without_the_proton_are_combined_as_such(tmp_path, monkeypatch, pressure):
    # At 310 K, for two states of the neutral amine: the mean of exp(-G/RT), where that of an acid's four is one of exp(+G/RT).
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
    assert len({task["proton"] for task in record["tasks"]}) == 2    # (which of the two hydrogens each state has left)


def test_a_residue_that_loses_several_protons_needs_a_pka_for_each(tmp_path, monkeypatch):
    # One value for all of them would be the free energy of losing both.
    monkeypatch.setattr(campaigns, "_channelKeys", lambda simulation, site: ["default", "HD1"])
    with pytest.raises(ValueError, match="Give each of its protons a pKa of its own"):
        _campaign(tmp_path / "c", ("HIS",))


def test_a_residue_can_be_given_the_pka_of_each_of_its_protons(tmp_path):
    campaign = _campaign(tmp_path / "c", ("HIS", "ASP"), pKas={"HIP": {"HD1": 6.0, "HE2": 6.9}, "AS4": 3.9})
    simulation = campaign._simulation("HIS", start=False)
    assert [simulation.getReferencePKa("HIP", proton=proton) for proton in ("HD1", "HE2")] == [6.0, 6.9]
    assert campaign._simulation("ASP", start=False).getReferencePKa("AS4") == 3.9
    with pytest.raises(ValueError, match="pKas= names CYS, and the sites of the structures go by HIP, AS4"):
        _campaign(tmp_path / "d", ("HIS", "ASP"), pKas={"CYS": 3.9})
    with pytest.raises(ValueError, match="pKas= goes by the keys of the titration sites, and that of ASP is AS4"):
        _campaign(tmp_path / "d", ("HIS", "ASP"), pKas={"ASP": 3.9})


def test_one_site_of_a_structure_can_be_chosen(tmp_path):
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
    with pytest.raises(ValueError, match=r"residues=\['7'\] has to name residues of the structure by their ids"):
        _campaign(tmp_path / "d", {"second": {"file": str(peptide), "residues": ["7"]}})


def test_the_ions_of_a_box_have_ids_as_well_and_are_not_meant(tmp_path):
    # (They are numbered on from the residues before them, whatever the ids of the compound are.)
    lines = [line for line in open(discoverModelCompounds()["CYS"]) if line.startswith(("ATOM", "HETATM"))]
    (tmp_path / "cys.pdb").write_text("".join(f"{line[:22]}{int(line[22:26]) + 183:4d}{line[26:]}" for line in lines))
    peptide = {"file": str(tmp_path / "cys.pdb"), "residues": ["185"]}
    campaign = CalibrationCampaign(tmp_path / "c", {"CYS": peptide}, [*_FILES, "ions_jc_tip3p.xml"], protocol=_TINY, solvation=_BOX, ionicStrength=0.6)
    simulation = campaign._simulation("CYS", start=False)
    assert "185" in [residue.id for residue in simulation.topology.residues() if residue.name in ("NA", "CL")]
    assert [site.residueIndex for site in simulation.titrationSites] == [1]


@pytest.mark.parametrize("settings, error, said", [
    ({"numWindows": 1}, ValueError, "numWindows must be at least 2, and is 1"), ({"sampleInterval": -5}, ValueError, "sampleInterval must be at least 0"),
    ({"productionSteps": 2.5}, TypeError, "productionSteps is a whole number, not 2.5"), ({"numWindows": True}, TypeError, "numWindows is a whole number"),
    ({"equilibrationSteps": "3"}, TypeError, "equilibrationSteps is a whole number, not '3'"), ({"numBootstrap": None}, TypeError, "numBootstrap")])
def test_a_schedule_is_made_of_whole_numbers(settings, error, said):
    with pytest.raises(error, match=said):
        CalibrationProtocol(**settings)


def test_a_number_of_steps_can_be_written_as_one_writes_large_numbers():
    own = CalibrationProtocol.preset("production", productionSteps=2e7, numWindows=np.int64(16))
    assert (own.productionSteps, own.numWindows, own.seed) == (20_000_000, 16, None) and type(own.productionSteps) is type(own.numWindows) is int


def test_the_presets_are_schedules_with_names():
    assert CalibrationProtocol.preset("production").productionSteps == 50_000_000
    own = CalibrationProtocol.preset("quick", numWindows=12, seed=4)
    assert (own.numWindows, own.productionSteps, own.numSamples, own.seed) == (12, 50_000, 100, 4)
    # A schedule that is made by hand differs from the one that a calibration has without any by what is given, and by nothing else.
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
    """A campaign of seven tasks in which nothing was done, and the simulations of its compounds."""
    campaign = _campaign(tmp_path_factory.mktemp("campaign") / "seven", ("CYS", "ASP", "HIS"))
    return campaign, {name: campaign._simulation(name, start=False) for name in ("CYS", "ASP", "HIS")}


@pytest.fixture
def quick(monkeypatch, tmp_path, seven):
    """A campaign of seven tasks whose free energies are numbers out of a hat, and take a moment."""
    shutil.copytree(seven[0].directory, tmp_path / "c")
    campaign, calls, lock = CalibrationCampaign(tmp_path / "c"), [], threading.Lock()

    class Simulation:
        """What a campaign asks of a simulation that is not sampled."""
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
    monkeypatch.setattr(claims, "SILENT", 0.6)
    campaign.calls, campaign.estimate = calls, estimate
    return campaign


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


def test_only_one_of_many_gets_a_number(tmp_path):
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
    """For tests whose signs of life are parts of a second apart. (Lustre dates a file by the second, which is nothing to the ten minutes of a real campaign.)"""
    for k in range(3):
        (tmp_path / f"dated_{k}").write_text("")
        time.sleep(0.01)
    if all(os.stat(tmp_path / f"dated_{k}").st_mtime % 1.0 == 0.0 for k in range(3)):
        pytest.skip("this file system dates files by the second")


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_task_whose_process_is_dead_is_taken_over_and_one_that_wakes_up_stops(quick, fineTimes):
    # (The process that has it never gives a sign: its thread is not started.)
    dead = claims.Claim(quick._folder(quick.tasks[0]))
    assert quick.getStatus()[0].state == "running"
    begin = time.monotonic()
    quick.run(verbose=False)
    assert time.monotonic() - begin > claims.SILENT * 0.9 and sorted(quick.calls) == list(range(7))      # it was waited for
    assert [os.path.basename(one) for one in claims.claimsOf(dead.task)] == ["0001", "0002"]
    with pytest.raises(claims.TakenOver):
        dead.progressed()


def test_a_claim_that_was_silent_before_is_taken_over_at_once(quick, monkeypatch):
    # (Nobody waits ten minutes for a job that was killed yesterday.)
    dead = claims.Claim(quick._folder(quick.tasks[0]))
    os.utime(os.path.join(dead.folder, "alive"), (time.time() - 3600.0,) * 2)
    monkeypatch.setattr(campaigns.time, "sleep", lambda seconds: pytest.fail("waited"))
    quick.estimate.what = lambda task: None
    assert quick.getStatus()[0].state == "waiting"
    quick.run(0, verbose=False)
    assert quick.calls == [0]


def test_a_task_that_is_finished_between_two_looks_is_not_done_again(quick, monkeypatch):
    real, path = claims.Claim, os.path.join(quick._folder(quick.tasks[0]), "result.json")

    def claimed(folder, after=None):
        if folder == quick._folder(quick.tasks[0]):
            os.makedirs(folder)
            writeWhole(path, lambda file: json.dump({"nsPerDay": 1.0, "deltaG": -1.0, "std": 0.1, "overlapMin": 0.5}, file))
        return real(folder, after)
    monkeypatch.setattr(claims, "Claim", claimed)
    quick.run(0, verbose=False)
    assert quick.calls == [] and os.path.exists(os.path.join(quick._folder(quick.tasks[0]), "0001", "left.json"))


def test_a_task_of_which_only_the_sums_were_left_has_no_speed(quick, monkeypatch, capsys):
    monkeypatch.setattr(KeptPieces, "count", lambda self: _TINY.numWindows)
    quick.run(0)
    assert "ns/day" not in capsys.readouterr().out and math.isnan(quick.getStatus()[0].nsPerDay)
    campaigns._printPlan(quick)
    assert "ns/day" not in capsys.readouterr().out


def test_a_process_that_has_one_task_says_how_far_all_of_them_are(quick, capsys):
    assert quick.run(2) is None
    assert "\n1 of 7 tasks are done.\n" in capsys.readouterr().out


def test_who_was_not_fast_enough_looks_again(quick, monkeypatch):
    real, late = claims.Claim, [True]

    def claimed(folder, after=None):
        if late and late.pop():
            raise FileExistsError(folder)
        return real(folder, after)
    monkeypatch.setattr(claims, "Claim", claimed)
    monkeypatch.setattr(claims, "BEAT", 0.01)
    quick.run(0, verbose=False)
    assert quick.calls == [0]


def test_a_disk_that_is_full_for_a_moment_costs_no_window(quick, monkeypatch):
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


def test_who_comes_back_from_a_task_looks_anew_at_the_others(quick, fineTimes):
    # The owner of task 0 is alive when this process begins with task 1, gives a sign, and dies while it works on that.
    owner = claims.Claim(quick._folder(quick.tasks[0]))
    owner.__enter__()

    def outlives(task):
        if quick.calls == [1]:
            first = claims.lastSignOf(owner.folder)
            while claims.lastSignOf(owner.folder) == first:
                time.sleep(0.01)
            owner._over.set()                                        # (its thread ends, and it writes nothing: killed)
            owner._thread.join()
    quick.estimate.what = outlives
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert quick.run(verbose=False) is not None and quick.calls == [*range(1, 7), 0]


def test_the_failures_of_a_task_are_put_aside_by_several_at_once(tmp_path):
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
    ({"platformProperties": {"DeviceIndex": "0"}}, ValueError, "name it with platform="),
    ({"platform": Platform.getPlatformByName("Reference"), "platformProperties": {"DeviceIndex": "0"}}, mm.OpenMMException, "DeviceIndex")])
def test_a_platform_that_does_not_work_is_no_failure_of_a_task(quick, settings, error, said):
    with pytest.raises(error, match=said):
        quick.run(verbose=False, **settings)
    assert quick.calls == [] and not os.path.exists(quick._folder(quick.tasks[0]))


def test_a_process_that_is_taken_over_goes_on_with_the_next_task(quick, capsys):
    def overtaken(task):
        if quick.calls == [0]:
            claims.Claim(quick._folder(task), claims.claimsOf(quick._folder(task))[-1])
    quick.estimate.what = overtaken
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        thread = threading.Thread(target=quick.run)
        thread.start()
        thread.join()
    said = capsys.readouterr().out
    assert "another process has taken it over" in said and quick.calls == [*range(7), 0]       # (that one was silent in its turn)
    assert not os.path.exists(os.path.join(quick._folder(quick.tasks[0]), "0001", "failed.json"))


def test_a_process_leaves_when_every_task_is_in_living_hands(quick, capsys):
    quick.estimate.what = lambda task: time.sleep(1.5)
    crowd = [threading.Thread(target=quick.run, args=(task,), kwargs={"verbose": False}) for task in quick.tasks]
    [one.start() for one in crowd]
    while len(quick.calls) < 7:
        time.sleep(0.01)
    begin = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert CalibrationCampaign(quick.directory).run() is None    # seven others give their signs: nothing to do here
        waited = time.monotonic() - begin
        [one.join() for one in crowd]
    assert waited < 1.2 and sorted(quick.calls) == list(range(7))
    said = capsys.readouterr().out
    assert said.count("every task is taken: waiting for a sign of life") == 1 and "0 of 7 tasks are done, and there is none left for this process.\n" in said


def test_a_calculation_that_hangs_gives_no_sign_of_life(tmp_path, monkeypatch, fineTimes):
    monkeypatch.setattr(claims, "BEAT", 0.02)
    monkeypatch.setattr(claims, "STUCK", 0.3)
    with claims.Claim(str(tmp_path / "task")) as claim:
        time.sleep(0.15)
        first = claims.lastSignOf(claim.folder)
        time.sleep(0.1)
        second = claims.lastSignOf(claim.folder)
        time.sleep(0.3)
        third = claims.lastSignOf(claim.folder)
        time.sleep(0.15)
        assert first < second and claims.lastSignOf(claim.folder) == third
        claim.progressed()
        time.sleep(0.1)
        assert claims.lastSignOf(claim.folder) > third


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_task_that_fails_is_written_down_and_tried_once_more_elsewhere(quick, monkeypatch, capsys):
    host = ["node1"]
    monkeypatch.setattr(claims, "whoAmI", lambda: {"host": host[0], "process": 1, "job": None, "time": "now"})

    def fails(task):
        if task.index == 3:
            raise ArithmeticError("the energy is no number")
    quick.estimate.what = fails
    quick.run()
    said = capsys.readouterr().out
    assert quick.calls == list(range(7)) and "Failed: 3 (their folders have the tracebacks). Another node tries them once more" in said
    assert [one.state for one in quick.getStatus()] == ["done"] * 3 + ["waiting"] + ["done"] * 3
    quick.printStatus()
    assert "--retry, takes it up on this one" in capsys.readouterr().out                       # (there may be no other node)
    quick.run(verbose=False)                                         # this node had its turn
    host[0] = "node2"
    with pytest.raises(ValueError, match="1 of 7 tasks are not done"):
        quick.getReferenceEnergies()
    quick.run(verbose=False)
    host[0] = "node3"                                                # (two nodes are enough to know that it is the task)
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
def test_failures_with_a_success_between_them_are_those_of_their_tasks(quick):
    def fails(task):
        if task.index % 2:
            raise ArithmeticError("the energy is no number")
    quick.estimate.what = fails
    assert quick.run(verbose=False) is None and quick.calls == list(range(7))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_first_result_of_a_task_stays(quick):
    # (The process that was given up for dead had only the last sums to do.)
    path = os.path.join(quick._folder(quick.tasks[0]), "result.json")
    quick.estimate.what = lambda task: writeWhole(path, lambda file: file.write("{}")) if task.index == 0 else None
    quick.run(0, verbose=False)
    assert open(path).read() == "{}"


@pytest.mark.parametrize("keep", [True, False])
def test_the_samples_of_a_task_that_is_done_are_kept_if_they_are_asked_for(quick, keep):
    folder = quick._folder(quick.tasks[0])
    for number in ("0001", "0002"):
        claim = claims.Claim(folder, (claims.claimsOf(folder) or [None])[-1])
        open(os.path.join(claim.folder, f"window_00{int(number)}.npz"), "wb").close()
        writeWhole(os.path.join(claim.folder, "left.json"), lambda file: file.write("{}"))
    quick.run(0, keepSamples=keep, verbose=False)
    left = [(folder, name) for folder in os.listdir(folder) if folder.isdigit() for name in os.listdir(os.path.join(quick._folder(quick.tasks[0]), folder))
            if name.startswith("window")]
    assert sorted(left) == ([("0001", "window_001.npz"), ("0002", "window_002.npz")] if keep else [])


def test_a_process_with_two_failures_in_a_row_stops(quick):
    def broken(task):
        raise OSError("no such device")
    quick.estimate.what = broken
    with pytest.raises(RuntimeError, match=r"Task 1 failed, as the one before it. The traceback is in .*task_001.0001"):
        quick.run(verbose=False)
    assert quick.calls == [0, 1]
    with pytest.raises(RuntimeError, match="Task 5 failed. The traceback"):
        quick.run(5, verbose=False)


def test_another_system_stops_the_campaign_and_not_a_task(quick, monkeypatch):
    monkeypatch.setattr(campaigns, "fingerprintOf", lambda simulation: "another")
    quick._record["versions"]["openmm"] = "8.4"
    with pytest.raises(ValueError, match="The System of CYS is not the one that this campaign was made with. It was made with .* OpenMM 8.4, and this is"):
        quick.run(verbose=False)
    assert quick.calls == [] and all(one.state == "waiting" and one.note == "" for one in quick.getStatus())


@pytest.fixture
def asked(quick, monkeypatch):
    """What the simulations of a quick campaign were asked for: (seed, whether the box is to be relaxed)."""
    calls, real = [], CalibrationCampaign._simulation

    def simulation(self, compound, *, seed=None, start=True, **settings):
        calls.append((seed, start))
        return real(self, compound, seed=seed)
    monkeypatch.setattr(CalibrationCampaign, "_simulation", simulation)
    return calls


def test_every_task_and_every_claim_to_it_has_noise_of_its_own(quick, asked):
    def fails(task):
        raise ArithmeticError("a coordinate is no number")
    quick.estimate.what = fails
    for task in (0, 1):
        with pytest.raises(RuntimeError):
            quick.run(task, verbose=False)
    quick.run(0, verbose=False)                                      # (nothing: this host had its turn)
    with pytest.raises(RuntimeError):
        quick.run(0, retry=True, verbose=False)
    seeds = [seed for seed, _ in asked]
    assert len(seeds) == len(set(seeds)) == 3 and all(0 < seed < 2**31 for seed in seeds)
    assert seeds == [random.Random(f"7 task_{task:03d} {claim}").randrange(1, 2**31) for task, claim in ((0, "0001"), (1, "0001"), (0, "0002"))]


def test_the_box_is_relaxed_unless_there_is_a_window_to_go_on_from(quick, asked, monkeypatch):
    # A file that cannot be read is no window: with it the calculation would begin in the box as it was packed.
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


def test_the_time_is_that_of_the_file_system(tmp_path, monkeypatch):
    # The clock of a node can be wrong, and the signs of life in the folder are not dated by it.
    now = time.time()
    monkeypatch.setattr(claims.time, "time", lambda: 0.0)
    assert claims.clockOf(str(tmp_path)) == pytest.approx(now, abs=60.0)


def test_a_task_says_how_long_it_will_take(quick, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(campaigns.time, "monotonic", lambda: clock[0])
    claim = claims.Claim(quick._folder(quick.tasks[0]))
    progress = quick._telling(claim, 0.5, lambda done: (done - 10) * 0.5, "CUDA")
    read = lambda: json.load(open(os.path.join(claim.folder, "progress.json")))
    clock[0] += 3600.0
    progress(30, 110)                                                # 20 of its own in an hour: 240 ns a day, and 40 ns to go
    assert (read()["done"], read()["total"], read()["nsPerDay"], read()["hoursLeft"]) == (30, 110, pytest.approx(240.0), pytest.approx(4.0))
    clock[0] += 5.0
    progress(31, 110)
    assert read()["done"] == 30                                      # (not at every step)
    progress(110, 110)
    assert read()["done"] == 110 and read()["hoursLeft"] == 0.0
    status = quick.getStatus()[0]
    assert (status.state, status.progress, status.note) == ("running", 1.0, f"on {claims.whoAmI()['host']} with CUDA")


def test_the_speed_of_a_task_is_that_of_the_windows_of_this_process(quick, monkeypatch):
    # Two of the windows are from the process before.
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
    ns = perWindow * 2e-6                                            # (one window in a day)
    assert asked[0]["nsPerDay"] == pytest.approx(ns) and asked[0]["hoursLeft"] == pytest.approx(24.0 * (protocol.numWindows - 3)) and asked[0]["platform"] == "CPU"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_speed_of_a_titration_is_that_of_what_it_has_computed(titrating, monkeypatch):
    # Half of the sweeps run a switch, which is eight times as long as the dynamics between them. The first ones do not here: they are done in no time, and
    # the speed was told as if they had run their share.
    clock, told = [0.0], []
    monkeypatch.setattr(campaigns.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(campaigns, "_TELLING", 0.0)
    counts = types.SimpleNamespace(numSwitches=0)
    monkeypatch.setattr(CpHSimulation, "getTitrationStatistics", lambda self: counts)

    def titrate(self):
        switched = clock[0] >= 100.0
        counts.numSwitches += switched
        clock[0] += 10.0 + 40000.0 * switched                        # (5 steps, and 20 000: 2 steps a second)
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


def test_the_status_can_be_read_by_those_who_may_not_write(quick, monkeypatch):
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
    """A campaign that has its table, whose sweeps draw the states: of cysteine for a pKa of 8.4, of the acid for one of 4.1."""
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
def test_the_compounds_of_a_campaign_are_titrated_with_its_table(titrating, capsys):
    assert titrating.getValidation() == []
    titrating.printStatus()
    assert "titrated with the table" not in capsys.readouterr().out
    found = titrating.validate(**_CPU)
    table = titrating.getReferenceEnergies()
    assert [(one.compound, one.residue, one.referencePKa, one.pH) for one in found] == [("CYS", "CYS", 8.5, 8.5), ("ASP", "AS4", 4.0, 4.0)]
    for one, pKa in zip(found, (8.4, 4.1)):
        assert abs(one.pKa - pKa) < 5.0 * one.pKaSD and one.numSamples == 900          # (its box did not relax, so nothing is corrected)
        assert one.referenceEnergy == pytest.approx(table.getReferenceEnergy(one.residue))
    said = capsys.readouterr().out
    assert "titration 1: ASP (pH 4.00)" in said and re.search(r"^  AS4 +4\.00 ", said, re.M) and "not corrected for the box, because" in said
    assert repr(CalibrationCampaign(titrating.directory).getValidation()) == repr(found)       # (an offset that is not known is no number)
    titrating.printStatus()
    assert "titrated with the table: 2 of 2 compounds" in capsys.readouterr().out
    result = json.load(open(os.path.join(titrating._sites()["ASP", 0], "result.json")))
    assert result["nsPerDay"] == pytest.approx(86400.0 * 1000 * 5 * 2e-6 / result["seconds"])   # (its sweeps are none here, and run no switch)
    assert len(result["states"]) == 1000 and set(result["states"]) == {0, 1, 2, 3, 4} and not list((pathlib.Path(titrating.directory)).rglob("stretch_*"))
    before = [os.stat(os.path.join(folder, "result.json")).st_mtime_ns for folder in titrating._sites().values()]
    assert repr(titrating.validate(verbose=False, **_CPU)) == repr(found)                      # (nothing is done twice)
    assert before == [os.stat(os.path.join(folder, "result.json")).st_mtime_ns for folder in titrating._sites().values()]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_titration_that_was_stopped_is_gone_on_with_by_the_next_process(titrating, monkeypatch, capsys):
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
    assert titrating.validate("ASP", **_CPU) is None                 # (cysteine is not titrated yet)
    assert "1 of 2 titrations are done." in capsys.readouterr().out
    result = json.load(open(os.path.join(titrating._sites()["ASP", 0], "result.json")))
    assert (result["sweepsFromBefore"], len(result["states"]), len(sweeps)) == (300, 1000, 1050)
    assert [one.compound for one in titrating.getValidation()] == ["ASP"]


def test_what_a_campaign_cannot_titrate_is_refused_before_anything_is_done(titrating, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="1 of 1 tasks are not done"):
        _campaign(tmp_path / "d").validate(**_CPU)
    with pytest.raises(ValueError, match="The campaign has no compound LYS. It has CYS, ASP"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        titrating.validate("LYS", **_CPU)
    record = titrating._read("campaign.json")
    record["compounds"]["ASP"]["pKas"] = [None]
    writeWhole(titrating._path("campaign.json"), lambda file: json.dump(record, file))
    with pytest.raises(ValueError, match=r"ASP: there is no model pKa for it.*Give it with the settings of the campaign \(pKas="), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        titrating.validate(**_CPU)
    assert not os.path.exists(titrating._sites()["CYS", 0])


def test_a_pka_that_was_forgotten_is_taken_later(tmp_path, monkeypatch):
    # The free energies do not depend on it. It is missed when the campaign is made, and not when the free energies are there and the titrations begin.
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
    with pytest.warns(UserWarning, match=r'Protonica has no model pKa for XYZ, and none was given.*pKas=\{"XYZ": 4.5\}.*It can be given later as well') as caught:
        campaign = opened()
    assert [one.filename for one in caught if "model pKa" in str(one.message)] == [__file__] and campaign._record["compounds"]["XYZ"]["pKas"] == [None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                               # (it is told when the campaign is made, and not again)
        opened()
        # Channels of its protons would have tasks of their own, and nothing else may change with the pKa.
        for settings, said in (({"pKas": {"XYZ": {"HG": 4.5}}}, "XYZ is not set there"), ({"pKas": {"XYZ": 4.5}, "seed": 8}, "seed is 7 there"),
                               ({"pKas": {"XYZ": 4.5, "CYS": 8.0}}, "CYS is not set there")):
            with pytest.raises(ValueError, match=said):
                opened(**settings)
        assert CalibrationCampaign(tmp_path / "c")._record["settings"]["pKas"] == {}
        opened(pKas={"XYZ": 4.5})
        # A process that has opened it before asks again when its titrations begin.
        assert campaign._record["compounds"]["XYZ"]["pKas"] == [None]
        monkeypatch.setattr(CalibrationCampaign, "getReferenceEnergies", lambda self: None)
        monkeypatch.setattr(CalibrationCampaign, "_share", lambda self, jobs, *_: shared.extend(job.what for job in jobs))
        shared = []
        assert campaign.validate(verbose=False, **_CPU) is None and shared == ["CYS (pH 8.50)", "XYZ (pH 4.50)"]
        campaign = CalibrationCampaign(tmp_path / "c")
        assert campaign._record["settings"]["pKas"] == {"XYZ": 4.5} and campaign._halfPoint("XYZ", 0) == 4.5
        assert campaign._simulation("XYZ", start=False).getReferencePKas()["XYZ"] == {"default": 4.5}
        with pytest.raises(ValueError, match="XYZ is 4.5 there, and 5.0 here"):
            opened(pKas={"XYZ": 5.0})
        assert opened()._record["settings"]["pKas"] == {"XYZ": 4.5}  # (a job whose settings do not have it goes on)


def test_a_process_whose_titrations_fail_stops(titrating):
    def broken(residue):
        raise OSError("no such device")
    titrating.what = broken
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="Titration 1 failed, as the one before it. The traceback is in .*titration_01.0001"):
            titrating.validate(verbose=False, **_CPU)


# ---------------------------------------------------------------------------
# A calculation that is stopped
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
def test_an_estimate_that_was_stopped_goes_on_behind_its_last_window(tmp_path):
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
    assert np.array_equal(seen[0], ended)                            # from where the second window ended
    assert done[0][0] == 2 * 210 + 10 and done[-1] == (1050, 1050) and result.framesPerWindow == 100
    for k in (0, 1):
        assert np.array_equal(np.load(tmp_path / "w" / f"window_00{k}.npz")["energies"], first[k])
    # With all windows there it is the estimate alone. (One box is made larger here: the volumes are those of all windows.)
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
            (dict(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0)), (0, 1), protocol, r"states is \[1, 0\] there, and \[0, 1\] here"),
            (dict(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0)), (1, 0), CalibrationProtocol(
                numWindows=3, equilibrationSteps=2, productionSteps=16, sampleInterval=2, numBootstrap=0), "samples is 4 there, and 8 here")):
        with pytest.raises(ValueError, match="holds window files of another calculation .*" + said):
            chargingFreeEnergyMBAR(_toy_charge_sim(**make, r=0.4)[0], *states, other, directory=str(tmp_path))


def test_windows_are_those_of_a_box_and_of_the_states_of_the_other_sites(monkeypatch):
    # A box at constant volume has one free energy, and one of another size another. So has a site beside one that has lost its proton.
    class Asked(Exception):
        pass

    def asked(simulation, siteIndex=0):
        def read(self, settings):
            raise Asked(json.dumps(settings))
        monkeypatch.setattr(KeptPieces, "read", read)
        with pytest.raises(Asked) as found:
            chargingFreeEnergyMBAR(simulation, 1, 0, _TINY, siteIndex=siteIndex, directory="x")
        return json.loads(str(found.value))
    assert asked(_toy_charge_sim()[0])["volume"] is None             # (it has no box)
    for pressure in (None, 1.0):
        boxed = buildSolvatedModelCompound(app.PDBFile(discoverModelCompounds()["CYS"]), CpHForceField(*_FILES), padding=0.7, nonbondedCutoff=0.6, minimize=False,
                                           pressure=pressure, referenceEnergies=ReferenceEnergies(), platform=Platform.getPlatformByName("Reference"))
        volume = boxed.context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3)
        kept = types.SimpleNamespace(read=lambda settings: (_ for _ in ()).throw(Asked(json.dumps(settings))))
        with pytest.raises(Asked) as titration:                      # (and so is a titration)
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
    barostat.setFrequency(0)                                         # (as in a box that was pinned)
    assert windows.fixedVolumeOf(simulation) == pytest.approx(30.0)


def test_a_box_that_each_job_pins_for_itself_is_one_box(tmp_path):
    simulation = _toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0]
    KeptPieces(str(tmp_path)).read({"volume": 10.0})
    first = KeptPieces(str(tmp_path))
    first.read({"volume": 10.0, "RT": 2.0})
    first.write(0, simulation.context, energies=np.zeros(3))
    for volume in (10.0, 10.05, 9.95):
        assert len(KeptPieces(str(tmp_path)).read({"volume": volume, "RT": 2.0})) == 1
    for settings, said in (({"volume": 10.2, "RT": 2.0}, "volume is 10.0 there, and 10.2 here"), ({"volume": 9.8, "RT": 2.0}, "volume is 10.0"),
                           ({"volume": None, "RT": 2.0}, "volume is 10.0 there, and None here"), ({"volume": 10.0, "RT": 2.001}, "RT is 2.0 there"),
                           ({"RT": 2.0}, "volume is 10.0 there, and None here")):
        with pytest.raises(ValueError, match=said):
            KeptPieces(str(tmp_path)).read(settings)
    # One that was kept before a setting was written into it does not contradict it.
    assert len(KeptPieces(str(tmp_path)).read({"volume": 10.0, "RT": 2.0, "otherSites": [1]})) == 1


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_window_that_cannot_be_read_is_sampled_again(tmp_path):
    protocol = CalibrationProtocol(numWindows=4, equilibrationSteps=2, productionSteps=8, sampleInterval=2, numBootstrap=0)
    run = lambda progress=None: chargingFreeEnergyMBAR(_toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0], 1, 0, protocol,
                                                       directory=KeptPieces(str(tmp_path / "own"), [str(tmp_path / "earlier")]), progress=progress)
    run()
    os.rename(tmp_path / "own", tmp_path / "earlier")
    content = (tmp_path / "earlier" / "window_002.npz").read_bytes()
    at = content.index(b"positions.npy") + 200                       # (in the numbers behind the head of the array)
    for damaged in (b"", content[:len(content) // 2], content[:at] + bytes([content[at] ^ 1]) + content[at + 1:]):
        # (a node that died, a disk that was full, a bit that turned)
        (tmp_path / "earlier" / "window_002.npz").write_bytes(damaged)
        done = []
        run(lambda steps, total: done.append(steps))
        assert done[0] == 2 * 10 + 2 and sorted(os.listdir(tmp_path / "own")) == ["window_002.npz", "window_003.npz"]
        assert (tmp_path / "earlier" / "window_002.npz").read_bytes() == damaged       # (nothing of another's is touched)
        for name in os.listdir(tmp_path / "own"):
            os.remove(tmp_path / "own" / name)


def test_a_window_that_came_apart_is_not_kept(tmp_path, monkeypatch):
    protocol = CalibrationProtocol(numWindows=4, equilibrationSteps=2, productionSteps=8, sampleInterval=2, numBootstrap=0)
    simulation = _toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0]

    def explodes(done, total):
        if done == 12:                                               # (in the second window)
            simulation.context.setPositions([[math.nan] * 3] * simulation.system.getNumParticles())
    with pytest.raises(mm.OpenMMException, match="NaN"):
        chargingFreeEnergyMBAR(simulation, 1, 0, protocol, directory=str(tmp_path), progress=explodes)
    assert os.listdir(tmp_path) == ["window_000.npz"]
    # (An energy that is NaN is none that OpenMM looks at.)
    simulation = _toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0]
    monkeypatch.setattr(simulation, "_RT", lambda: math.nan * u.kilojoule_per_mole)
    with pytest.raises(mm.OpenMMException, match="Energy is NaN in the window at lambda = 0"):
        chargingFreeEnergyMBAR(simulation, 1, 0, protocol)


def test_a_piece_says_where_it_ended(tmp_path):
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


def test_a_window_that_ends_nowhere_is_not_kept(tmp_path):
    # (With mbarStride the last samples of a window are not looked at.)
    simulation = _toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0]
    simulation.context.setPositions([[math.nan] * 3] * simulation.system.getNumParticles())
    with pytest.raises(mm.OpenMMException, match="NaN"):
        KeptPieces(str(tmp_path / "w")).write(0, simulation.context, energies=np.zeros((1, 3)))
    assert os.listdir(tmp_path / "w") == []


def test_a_slow_calculation_says_every_minute_that_it_goes_on(monkeypatch):
    # The 25th part of a window is hours on a slow machine: whoever waits for a sign of life would think it dead.
    now = [0.0]
    monkeypatch.setattr("protonica.calibration._charging.time.monotonic", lambda: now.__setitem__(0, now[0] + 25.0) or now[0])
    protocol, told = CalibrationProtocol(numWindows=2, equilibrationSteps=1, productionSteps=100, sampleInterval=1, numBootstrap=0), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chargingFreeEnergyMBAR(_toy_charge_sim((0.3, 0.3), (0.0, 0.0), r=0.4)[0], 1, 0, protocol, progress=lambda done, total: told.append(done))
    assert told == sorted(told) and told[-1] == 202 and len(told) > 60


def test_a_file_is_there_when_it_is_whole_and_the_first_one_stays(tmp_path):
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
# The command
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


def test_a_job_that_is_ended_gives_its_task_back_and_the_next_goes_on_with_it(tmp_path):
    # As a scheduler ends it: SIGTERM. The next job finds the task free at once, and goes on behind the windows that are there.
    settings = tmp_path / "small.toml"
    settings.write_text(_SETTINGS)
    environment = {**os.environ, "OPENMM_CPU_THREADS": "1"}
    process = subprocess.Popen(_command(settings, "--platform", "CPU"), env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    first = tmp_path / "small" / "task_000" / "0001"
    limit = time.monotonic() + 90.0
    while not (first / "window_001.npz").exists() and process.poll() is None and time.monotonic() < limit:
        time.sleep(0.02)
    process.send_signal(signal.SIGTERM)
    said, _ = process.communicate(timeout=60)
    assert process.returncode == 143 and (first / "left.json").exists(), said
    there = len(list(first.glob("window_*.npz")))
    begin = time.monotonic()
    second = subprocess.run(_command(settings, "--platform", "CPU", "--output", tmp_path / "table.json"), env=environment, capture_output=True, text=True, timeout=120)
    assert second.returncode == 0 and "All tasks are done" in second.stdout, second.stdout + second.stderr
    result = json.loads((tmp_path / "small" / "task_000" / "result.json").read_text())
    assert result["windowsFromBefore"] == there >= 2 and time.monotonic() - begin < 90.0
    assert not list((tmp_path / "small").rglob("window_*"))          # (the samples go when the result is there)
    assert ReferenceEnergies.load(tmp_path / "table.json").getReferenceEnergy("CYS") == pytest.approx(result["deltaG"])
    assert "CYS " in second.stdout and f"{result['deltaG']:.2f} ± {result['std']:.2f} kJ/mol" in second.stdout


def test_the_command_says_what_there_is_to_do_and_how_far_it_is(tmp_path, capsys):
    settings = tmp_path / "small.toml"
    settings.write_text(_SETTINGS)
    before = signal.getsignal(signal.SIGTERM)
    assert campaigns.main([str(settings), "--status"]) == 1 and "small yet. --plan makes it, and so does a run." in capsys.readouterr().err
    assert not (tmp_path / "small").exists()
    assert campaigns.main([str(settings), "--plan"]) == 0
    planned = capsys.readouterr().out
    assert "small: 1 tasks of 0.004848 ns" in planned and "0  CYS (CYS, state 0 to 1)" in planned and "A task is 6 windows of 0.0008 ns" in planned
    assert campaigns.main([str(settings), "--status"]) == 0 and "1 waiting" in capsys.readouterr().out
    assert campaigns.main([str(tmp_path / "small"), "--status"]) == 0 and "1 waiting" in capsys.readouterr().out     # (by its directory)
    assert campaigns.main([str(settings), "--task", "3"]) == 1 and "--task 3: the tasks are 0 to 0." in capsys.readouterr().err
    settings.write_text(_SETTINGS.replace("seed = 3", "seed = 4"))
    assert campaigns.main([str(settings), "--status"]) == 1 and "seed is 3 there, and 4 here" in capsys.readouterr().err
    assert signal.getsignal(signal.SIGTERM) is before


def test_the_plan_and_the_status_say_what_the_campaign_is_made_with(tmp_path, capsys):
    settings = tmp_path / "small.toml"
    settings.write_text(_SETTINGS.replace("seed = 3", "seed = 3\ntemperature = 310.0"))
    assert campaigns.main([str(settings), "--plan"]) == 0
    planned = capsys.readouterr().out
    assert re.search(r"small: 1 tasks of 0.004848 ns, 0.004848 ns in all ━━━\n  310 K, 1 bar, no salt, tip3p, boxes of \d\d\d atoms\n", planned)
    assert [campaigns._long(ns) for ns in (0.004848, 24.48, 999.9, 1000.4, 69629.0)] == ["0.004848 ns", "24.48 ns", "999.9 ns", "1,000 ns", "69,629 ns"]
    assert "How long it takes is said here as soon as a task has begun." in planned
    campaign = CalibrationCampaign(tmp_path / "small")
    with open(os.path.join(claims.Claim(campaign._folder(campaign.tasks[0])).folder, "progress.json"), "w") as file:
        json.dump({"done": 1, "total": 2, "nsPerDay": 0.004848, "hoursLeft": 12.0, "platform": "CUDA"}, file)
    campaigns.main([str(settings), "--plan"])
    assert "it takes 1 day" in capsys.readouterr().out.replace("24 h", "1 day")
    campaigns.main([str(settings), "--status"])
    said = capsys.readouterr().out
    assert "\n  310 K, 1 bar, no salt, tip3p, boxes of " in said and " with CUDA" in said
    record = campaign._record
    record["settings"].update(pressure=None, ionicStrength=0.15)
    record["compounds"]["CYS"].update(water=None)
    record["compounds"]["other"] = {"atoms": 12345, "water": "opc"}
    assert re.fullmatch(r"310 K, the boxes as they were packed, 0.15 mol/L of salt, a water of your own and opc, boxes of \d\d\d to 12,345 atoms", campaign._conditions())


@pytest.mark.parametrize("setting, said", [
    ("temperature = 25", "temperature = 25: a number without a unit is in K here, and this can hardly be meant. Is it in degrees Celsius"),
    ("pressure = 101325.0", "pressure = 101325: .* is in bar here.* Is it in Pa"), ("ionicStrength = 150", "ionicStrength = 150: .* is in mol/L here.* Is it in mmol/L"),
    ("[solvation]\npadding = 12", "padding = 12: .* is in nm here.* Is it in angstrom"), ("[solvation]\ntimestep = 2", "timestep = 2: .* is in ps here.* Is it in fs"),
    ("[solvation]\nnonbondedCutoff = 9", "nonbondedCutoff = 9: .* is in nm here")])
def test_a_number_that_can_hardly_be_meant_is_refused(tmp_path, capsys, monkeypatch, setting, said):
    monkeypatch.setattr(campaigns, "_solvatedCompound", lambda *_, **__: pytest.fail("a box of any size is built"))
    (tmp_path / "s.toml").write_text('forcefieldFiles = ["amber10-constph.xml", "tip3p.xml"]\nstructures = ["CYS"]\n' + setting + "\n")
    assert campaigns.main([str(tmp_path / "s.toml"), "--plan"]) == 1
    assert re.search(f"error: {said}", capsys.readouterr().err) and not (tmp_path / "s").exists()


def test_a_number_with_its_unit_is_meant(monkeypatch):
    import protonica.calibration._compounds as compounds
    from protonica.calibration._compounds import _checkNumbers
    monkeypatch.setattr(compounds, "_solvatedCompound", lambda *_, **__: pytest.fail("a box is built, and sampled for hours"))
    _checkNumbers(temperature=25.0 * u.kelvin, padding=12.0 * u.nanometer, pressure=None, timestep=0.004, waterModel="opc", minimize=True, ionicStrength=0)
    for name, value in (("temperature", 199.0), ("temperature", 801), ("pressure", -1.0), ("ionicStrength", 10.5), ("padding", -0.1)):
        with pytest.raises(ValueError, match=f"{name} = "):
            _checkNumbers(**{name: value})
    with pytest.raises(ValueError, match="temperature = 25"):
        calibrateReferenceEnergies({"CYS": discoverModelCompounds()["CYS"]}, _FILES, temperature=25)


def test_a_window_without_a_sample_is_refused(tmp_path):
    empty = CalibrationProtocol(productionSteps=100)
    for ask in (lambda: _campaign(tmp_path / "c", protocol=empty), lambda: calibrateReferenceEnergies({}, _FILES, protocol=empty)):
        with pytest.raises(ValueError, match=r"A window of 100 steps \(productionSteps\) has no sample in it, with one in every 500 \(sampleInterval\)"):
            ask()
    assert not (tmp_path / "c").exists() and _protocolOf(CalibrationProtocol(productionSteps=500)).numSamples == 1


def test_a_person_who_stops_the_command_is_told_that_nothing_is_lost(tmp_path, monkeypatch, capsys):
    (tmp_path / "small.toml").write_text(_SETTINGS)
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        assert campaigns.main([str(tmp_path / "small.toml")]) == 130
    except KeyboardInterrupt:                                        # (it would end the tests)
        pytest.fail("a traceback")
    assert capsys.readouterr().err == "\nstopped. The task is given back, and the next start goes on behind its last finished window.\n"


def test_a_process_says_where_it_computes(tmp_path, capsys, monkeypatch):
    campaign = _campaign(tmp_path / "c")
    monkeypatch.setattr(campaign, "_share", lambda *_: None)
    campaign.run(platform=_CPU["platform"])
    assert "0 of 1 tasks are done. This process computes with CPU.\n" in capsys.readouterr().out
    monkeypatch.setattr(campaigns, "inMixedPrecision", lambda platform, properties: (_CPU["platform"] if platform is None else platform, {}))
    campaign.run()
    assert "computes with CPU. (No GPU works here. A platform that is named, as with --platform CUDA, has to.)" in capsys.readouterr().out
    gpu = types.SimpleNamespace(getName=lambda: "CUDA")
    monkeypatch.setattr(campaigns, "inMixedPrecision", lambda platform, properties: (gpu, {}))
    campaign.run()
    assert "This process computes with CUDA.\n" in capsys.readouterr().out


def test_a_job_that_is_told_twice_to_end_gives_its_task_back_all_the_same(tmp_path, monkeypatch):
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


@pytest.mark.parametrize("error", [RuntimeError("Task 1 failed, as the one before it."), mm.OpenMMException("no device")])
def test_a_broken_gpu_does_not_end_the_processes_beside_it(tmp_path, monkeypatch, capsys, error):
    # mpirun ends all that it has started when one of them ends with an error.
    for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE", "SLURM_NTASKS"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "small.toml").write_text(_SETTINGS)

    def run(self, task=None, **settings):
        raise error
    monkeypatch.setattr(CalibrationCampaign, "run", run)
    assert campaigns.main([str(tmp_path / "small.toml")]) == 1 and capsys.readouterr().err == f"error: {error}\n"
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    assert campaigns.main([str(tmp_path / "small.toml")]) == 0 and capsys.readouterr().err == f"error: {error}\n"


def test_a_script_is_told_of_tasks_that_have_failed(tmp_path, monkeypatch):
    for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE", "SLURM_NTASKS"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "small.toml").write_text(_SETTINGS)
    asked = []
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: asked.append(settings["retry"]))
    assert campaigns.main([str(tmp_path / "small.toml")]) == 0       # (others still work on them)
    claim = claims.Claim(str(tmp_path / "small" / "task_000"))
    writeWhole(os.path.join(claim.folder, "failed.json"), lambda file: file.write('{"host": "node1", "error": "NaN"}'))
    assert campaigns.main([str(tmp_path / "small.toml"), "--retry"]) == 1 and asked == [False, True]
    monkeypatch.setenv("SLURM_NTASKS", "2")
    assert campaigns.main([str(tmp_path / "small.toml")]) == 0       # (it would end the others)


def test_a_table_that_is_not_made_yet_is_not_written(tmp_path, monkeypatch, capsys):
    (tmp_path / "small.toml").write_text(_SETTINGS)
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: None)
    assert campaigns.main([str(tmp_path / "small.toml"), "--output", str(tmp_path / "t.json")]) == 0
    assert "t.json is not written: the table is made when all tasks are done" in capsys.readouterr().out and not (tmp_path / "t.json").exists()


def test_the_compounds_are_titrated_by_the_same_command(tmp_path, monkeypatch, capsys):
    (tmp_path / "small.toml").write_text(_SETTINGS)
    asked = []
    monkeypatch.setattr(CalibrationCampaign, "validate", lambda self, compound=None, **settings: asked.append(settings))
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: None)
    assert campaigns.main([str(tmp_path / "small.toml"), "--validate"]) == 0 and asked == []
    assert "titrated when all tasks are done: start this again then" in capsys.readouterr().out
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: ReferenceEnergies())
    assert campaigns.main([str(tmp_path / "small.toml")]) == 0 and asked == []
    monkeypatch.setattr(CalibrationCampaign, "_printTasks", lambda self, file: asked.append("tasks"))
    monkeypatch.setattr(CalibrationCampaign, "_printTitrations", lambda self, file: asked.append("titrations"))
    assert campaigns.main([str(tmp_path / "small.toml"), "--validate", "--retry", "--platform", "CPU"]) == 0
    assert asked.pop() == "tasks"                                    # (the titrations are told of by validate() itself)
    assert [(one["retry"], one["platform"].getName()) for one in asked] == [(True, "CPU")]


def test_the_example_of_the_command_is_a_file_of_settings(tmp_path, capsys):
    assert campaigns.main(["--example"]) == 0
    text = capsys.readouterr().out
    path = tmp_path / "example.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="there is no .*my_ff.xml. Paths begin at the file of settings"):
        campaigns._settingsFrom(str(path))                           # (the force field is the one thing that nobody can give an example of)
    (tmp_path / "my_ff.xml").write_text("<ForceField/>")
    settings = campaigns._settingsFrom(str(path))
    assert settings["directory"] == str(tmp_path / "my_calibration") and settings["protocol"] == "production" and len(settings["structures"]) == 6
    # What it has in comments are settings as well.
    lines = text.splitlines()
    hidden = "\n".join(line[2:] for line in lines if line.startswith("# ") and ("=" in line or line.startswith("# [")))
    shown = "\n".join(line for line in lines if not line.startswith(("structures", "protocol")))
    whole = tomllib.loads(shown + "\n" + hidden)
    path.write_text(text.replace('\nprotocol = "production"', "\n# the other").replace("\n# protocol = {", "\nprotocol = {"))
    assert campaigns._settingsFrom(str(path))["protocol"] == CalibrationProtocol.preset("production", numWindows=32)
    assert set(whole["structures"]) == {"XYZ", "TAIL"} and whole["pKas"] == {"XYZ": 4.5} and set(whole["solvation"]) <= set(campaigns._SOLVATION)


def test_the_settings_are_read_as_their_file_means_them(tmp_path, monkeypatch):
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
    # (Those of OpenMM have folders in their names, and one that lies in the working directory by chance is not meant.)
    (tmp_path / "elsewhere" / "tip3p.xml").write_text("<ForceField/>")
    path.write_text('forcefieldFiles = ["ff19SB-constph.xml", "amber19/opc.xml", "tip3p.xml"]\nstructures = "CYS"\n')
    theirs = campaigns._settingsFrom(str(path))["forcefieldFiles"]
    assert theirs[:2] == ["ff19SB-constph.xml", "amber19/opc.xml"] and os.path.join("openmm", "app", "data") in theirs[2]
    for name in ("here.xml", "sub/none.xml"):                        # (one that is in the working directory, one that is nowhere)
        path.write_text(f'forcefieldFiles = ["{name}"]\nstructures = ["CYS"]\n')
        with pytest.raises(ValueError, match=f"there is no .*{name}. Paths begin at the file of settings"):
            campaigns._settingsFrom(str(path))
    for text, said in ((head + 'structures = ["CYS"]\ntemprature = 300.0\n', "there is no setting temprature"), (head, "s.toml does not say structures"),
                       ("structures = [\n", "s.toml is no file of settings"),
                       (head + 'structures = ["CYS"]\n[protocol]\nwindows = 3\n', r"\[protocol\] has no windows. It holds preset and")):
        path.write_text(text)
        with pytest.raises(ValueError, match=said):
            campaigns._settingsFrom(str(path))


@pytest.mark.parametrize("environment, device", [({}, "0"), ({"SLURM_LOCALID": "2"}, "2"), ({"OMPI_COMM_WORLD_LOCAL_RANK": "5"}, "1")])
def test_the_gpus_of_a_node_are_shared_out(monkeypatch, tmp_path, environment, device):
    for name in ("OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID", "MPI_LOCALRANKID", "PMI_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    (tmp_path / "small.toml").write_text(_SETTINGS)
    asked, gpu = [], object()
    monkeypatch.setattr(CalibrationCampaign, "run", lambda self, task=None, **settings: asked.append((settings["platform"], settings["platformProperties"])))
    monkeypatch.setattr(campaigns, "_gpuPlatform", lambda: gpu)
    assert campaigns.main([str(tmp_path / "small.toml"), "--gpus-per-node", "4"]) == 0 and asked == [(gpu, {"DeviceIndex": device})]


def test_a_gpu_is_chosen_on_the_fastest_platform_that_has_several(monkeypatch, tmp_path, capsys):
    # OpenMM has properties for a platform that is named only, so the command has to name one.
    platforms = [types.SimpleNamespace(getPropertyNames=lambda names=names: names, getSpeed=lambda speed=speed: speed, name=name)
                 for name, names, speed in (("CPU", ("Threads",), 10), ("OpenCL", ("DeviceIndex",), 50), ("CUDA", ("DeviceIndex",), 100))]
    monkeypatch.setattr(campaigns.mm.Platform, "getNumPlatforms", lambda: len(platforms))
    monkeypatch.setattr(campaigns.mm.Platform, "getPlatform", platforms.__getitem__)
    assert campaigns._gpuPlatform().name == "CUDA"
    del platforms[1:]
    (tmp_path / "small.toml").write_text(_SETTINGS)
    assert campaigns.main([str(tmp_path / "small.toml"), "--gpus-per-node", "4"]) == 1
    assert "error: --gpus-per-node: this OpenMM has no platform for a GPU here" in capsys.readouterr().err
    assert not (tmp_path / "small" / "task_000").exists()

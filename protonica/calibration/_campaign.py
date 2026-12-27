"""
A calibration as independent tasks in a directory, for as many jobs as there are GPUs: :class:`CalibrationCampaign`, and the command
``protonica calibrate``.
"""
import argparse
import contextlib
import dataclasses
import functools
import hashlib
import json
import math
import os
import platform as machine
import random
import shutil
import signal
import sys
import time
import tomllib
import warnings
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import openmm as mm
from openmm import app
from openmm import unit as u

from .._platforms import inMixedPrecision
from .._quantities import inUnit
from ..cphforcefield import CpHForceField, _dataDirectories
from ..integrator import WATER_RESIDUE_NAMES
from ..moves import _macrostate_groups
from ..referenceenergies import ReferenceEnergies, _watersOf, forceFieldOf, waterModelOf
from . import _claims as claims
from ._channels import _channelKeys, _checkKeys, carboxylateSymmetryReport, channelEdges, combineChannel, titratableProtonName
from ._charging import CalibrationProtocol, _protocolOf, chargingFreeEnergyMBAR
from ._compounds import (_TERMINAL_COMPOUNDS, _checkedPKas, _checkNumbers, _setPKas, _simulationOf, _solvatedCompound, _structureFromDict, _structureIn,
                         _structureToDict, discoverModelCompounds)
from ._estimators import _LOW_OVERLAP, MbarChargingResult
from ._tables import _atOneDensity, _modelLabel, _tellLabel
from ._validation import _PIECE, ChannelCalibration, ChannelValidation, _halfPoint, _judged, _printValidation, _titrate
from ._windows import KeptPieces, fingerprintOf, writeWhole

if TYPE_CHECKING:  # avoid a runtime import cycle; only for type hints
    from ..cphsimulation import CpHSimulation

# What solvation= of a campaign may hold, with the unit in which a number is meant.
_SOLVATION = {
    "waterModel": None, "padding": "nanometer", "nonbondedCutoff": "nanometer", "positiveIon": None, "negativeIon": None,
    "rigidWater": None, "friction": "picosecond**-1", "timestep": "picosecond", "minimize": None, "minimizeIterations": None,
    "barostatInterval": None, "equilibrationSteps": None,
}

#: The steps at constant pressure before the first window, unless solvation= says otherwise: 100 ps at 2 fs.
_EQUILIBRATION = 50_000

#: The part of a titration that is left out at its start.
_BURNIN = 0.1

#: How far a task is is written down every so many seconds.
_TELLING = 10.0


@dataclasses.dataclass(frozen=True)
class CalibrationTask:
    """
    One of the free energies that make a campaign: that of a deprotonation from one state of a compound to another.

    Attributes
    ----------
    index : int
        Its number in the campaign, from 0.
    compound : str
        The compound, as ``structures`` names it.
    siteIndex : int
        The titration site in the compound.
    residue, channel : str
        The entry of the table that the result is a part of, as in ``table.getReferenceEnergy(residue, proton=channel)``.
    protonatedState, deprotonatedState : int
        The two protonation states of the site.
    side : str
        ``"protonated"`` or ``"deprotonated"``: the form that has the several states, if the channel has more than one task (a
        carboxylic acid holds its proton in four places).
    """

    index: int
    compound: str
    siteIndex: int
    residue: str
    channel: str
    protonatedState: int
    deprotonatedState: int
    side: str = "protonated"

    def __str__(self) -> str:
        channel = "" if self.channel == "default" else f":{self.channel}"
        return f"{self.compound} ({self.residue}{channel}, state {self.protonatedState} to {self.deprotonatedState})"


@dataclasses.dataclass(frozen=True)
class CalibrationTaskStatus:
    """
    How far a task of a campaign is.

    Attributes
    ----------
    task : CalibrationTask
        The task.
    state : str
        ``"done"``, ``"running"``, ``"waiting"`` or ``"failed"`` (twice, and given up).
    progress : float
        The part of its steps that is done, from 0 to 1.
    nsPerDay, hoursLeft : float
        The speed of the process that works on it, and the time that it needs at that speed; ``nan`` if it is not running.
    deltaG, std, overlapMin : float
        The result of a task that is done: the free energy and its standard error in kJ/mol, and the smallest overlap of two
        neighboring windows.
    note : str
        Who works on it, or what went wrong.
    """

    task: CalibrationTask
    state: str
    progress: float = 0.0
    nsPerDay: float = math.nan
    hoursLeft: float = math.nan
    deltaG: float = math.nan
    std: float = math.nan
    overlapMin: float = math.nan
    note: str = ""


@dataclasses.dataclass(frozen=True)
class _Job:
    """A piece of work that one process at a time does, in a folder: what does it, and what there is to say of its result."""

    folder: str
    name: str
    what: str
    work: Callable[[claims.Claim], Dict[str, Any]]
    told: Callable[[Dict[str, Any]], str]


class CalibrationCampaign:
    """
    A calibration of reference energies that many jobs share, and that goes on where they stopped.

    It gives the same table as :func:`calibrateReferenceEnergies`, from tasks in a directory: one for each pair of
    protonation states whose free energy the table needs. Every process that calls :meth:`run` takes one unfinished task after
    the other, so there can be as many of them as there are GPUs, started together or one by one, on any node that sees the
    directory. A task that was stopped goes on behind its last finished lambda window.

    The first one makes the campaign: the compounds are solvated, and what cannot be calibrated is refused. The
    directory holds the settings, the boxes and copies of the files, so that a later change of yours to them does not reach the campaign. Opened
    again, it needs its directory alone::

        campaign = CalibrationCampaign(
            "my_calibration", ["CYS", "HIS"], ["my_ff.xml", "tip3p.xml"],
            protocol="production", forcefield="my_ff")
        campaign.run()                              # in as many jobs as you like

        table = CalibrationCampaign("my_calibration").getReferenceEnergies()

    :meth:`validate` titrates the compounds with that table, in the same way. ``protonica calibrate settings.toml`` does all this from a file of
    settings.

    Parameters
    ----------
    directory : str
        The directory of the campaign. With this alone, the campaign that is there is opened. With the settings as well, it is made if
        it is not there, and otherwise has to be the one with these settings.
    structures : dict or sequence of str, optional
        The compounds, ``{name: path}``. In place of a path, a mapping ``{"file": path, "residues": [...], "termini": True}`` says
        which residues titrate, by their ids (all that can, if it is left out), and whether the free ends of the chain
        do. A sequence of names stands for compounds that Protonica has: those of
        :func:`discoverModelCompounds`, with the ends of a chain (``"NTERM"``).
    forcefieldFiles : sequence of str, optional
        The constant-pH force field and the files of the water and the ions, as :class:`~protonica.cphforcefield.CpHForceField` takes them.
    protocol : CalibrationProtocol or str, optional
        The schedule, or the name of a :meth:`~CalibrationProtocol.preset`. The default is ``"standard"``.
    neutralize, temperature, pressure, ionicStrength, forcefield, waterModel, model
        As for :func:`calibrateReferenceEnergies`.
    solvation : dict, optional
        Settings of :func:`buildSolvatedModelCompound` for the box and its dynamics: ``waterModel``, ``padding``,
        ``nonbondedCutoff``, ``positiveIon``, ``negativeIon``, ``rigidWater``, ``friction``, ``timestep``, ``minimize``,
        ``minimizeIterations``, ``barostatInterval``, ``equilibrationSteps`` (50 000 steps if it is left out).
    pKas : dict, optional
        As for :func:`calibrateReferenceEnergies`.
    hydrogenDefinitions : sequence of str, optional
        Files with the hydrogens of residues that OpenMM does not know, as ``openmm.app.Modeller.loadHydrogenDefinitions`` takes
        them.
    seed : int, optional
        What the random numbers of every task follow from. Left out, one is drawn and kept.

    Attributes
    ----------
    directory : str
        The directory of the campaign.
    tasks : tuple of CalibrationTask
        The tasks.
    protocol : CalibrationProtocol
        The schedule.

    Raises
    ------
    FileNotFoundError
        If there is no campaign in the directory, and no ``structures`` to make one.
    ValueError
        If the campaign that is there has other settings, or was made from files with another content; if two compounds
        have a site of one key, of which a table can hold one value.
    TypeError
        If ``solvation`` holds something that a campaign cannot keep or does not need, or settings are given without
        ``structures`` and ``forcefieldFiles``.
    """

    def __init__(self, directory: Union[str, os.PathLike], structures: Union[None, Mapping[str, Any], Sequence[str]] = None,
                 forcefieldFiles: Optional[Sequence[str]] = None, *, protocol: Union[None, str, CalibrationProtocol] = None,
                 neutralize: bool = False, temperature: Any = 298.15 * u.kelvin, pressure: Any = 1.0 * u.bar,
                 ionicStrength: Any = 0.0 * u.molar, solvation: Optional[Mapping[str, Any]] = None,
                 pKas: Optional[Mapping[str, Any]] = None, hydrogenDefinitions: Sequence[str] = (),
                 forcefield: Optional[str] = None, waterModel: Optional[str] = None, model: Optional[str] = None,
                 seed: Optional[int] = None) -> None:
        self.directory = os.fspath(directory)
        self._root = os.path.abspath(self.directory)             # (the working directory may change)
        there = self._read("campaign.json")
        if structures is None:
            settings = dict(protocol=protocol, neutralize=neutralize, temperature=temperature, pressure=pressure, ionicStrength=ionicStrength,
                            solvation=solvation, pKas=pKas, hydrogenDefinitions=hydrogenDefinitions, forcefield=forcefield, waterModel=waterModel,
                            model=model, seed=seed)
            given = [name for name, default in CalibrationCampaign.__init__.__kwdefaults__.items() if settings[name] is not default]
            if forcefieldFiles is not None or given:
                raise TypeError(f"{', '.join(['forcefieldFiles'] * (forcefieldFiles is not None) + given)} without structures: a campaign is "
                                f"opened by its directory alone, and made with structures and forcefieldFiles.")
            if there is None:
                raise FileNotFoundError(f"There is no campaign in {self.directory}. Give the structures and the force field files to "
                                        f"make one.")
        else:
            if not forcefieldFiles:
                raise TypeError("A campaign needs its force field: forcefieldFiles=[\"my_ff.xml\", \"tip3p.xml\"].")
            protocol = _protocolOf(protocol)
            _checkNumbers(temperature=temperature, pressure=pressure, ionicStrength=ionicStrength)
            _checkNumbers(**(solvation or {}))
            if not isinstance(neutralize, bool):
                raise TypeError(f"neutralize is True or False, not {neutralize!r}.")
            forcefieldFiles, hydrogenDefinitions = ([own] if isinstance(own, (str, os.PathLike)) else list(own)
                                                    for own in (forcefieldFiles, hydrogenDefinitions))
            if there is not None:
                gone = [os.fspath(path) for path in _ownFiles(structures, forcefieldFiles, hydrogenDefinitions) if not os.path.exists(path)]
                if gone:
                    raise FileNotFoundError(f"There is no {', '.join(gone)} any more. The campaign in {self.directory} has copies of its files, and "
                                            f"goes on with them if it is opened by its directory alone.")
            settings, files = _settingsOf(
                structures, forcefieldFiles, hydrogenDefinitions, protocol=dataclasses.asdict(protocol), neutralize=neutralize,
                temperature=inUnit(temperature, "kelvin", "temperature"), pressure=inUnit(pressure, "bar", "pressure", optional=True),
                ionicStrength=inUnit(ionicStrength, "molar", "ionicStrength"), solvation=_plainSolvation(solvation or {}),
                pKas={residue: dict(own) if isinstance(own, Mapping) else float(own) for residue, own in _checkedPKas(pKas).items()},
                forcefield=forcefield, waterModel=waterModel, model=model, seed=seed)
            if there is None:
                self._make(settings, files)
                there = self._read("campaign.json")
            else:
                there = self._withPKas(there, settings)
                settings["pKas"] = {**there["settings"]["pKas"], **settings["pKas"]}         # (one that is there and not given here stays)
            different = _differences(there["settings"], settings)
            if different:
                raise ValueError(f"The campaign in {self.directory} was made with other settings: {'; '.join(different)}. Give this one "
                                 f"a directory of its own. Opened by its directory alone, the campaign goes on with what it was made with.")
        self._record: Dict[str, Any] = there
        self.protocol = CalibrationProtocol(**there["settings"]["protocol"])
        self.tasks: Tuple[CalibrationTask, ...] = tuple(CalibrationTask(**task) for task in there["tasks"])

    def __repr__(self) -> str:
        return f"<CalibrationCampaign in {self.directory}: {len(self.tasks) - len(self._missing())} of {len(self.tasks)} tasks done>"

    # ------------------------------------------------------------------
    # The directory
    # ------------------------------------------------------------------

    def _path(self, *parts: str) -> str:
        return os.path.join(self._root, *parts)

    def _folder(self, task: CalibrationTask) -> str:
        return self._path(f"task_{task.index:03d}")

    def _read(self, *parts: str) -> Optional[Dict[str, Any]]:
        try:
            with open(self._path(*parts), encoding="utf-8") as file:
                return json.load(file)
        except FileNotFoundError:
            return None

    def _make(self, settings: Dict[str, Any], files: Dict[str, str]) -> None:
        """Solvate the compounds and find the tasks. Of several processes that do this at once, the first is right."""
        if not settings["structures"]:
            raise ValueError("A campaign needs a compound: structures= is empty.")
        if os.path.isdir(self._root) and any(name.startswith("task_") for name in os.listdir(self._root)):
            if self._read("campaign.json") is not None:              # (made, and begun with, since it was looked for)
                return
            raise ValueError(f"{self.directory} has the tasks of a campaign whose campaign.json is gone. Give this one a directory of its own.")
        made = f"made-{os.getpid()}-{os.urandom(4).hex()}"
        os.makedirs(self._path(made))
        try:
            elsewhere = {}
            for name, path in files.items():
                with open(path, "rb") as file:
                    includes = b"<Include" in file.read()
                if includes:                                         # (what it includes is found from where it is)
                    elsewhere[name] = os.path.abspath(path)
                else:
                    shutil.copyfile(path, self._path(made, name))
            record: Dict[str, Any] = {
                "campaign": 1, "settings": settings, "files": made, "elsewhere": elsewhere,
                "seed": random.SystemRandom().randrange(1, 2**31) if settings["seed"] is None else settings["seed"],
                "made": claims.whoAmI(), "versions": _versions()}
            self._record = record
            tasks: List[CalibrationTask] = []
            compounds: Dict[str, Any] = {}
            owner: Dict[str, str] = {}                               # the compound of each key of the table
            labels = {keyword: settings[keyword] for keyword in ("forcefield", "waterModel")}
            answers: Dict[str, List[Optional[str]]] = {keyword: [] for keyword in labels}
            model = _modelLabel(settings["model"], settings["neutralize"], stacklevel=4)
            forcefield = self._forceField()
            for index, (name, structure) in enumerate(settings["structures"].items()):
                source = _structureIn(self._file(structure["file"]))
                own, number = settings["solvation"], source.topology.getNumResidues()
                residues = _residuesOf(name, source.topology, structure["residues"], number)
                try:
                    modeller = _solvatedCompound(
                        source, forcefield, residues=residues, termini=structure["termini"],
                        neutralize=settings["neutralize"], ionicStrength=settings["ionicStrength"],
                        **{key: own[key] for key in ("waterModel", "padding", "positiveIon", "negativeIon") if key in own})
                except ValueError as error:                          # (a residue without a template, nothing that titrates)
                    raise ValueError(f"{name}: {error}") from error
                compounds[name] = {"file": f"compound_{index:02d}.json", "residues": number}
                writeWhole(self._path(made, compounds[name]["file"]),
                           lambda file: json.dump(_structureToDict(modeller.topology, modeller.positions), file))
                record["compounds"] = compounds
                simulation = self._simulation(name, forcefield=forcefield, platform=mm.Platform.getPlatformByName("Reference"),
                                              start=False)
                waters = len(_watersOf(simulation.topology))
                compounds[name].update(fingerprint=fingerprintOf(simulation), waters=waters, atoms=simulation.system.getNumParticles())
                for keyword, (answer, words) in (("forcefield", forceFieldOf(simulation.titrationSites)),
                                                 ("waterModel", waterModelOf(simulation.topology, simulation.system))):
                    _tellLabel(keyword, labels[keyword], answers[keyword], name, answer, words, stacklevel=4)
                    answers[keyword].append(answer)
                compounds[name]["water"] = answers["waterModel"][-1]
                for siteIndex, site in enumerate(simulation.titrationSites):
                    if site.referenceKey in owner:
                        raise ValueError(
                            f"{name}: its site goes by {site.referenceKey}, as one of {owner[site.referenceKey]} does, and a table holds "
                            f"one value for it. Calibrate the two in campaigns of their own.")
                    owner[site.referenceKey] = name
                    compounds[name].setdefault("keys", []).append(site.referenceKey)
                    compounds[name].setdefault("pKas", []).append(simulation.getReferencePKas().get(site.referenceKey))
                    channelsHere = _channelKeys(simulation, site)
                    _checkKeys(site, channelsHere)
                    for channel in channelsHere:
                        edges, side = channelEdges(site, channel)
                        tasks += [CalibrationTask(len(tasks) + k, name, siteIndex, site.referenceKey, channel, *edge, side)
                                  for k, edge in enumerate(edges)]
            unknown = [site for own in compounds.values() for site, pKas in zip(own["keys"], own["pKas"]) if pKas is None]
            if unknown:
                warnings.warn(f"Protonica has no model pKa for {', '.join(unknown)}, and none was given. The free energies do not need one, but the titration "
                              f"that validates them does: pKas={{\"{unknown[0]}\": 4.5}}, or [pKas] in a file of settings. It can be given later as well. (Not one for each "
                              f"proton, as histidine has: these make tasks of their own, and have to be given now.)",
                              UserWarning, stacklevel=3)
            strange = [residue for residue in settings["pKas"] if residue not in owner]
            if strange:
                raise ValueError(f"pKas= names {', '.join(strange)}, and the sites of the structures go by {', '.join(owner)}.")
            for keyword, said in answers.items():
                if labels[keyword] is None and len(set(said)) == 1:
                    labels[keyword] = said[0]
            record.update(tasks=[dataclasses.asdict(task) for task in tasks], labels={**labels, "model": model})
            writeWhole(self._path("campaign.json"), lambda file: json.dump(record, file, indent=1), replace=False)
        finally:
            # Not if the campaign was made with them: an interruption can come when its file is there already.
            if (self._read("campaign.json") or {}).get("files") != made:
                shutil.rmtree(self._path(made), ignore_errors=True)

    def _withPKas(self, there: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
        """
        The record of the campaign, with the model pKa that were given to sites that it was made without. No free energy depends on them, so they can come
        later. (Not those that make channels of a residue's protons: these have tasks of their own.)
        """
        own = there["settings"]["pKas"]
        added = {residue: pKa for residue, pKa in settings["pKas"].items() if residue not in own}
        sites = {task["residue"]: (task["compound"], task["siteIndex"]) for task in there["tasks"] if task["channel"] == "default"}
        for residue, pKa in added.items():
            compound, siteIndex = sites.get(residue, (None, None))
            if compound is None or isinstance(pKa, dict) or there["compounds"][compound]["pKas"][siteIndex] is not None:
                return there
        if added and not _differences({**there["settings"], "pKas": {**own, **added}}, settings):
            there["settings"]["pKas"] = {**own, **added}
            for residue, pKa in added.items():
                compound, siteIndex = sites[residue]
                there["compounds"][compound]["pKas"][siteIndex] = {"default": pKa}
            writeWhole(self._path("campaign.json"), lambda file: json.dump(there, file, indent=1))
        return there

    def _conditions(self) -> str:
        """The conditions and the boxes in a line, by which a number in the wrong unit is seen."""
        settings, compounds = self._record["settings"], self._record["compounds"].values()
        atoms, waters = sorted(own["atoms"] for own in compounds), sorted({own["water"] or "a water of your own" for own in compounds})
        return (f"{settings['temperature']:g} K, " + ("the boxes as they were packed, " if settings["pressure"] is None else f"{settings['pressure']:g} bar, ")
                + (f"{settings['ionicStrength']:g} mol/L of salt, " if settings["ionicStrength"] else "no salt, ") + f"{' and '.join(waters)}, boxes of "
                + " to ".join(f"{number:,}" for number in dict.fromkeys((atoms[0], atoms[-1]))) + " atoms")

    def _file(self, name: str) -> str:
        """A file that the campaign was made from: its copy, or the one of OpenMM or Protonica by its name."""
        copy = self._path(self._record["files"], name)
        return copy if os.path.exists(copy) else self._record["elsewhere"].get(name, name)

    def _forceField(self) -> CpHForceField:
        for entry in self._record["settings"]["hydrogenDefinitions"]:
            app.Modeller.loadHydrogenDefinitions(self._file(entry["file"]))
        first, *others = [self._file(entry["file"]) for entry in self._record["settings"]["forcefieldFiles"]]
        forcefield = CpHForceField(first)
        for name in others:
            forcefield.loadFile(name)
        return forcefield

    def _residues(self, compound: str, topology: Any) -> Any:
        """Which residues of a compound titrate, as ``addTitratableHydrogens`` takes them. Water and ions come after its own, and have ids as well."""
        return _residuesOf(compound, topology, self._record["settings"]["structures"][compound]["residues"],
                           self._record["compounds"][compound]["residues"])

    def _simulation(self, compound: str, *, forcefield: Optional[CpHForceField] = None, platform: Any = None,
                    platformProperties: Any = None, seed: Optional[int] = None, start: bool = True,
                    referenceEnergies: Optional[ReferenceEnergies] = None) -> "CpHSimulation":
        """The simulation of a compound in the box that the campaign has for it, relaxed if it is to ``start``. (Without a table: it is not for titrating.)"""
        settings, forcefield = self._record["settings"], forcefield or self._forceField()
        structure, own = settings["structures"][compound], settings["solvation"]
        modeller = _structureFromDict(self._read(self._record["files"], self._record["compounds"][compound]["file"]))
        # (every atom is there: this finds the sites)
        modeller.addTitratableHydrogens(forcefield, residues=self._residues(compound, modeller.topology), termini=structure["termini"], pH=None)
        simulation = _simulationOf(
            modeller, forcefield, temperature=settings["temperature"] * u.kelvin, pressure=settings["pressure"],
            referenceEnergies=referenceEnergies or ReferenceEnergies(), platform=platform, platformProperties=platformProperties, seed=seed,
            minimize=start and own.get("minimize", True), equilibrationSteps=own["equilibrationSteps"] if start else 0,
            **{key: own[key] for key in ("nonbondedCutoff", "rigidWater", "friction", "timestep", "minimizeIterations",
                                         "barostatInterval") if key in own})
        _setPKas(simulation, settings["pKas"])
        return simulation

    # ------------------------------------------------------------------
    # The work
    # ------------------------------------------------------------------

    def run(self, task: Union[None, int, CalibrationTask] = None, *, platform: Any = None,
            platformProperties: Optional[Mapping[str, str]] = None, retry: bool = False, keepSamples: bool = False,
            verbose: bool = True) -> Optional[ReferenceEnergies]:
        """
        Work on the tasks, one after the other, until none is left that no other process works on.

        Call it in as many processes as there are GPUs. A process that finds every unfinished task taken waits until each of
        those that have them has given a sign of life. One that has given none for ten minutes has lost its task.

        Parameters
        ----------
        task : CalibrationTask or int, optional
            Work on this task alone.
        platform : openmm.Platform, optional
            Where to compute; OpenMM's choice if it is left out.
        platformProperties : dict, optional
            The properties of the platform, as ``{"DeviceIndex": "1"}`` on a node with several GPUs. On a GPU the precision is
            mixed unless they name another.
        retry : bool, default=False
            Take tasks that failed as well. (One that failed is tried once more on another node, and then given up.)
        keepSamples : bool, default=False
            Keep the energies of every sample, some 500 MB for a task of the production schedule. They are removed otherwise when
            the task is done.
        verbose : bool, default=True
            Print what is done.

        Returns
        -------
        ReferenceEnergies or None
            The table (:meth:`getReferenceEnergies`), if every task of the campaign is done. It is also written to
            ``reference_energies.json`` in the directory. ``None`` while others still work, or a task has failed.

        Raises
        ------
        RuntimeError
            If two tasks failed one after the other in this process: the fault is then likely its node's. Each failure is written
            down beside its task with the traceback, and :meth:`printStatus` names them.
        openmm.OpenMMException
            If the platform does not work here. No task is taken then.
        ValueError
            If the System of a compound is not the one that the campaign was made with (another version of OpenMM or
            Protonica, or of one of their files).
        """
        say = print if verbose else (lambda *_arguments, **_settings: None)
        mine = self.tasks if task is None else (self.tasks[task] if isinstance(task, int) else task,)
        # A platform that does not work, on this node or with these properties, is no failure of a task: it is found before one is taken.
        named, (platform, platformProperties) = platform is not None, inMixedPrecision(platform, platformProperties)
        say(f"{self.directory}: {len(self.tasks) - len(self._missing())} of {len(self.tasks)} tasks are done. {_toldOfPlatform(platform, named)}", flush=True)
        self._share([_Job(self._folder(own), f"task {own.index}", str(own), functools.partial(self._work, own, platform, platformProperties), _toldOfTask)
                     for own in mine], retry, task is not None, keepSamples, say)
        missing = self._missing()
        if missing:
            say(f"{len(self.tasks) - len(missing)} of {len(self.tasks)} tasks are done"
                + (", and there is none left for this process." if task is None else ".")
                + _toldOfFailures({str(own.index): self._folder(own) for own in missing}), flush=True)
            return None
        table = self.getReferenceEnergies()
        writeWhole(self._path("reference_energies.json"), table.save)
        say(f"All tasks are done. The table is {self._path('reference_energies.json')}", flush=True)
        return table

    def validate(self, compound: Optional[str] = None, *, platform: Any = None, platformProperties: Optional[Mapping[str, str]] = None,
                 retry: bool = False, verbose: bool = True) -> Optional[List[ChannelValidation]]:
        """
        Titrate the compounds with the table of the campaign: each has to come out at its own model pKa.

        This is :func:`validateReferenceEnergies` in the boxes of the campaign, as tasks that many processes share like those of
        :meth:`run`, one for each compound. A task that was stopped goes on behind its last finished hundred sweeps. The schedule is that of the
        campaign (``validationIterations`` sweeps, ``validationMDSteps`` steps before each), and a tenth of each run is left out at its start.

        Parameters
        ----------
        compound : str, optional
            Titrate this compound alone.
        platform, platformProperties, retry, verbose
            As for :meth:`run`.

        Returns
        -------
        list of ChannelValidation or None
            One for each channel (:meth:`getValidation`), if every compound has been titrated. ``None`` while others still work.

        Raises
        ------
        ValueError
            If a task of the calibration is not done, or a compound has no model pKa.
        RuntimeError
            As from :meth:`run`.
        """
        self._record = self._read("campaign.json") or self._record       # (a pKa may have been added since it was opened)
        say, table = print if verbose else (lambda *_arguments, **_settings: None), self.getReferenceEnergies()
        sites = self._sites()
        if compound is not None and compound not in self._record["compounds"]:
            raise ValueError(f"The campaign has no compound {compound}. It has {', '.join(self._record['compounds'])}.")
        for name, siteIndex in sites:
            if self._record["compounds"][name]["pKas"][siteIndex] is None:
                raise ValueError(f"{name}: there is no model pKa for it, so nobody knows at which pH half of it is protonated. Give it with the settings of the "
                                 f"campaign (pKas=, or [pKas] in their file). The free energies stay as they are.")
        named, (platform, platformProperties) = platform is not None, inMixedPrecision(platform, platformProperties)
        done = sum(os.path.exists(os.path.join(folder, "result.json")) for folder in sites.values())
        say(f"{self.directory}: {done} of {len(sites)} titrations are done. {_toldOfPlatform(platform, named)}", flush=True)
        self._share([_Job(folder, f"titration {index}", f"{name} (pH {self._halfPoint(name, siteIndex):.2f})",
                          functools.partial(self._validated, name, siteIndex, table, platform, platformProperties), _toldOfTitration)
                     for index, ((name, siteIndex), folder) in enumerate(sites.items()) if compound in (None, name)],
                    retry, compound is not None, False, say)
        missing = {str(index): folder for index, folder in enumerate(sites.values()) if not os.path.exists(os.path.join(folder, "result.json"))}
        if missing:
            say(f"{len(sites) - len(missing)} of {len(sites)} titrations are done." + _toldOfFailures(missing), flush=True)
            return None
        found = self.getValidation()
        if verbose:
            print()
            _printValidation(found)
        return found

    def _sites(self) -> Dict[Tuple[str, int], str]:
        """The titration sites, by compound and index, each with the folder of its titration."""
        return {site: self._path(f"titration_{index:02d}")
                for index, site in enumerate(dict.fromkeys((task.compound, task.siteIndex) for task in self.tasks))}

    def _halfPoint(self, compound: str, siteIndex: int) -> float:
        return _halfPoint(self._record["compounds"][compound]["pKas"][siteIndex])

    def _missing(self) -> List[CalibrationTask]:
        """The tasks that have no result."""
        return [task for task in self.tasks if not os.path.exists(os.path.join(self._folder(task), "result.json"))]

    def _share(self, jobs: Sequence[_Job], retry: bool, alone: bool, keepPieces: bool, say: Callable[..., None]) -> None:
        """Do the jobs that no other process does, one after the other. If this one is asked for ``alone``, its failure is raised."""
        if retry:
            for job in jobs:
                claims.putAsideFailuresOf(job.folder)
        failures, waited = 0, False
        signs: Dict[str, Tuple[float, float]] = {}                   # claim -> its sign when it was first seen, and when that was
        while True:
            claim, job, others = self._take(jobs, signs)
            if claim is None or job is None:
                if not others:
                    return
                if not waited:
                    say(f"[{time.strftime('%H:%M')}] every task is taken: waiting for a sign of life from those who have them", flush=True)
                waited = True
                time.sleep(min(claims.BEAT, claims.SILENT / 4.0))
                continue
            say(f"[{time.strftime('%H:%M')}] {job.name}: {job.what}", flush=True)
            signs.clear()                                            # (what was seen before hours of work says nothing after them)
            try:
                with claim:
                    result = job.work(claim)
                    writeWhole(os.path.join(job.folder, "result.json"), lambda file: json.dump(result, file, indent=1), replace=False)
                say(f"[{time.strftime('%H:%M')}]   {job.told(result)}"
                    + (f", {result['nsPerDay']:.0f} ns/day" if math.isfinite(result["nsPerDay"]) else ""), flush=True)
                failures = 0
                if not keepPieces:
                    with contextlib.suppress(OSError):
                        for folder in (claim.folder, *claim.earlier):
                            for name in os.listdir(folder):
                                if name.endswith(".npz"):
                                    os.remove(os.path.join(folder, name))
            except claims.TakenOver:
                say(f"[{time.strftime('%H:%M')}]   another process has taken it over: this one had given no sign of life for "
                    f"{claims.SILENT / 60.0:.0f} minutes", flush=True)
            except _AnotherSystem:                                   # (before the next, which takes in all the others)
                raise
            except Exception as error:
                failures += 1
                say(f"[{time.strftime('%H:%M')}]   failed: {type(error).__name__}: {error}", flush=True)
                if failures == 2 or alone:
                    raise RuntimeError(f"{job.name.capitalize()} failed" + (", as the one before it." if failures == 2 else ".")
                                       + f" The traceback is in {claim.folder}.") from error

    def _take(self, jobs: Sequence[_Job], signs: Dict[str, Tuple[float, float]]) -> Tuple[Optional[claims.Claim], Optional[_Job], bool]:
        """A claim to a job that is free, or ``None``, and whether it is worth to look again: a process that has one may be dead."""
        clock, waiting = claims.clockOf(self._root), False
        for job in jobs:
            folder = job.folder
            if os.path.exists(os.path.join(folder, "result.json")):
                continue
            there = claims.claimsOf(folder)
            last = there[-1] if there else None
            state = "left" if last is None else claims.stateOf(last, clock)
            if state == "alive":
                sign = claims.lastSignOf(last)
                first = signs.setdefault(last, (sign, time.monotonic()))
                if sign == first[0]:                                 # it has given none since this process looks
                    if time.monotonic() - first[1] <= claims.SILENT:
                        waiting = True
                        continue
                else:
                    continue
            failed = claims.failuresOf(folder)
            if len(failed) > 1 or any(one["host"] == claims.whoAmI()["host"] for one in failed):
                continue
            try:
                claim = claims.Claim(folder, last)
            except FileExistsError:                                  # another process was faster
                waiting = True
                continue
            if not os.path.exists(os.path.join(folder, "result.json")):
                return claim, job, True
            with claim:                                              # (it was finished since it was looked for: given back)
                pass
        return None, None, waiting

    def _begun(self, compound: str, claim: claims.Claim, kind: str, platform: Any, platformProperties: Any,
               referenceEnergies: Optional[ReferenceEnergies] = None) -> Tuple["CpHSimulation", KeptPieces, int, int]:
        """The simulation for a claim to a task of a compound, the finished pieces of the claims before it, how many these are, and its seed."""
        pieces = KeptPieces(claim.folder, claim.earlier, kind)
        begin = pieces.count()
        # Each claim has noise of its own: with that of the one before it, a task that came apart would come apart again.
        seed = random.Random(f"{self._record['seed']} {os.path.basename(claim.task)} {os.path.basename(claim.folder)}").randrange(1, 2**31)
        simulation = self._simulation(compound, platform=platform, platformProperties=platformProperties, seed=seed, start=begin == 0,
                                      **({} if referenceEnergies is None else {"referenceEnergies": referenceEnergies}))
        if fingerprintOf(simulation) != self._record["compounds"][compound]["fingerprint"]:
            made, here = _said(self._record["versions"]), _said(_versions())
            raise _AnotherSystem(
                f"The System of {compound} is not the one that this campaign was made with. " + (
                    f"It was made with {made}, and this is {here}." if made != here else
                    "The versions are the same, so a file has another content that the campaign has no copy of: one that a force field file includes, "
                    "or one of OpenMM's or Protonica's."))
        return simulation, pieces, begin, seed

    @staticmethod
    def _telling(claim: claims.Claim, ns: float, computed: Callable[[int], float], platform: str) -> Callable[[int, int], None]:
        """
        What a calculation calls as it gets on: with what is done and all there is to do, in units of some ``ns`` nanoseconds. ``computed(done)`` are the
        nanoseconds that this process has behind it by then.
        """
        began, written = time.monotonic(), -math.inf

        def progress(done: int, total: int) -> None:
            nonlocal written
            now = time.monotonic()
            with contextlib.suppress(OSError):                       # (a file system that is away or full for a moment costs no window)
                claim.progressed()
                if now - written < _TELLING and done < total:
                    return
                written = now
                speed = computed(done) / max(now - began, 1e-9) * 86400.0
                writeWhole(os.path.join(claim.folder, "progress.json"), lambda file: json.dump(
                    {"done": done, "total": total, "nsPerDay": speed, "hoursLeft": (total - done) * ns / speed * 24.0 if speed > 0.0 else None,
                     "platform": platform}, file))
        return progress

    def _work(self, task: CalibrationTask, platform: Any, platformProperties: Any, claim: claims.Claim) -> Dict[str, Any]:
        """The free energy of a task, from the windows that are there and those that are not."""
        simulation, windows, begin, seed = self._begun(task.compound, claim, "window", platform, platformProperties)
        ns = simulation.integrator.getStepSize().value_in_unit(u.nanosecond)
        perWindow = self.protocol.equilibrationSteps + self.protocol.numSamples * self.protocol.sampleInterval
        began = time.monotonic()
        result = chargingFreeEnergyMBAR(simulation, task.protonatedState, task.deprotonatedState, self.protocol, siteIndex=task.siteIndex,
                                        directory=windows, progress=self._telling(claim, ns, lambda done: (done - begin * perWindow) * ns,
                                                                                  simulation.context.getPlatform().getName()))
        site = simulation.titrationSites[task.siteIndex]
        state = task.protonatedState if task.side == "protonated" else task.deprotonatedState
        return {
            **dataclasses.asdict(task), **{key: float(value) for key, value in dataclasses.asdict(result).items()},
            "proton": titratableProtonName(site.protonationStates[state], [atom.name for atom in simulation.topology.atoms()],
                                           set(site.getTitratableHydrogens())),
            "windowsFromBefore": begin,
            **_doneHere(simulation, (self.protocol.numWindows - begin) * perWindow * ns, time.monotonic() - began, seed),
        }

    def _validated(self, compound: str, siteIndex: int, table: ReferenceEnergies, platform: Any, platformProperties: Any,
                   claim: claims.Claim) -> Dict[str, Any]:
        """What the titration of a site says of its channels, from the stretches that are there and those that are not."""
        simulation, stretches, begin, seed = self._begun(compound, claim, "stretch", platform, platformProperties, table)
        # (A move proposes every form of its site alike, that which the site has among them, and this one needs no switch.)
        switch, step = simulation.engine.perturbationSteps * simulation.engine.propagationSteps, simulation.integrator.getStepSize().value_in_unit(u.nanosecond)
        ns = step * (self.protocol.validationMDSteps + switch * sum(1.0 - 1.0 / len(_macrostate_groups(site)) for site in simulation.titrationSites))
        began, before = time.monotonic(), min(begin * _PIECE, self.protocol.validationIterations)

        def computed(done: int) -> float:
            return step * ((done - before) * self.protocol.validationMDSteps + switch * simulation.getTitrationStatistics().numSwitches)
        states, volumes = _titrate(simulation, self._halfPoint(compound, siteIndex), self.protocol, stretches,
                                   self._telling(claim, ns, computed, simulation.context.getPlatform().getName()))
        return {
            "compound": compound, "siteIndex": siteIndex,
            "channels": [dataclasses.asdict(one) for one in _judged(simulation, compound, siteIndex, states, volumes, _BURNIN)],
            "states": states[:, siteIndex].tolist(), "volumeMean": float(np.mean(volumes)), "sweepsFromBefore": before,
            **_doneHere(simulation, computed(len(states)), time.monotonic() - began, seed),
        }

    # ------------------------------------------------------------------
    # What came of it
    # ------------------------------------------------------------------

    def getStatus(self) -> List[CalibrationTaskStatus]:
        """How far each task is. It changes nothing, so it can be asked for at any time and from anywhere."""
        clock, found = claims.clockOf(self._root), []
        for task in self.tasks:
            result = self._read(self._folder(task), "result.json")
            if result is None:
                state, part, nsPerDay, hoursLeft, note = self._progress(self._folder(task), clock)
                found.append(CalibrationTaskStatus(task, state, part, nsPerDay, hoursLeft, note=note))
            else:
                found.append(CalibrationTaskStatus(task, "done", 1.0, result["nsPerDay"], math.nan, result["deltaG"], result["std"],
                                                   result["overlapMin"]))
        return found

    def _progress(self, folder: str, clock: float) -> Tuple[str, float, float, float, str]:
        """Of a task without a result: its state, the part that is done, the speed (ns/day), the hours to go, and a note."""
        there, failed = claims.claimsOf(folder), claims.failuresOf(folder)
        read = [self._read(claim, "progress.json") for claim in reversed(there)]
        last: Dict[str, Any] = next((one for one in read if one is not None), {"done": 0, "total": 1})
        if there and claims.stateOf(there[-1], clock) == "alive":
            owner, own = self._read(there[-1], "owner.json") or {}, read[0] or {}
            return ("running", last["done"] / last["total"], own.get("nsPerDay", math.nan), own.get("hoursLeft") or math.nan,
                    f"on {owner.get('host', '?')}" + (f" with {own['platform']}" if own.get("platform") else "") + (f", job {owner['job']}" if owner.get("job") else ""))
        return ("failed" if len(failed) > 1 else "waiting", last["done"] / last["total"], math.nan, math.nan,
                failed[-1]["error"].splitlines()[0] if failed else "")

    def getValidation(self) -> List[ChannelValidation]:
        """What the titrations that are done (:meth:`validate`) say of the reference energies, one for each channel."""
        results = [self._read(folder, "result.json") for folder in self._sites().values()]
        return [ChannelValidation(**one) for result in results if result is not None for one in result["channels"]]

    def printStatus(self, file: Any = None) -> None:
        """Print how far each task is, and what the results that are there amount to."""
        self._printTasks(file or sys.stdout)
        self._printTitrations(file or sys.stdout)

    def _printTasks(self, file: Any) -> None:
        found = self.getStatus()
        counts = {state: sum(one.state == state for one in found) for state in ("done", "running", "waiting", "failed")}
        print(f"\n━━━ {self.directory}: " + ", ".join(f"{count} {state}" for state, count in counts.items() if count) + " ━━━", file=file)
        print(f"  {self._conditions()}", file=file)
        width = max(len(str(one.task)) for one in found)
        for one in found:
            what = f"{one.deltaG:9.2f} ± {one.std:.2f} kJ/mol   overlap {one.overlapMin:.2f}" + (
                "  too little: take more windows" if one.overlapMin < _LOW_OVERLAP else "") if one.state == "done" else \
                _toldOfProgress(one.progress, one.nsPerDay, one.hoursLeft, one.note)
            print(f"  {one.task.index:3d}  {str(one.task):<{width}}  {one.state:<8}{what}", file=file)
        if any(one.note for one in found if one.state in ("waiting", "failed")):
            print("\n  A task that failed is tried once more, on another node. run(retry=True), or --retry, takes it up on this one and after two failures. The\n"
                  "  tracebacks are in the folders of the tasks.", file=file)

    def _printTitrations(self, file: Any) -> None:
        sites, width = self._sites(), max(len(str(task)) for task in self.tasks)
        begun = {index: (site[0], folder) for index, (site, folder) in enumerate(sites.items()) if os.path.isdir(folder)}
        if begun:
            validation, clock = self.getValidation(), claims.clockOf(self._root)
            print(f"\n━━━ titrated with the table: {len({one.compound for one in validation})} of {len({name for name, _ in sites})} compounds ━━━", file=file)
            if validation:
                _printValidation(validation, file)
            for index, (name, folder) in begun.items():
                if not os.path.exists(os.path.join(folder, "result.json")):
                    state, *progress = self._progress(folder, clock)
                    print(f"  {index:3d}  {name:<{width}}  {state:<8}{_toldOfProgress(*progress)}", file=file)

    def getReferenceEnergies(self) -> ReferenceEnergies:
        """
        The table of the campaign, from the results of all its tasks.

        The states of one form are combined as :func:`combineChannel` does it. Each compound's box holds a little more or less water
        than the others', which the free energies depend on (:func:`boxOffset`), so each is given for the water density that the
        table names, the mean of all. The schedule, the versions and every single result, as it was measured, are in the table's file, in
        the ``"calibration"`` record of its metadata (``table.asDict()["metadata"]``).

        Raises
        ------
        ValueError
            If a task is not done. A form of which a state is missing would have a wrong free energy with a small error.

        Warns
        -----
        UserWarning
            If two neighboring windows of a task hardly overlap, or the two oxygens of a carboxylic acid, which are equal, gave
            different results: more sampling is needed.
        """
        settings, results, missing = self._record["settings"], [], []
        for task in self.tasks:
            result = self._read(self._folder(task), "result.json")
            (missing if result is None else results).append(task if result is None else (task, result))
        if missing:
            raise ValueError(f"{len(missing)} of {len(self.tasks)} tasks are not done: " + ", ".join(f"{task.index} ({task})" for task in missing)
                             + ". A table without them would have wrong values, and nothing to tell them by.")
        groups: Dict[Tuple[str, str], List[Tuple[CalibrationTask, Dict[str, Any]]]] = {}
        for task, result in results:
            groups.setdefault((task.residue, task.channel), []).append((task, result))
        channels: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for key, own in groups.items():
            first = own[0][0]
            deltaG, std, weights = combineChannel([result["deltaG"] for _, result in own], [result["std"] for _, result in own],
                                                  settings["temperature"], first.side)
            density = self._record["compounds"][first.compound]["waters"] / float(np.mean([result["volumeMean"] for _, result in own]))
            report = carboxylateSymmetryReport([
                (task.protonatedState, MbarChargingResult(result["deltaG"], result["std"], result["overlapMin"], result["nEffMin"], 0, 0, 0.0),
                 result["proton"]) for task, result in own]) if first.side == "protonated" else None
            channels[key] = {"deltaG": deltaG, "std": std, "waterDensity": density, "weights": [float(weight) for weight in weights],
                             "tasks": [task.index for task, _ in own], "symmetry": report}
            low = [task.index for task, result in own if result["overlapMin"] < _LOW_OVERLAP]
            if low:
                warnings.warn(f"{first.residue}:{first.channel}: two neighboring windows of task {', '.join(map(str, low))} hardly overlap, "
                              f"so its free energy is not to be trusted. Take more windows.", UserWarning, stacklevel=2)
            if report is not None and not report["consistent"]:
                warnings.warn(f"{first.residue}:{first.channel}: the two oxygens of the acid are equal and gave different free energies "
                              f"(\"symmetry\" in the table's calibration record). Sample longer.", UserWarning, stacklevel=2)
        density, shifts = _atOneDensity([
            (found["waterDensity"], self._record["compounds"][groups[key][0][0].compound]["water"]) for key, found in channels.items()
        ], relaxed=settings["pressure"] is not None)
        energies: Dict[str, Dict[str, float]] = {}
        calibrations: Dict[str, Dict[str, ChannelCalibration]] = {}
        for ((residue, channel), found), shift in zip(channels.items(), shifts):
            found["broughtToDensity"] = shift
            energies.setdefault(residue, {})[channel] = found["deltaG"] + shift
            calibrations.setdefault(residue, {})[channel] = ChannelCalibration(found["deltaG"] + shift, found["std"])
        labels = self._record["labels"]
        table = ReferenceEnergies(
            energies, forcefield=labels["forcefield"], waterModel=labels["waterModel"], model=labels["model"],
            temperature=settings["temperature"], ionicStrength=settings["ionicStrength"], waterDensity=density,
            metadata={"calibration": {
                "software": "protonica.calibration.CalibrationCampaign", "settings": settings, "made": self._record["made"],
                "versions": self._record["versions"], "seed": self._record["seed"],
                "channels": {f"{residue}:{channel}": _finite(found) for (residue, channel), found in channels.items()},
                "tasks": [_finite(result) for _, result in results]}})
        table._calibrations = calibrations
        return table


class _AnotherSystem(claims.NotItsFault, ValueError):
    """What stops the whole campaign, not a task of it."""


# ---------------------------------------------------------------------------
# The settings
# ---------------------------------------------------------------------------

def _plainSolvation(solvation: Mapping[str, Any]) -> Dict[str, Any]:
    """The settings of the boxes as numbers and words. What a campaign cannot keep is refused."""
    unknown = [name for name in solvation if name not in _SOLVATION]
    if unknown:
        raise TypeError(f"solvation= of a campaign has no place for {', '.join(unknown)}. It holds {', '.join(_SOLVATION)}. The platform is an "
                        f"argument of run(), the conditions are arguments of the campaign, and it is always for the NCMC engine.")
    plain = {name: value if _SOLVATION[name] is None else inUnit(value, _SOLVATION[name], name) for name, value in solvation.items()}
    return {"equilibrationSteps": _EQUILIBRATION, **json.loads(json.dumps(plain))}


def _settingsOf(structures: Union[Mapping[str, Any], Sequence[str]], forcefieldFiles: Sequence[str], hydrogenDefinitions: Sequence[str],
                **settings: Any) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """The settings of a campaign in terms that JSON has, and the files to copy, by the names of the copies."""
    bundled = discoverModelCompounds(termini=True)
    if isinstance(structures, str) or not isinstance(structures, Mapping):
        names = [structures] if isinstance(structures, str) else list(structures)
        unknown = [name for name in names if name not in bundled]
        if unknown:
            raise ValueError(f"Protonica has no compound {', '.join(map(str, unknown))}. It has {', '.join(bundled)}. A structure of your own is "
                             f"given with its name: {{\"XYZ\": \"ACE-XYZ-NME.pdb\"}}.")
        structures = {name: bundled[name] for name in names}
    files: Dict[str, str] = {}

    def entry(path: Any) -> Dict[str, Any]:
        """A file by its name and content. The user's own are among ``files``; OpenMM and Protonica know theirs by the name."""
        given = os.fspath(path)
        theirs = given.endswith(".xml") and not os.path.exists(given)
        with open(CpHForceField._resolveXmlPath(given) if theirs else given, "rb") as file:
            content = file.read()
        name = given if theirs else os.path.basename(given)
        if not theirs:
            if files.get(name, given) != given:                      # (two files of one name, in two places)
                name = f"{len(files)}_{name}"
            files[name] = given
        return {"file": name, "sha256": hashlib.sha256(content).hexdigest()}

    compounds = {}
    for name, structure in structures.items():
        own = dict(structure) if isinstance(structure, Mapping) else {"file": structure}
        strange = set(own) - {"file", "residues", "termini"}
        if strange or "file" not in own:
            raise ValueError(f"structures[{name!r}] is a path, or has \"file\" and, where it is needed, \"residues\" and \"termini\""
                             + (f", and not {', '.join(sorted(strange))}." if strange else "."))
        residues = own.get("residues")
        compounds[str(name)] = {**entry(own["file"]), "residues": None if residues is None else [str(one) for one in residues],
                                "termini": bool(own.get("termini", os.path.basename(os.fspath(own["file"])) in _TERMINAL_COMPOUNDS.values()))}
    return {"structures": compounds, "forcefieldFiles": [entry(path) for path in forcefieldFiles],
            "hydrogenDefinitions": [entry(path) for path in hydrogenDefinitions], **json.loads(json.dumps(settings))}, files


def _theirs(name: str) -> Optional[str]:
    """The path of a file that OpenMM or Protonica has by this name (``"amber19/opc.xml"``), or ``None``."""
    return next((path for path in (os.path.join(directory, name) for directory in _dataDirectories()) if os.path.isfile(path)), None)


def _ownFiles(structures: Any, forcefieldFiles: Sequence[Any], hydrogenDefinitions: Sequence[Any]) -> List[Any]:
    """The files that were given, but for those that OpenMM or Protonica has by their names."""
    paths = [own["file"] if isinstance(own, Mapping) and "file" in own else own for own in structures.values()] if isinstance(structures, Mapping) else []
    return [path for path in (*paths, *(name for name in (*forcefieldFiles, *hydrogenDefinitions) if _theirs(os.fspath(name)) is None))
            if isinstance(path, (str, os.PathLike))]


def _differences(there: Mapping[str, Any], here: Mapping[str, Any]) -> List[str]:
    """What the settings of a campaign and those that were given do not have in common, for a person."""
    found = []
    for key in here:
        if there.get(key) == here[key] or (key == "seed" and here[key] is None):
            continue
        if isinstance(here[key], dict) and isinstance(there.get(key), dict):
            for name in sorted({*here[key], *there[key]}, key=str):
                one, other = there[key].get(name), here[key].get(name)
                if one == other:
                    continue
                if isinstance(one, dict) and isinstance(other, dict) and one.get("file") == other.get("file"):
                    found += [f"{key}: {name} is another file" if part == "sha256" else
                              f"{key}: {part} of {name} is {_short(one.get(part))} there, and {_short(other.get(part))} here"
                              for part in other if one.get(part) != other[part]]
                else:
                    found.append(f"{key}: {name} is {_short(one)} there, and {_short(other)} here")
        elif isinstance(here[key], list):
            one, other = ([entry["file"] for entry in side] for side in (there.get(key, []), here[key]))
            found.append(f"{key} is {one} there, and {other} here" if one != other else f"{key}: a file has another content")
        else:
            found.append(f"{key} is {_short(there.get(key))} there, and {_short(here[key])} here")
    return found


def _short(value: Any) -> str:
    return value["file"] if isinstance(value, dict) and "file" in value else "not set" if value is None else str(value)


def _residuesOf(name: str, topology: Any, ids: Optional[Sequence[str]], number: int) -> Any:
    """The residues with these ids among the first ``number`` of a structure; ``None`` is for all that titrate."""
    if ids is None:
        return None
    own = [residue for residue in topology.residues() if residue.index < number and residue.name not in WATER_RESIDUE_NAMES]
    found = [residue for residue in own if residue.id in ids]
    if sorted(residue.id for residue in found) != sorted(ids):
        raise ValueError(f"{name}: residues={list(ids)} has to name residues of the structure by their ids, each of which one residue has: "
                         f"{', '.join(f'{residue.name} {residue.id}' for residue in own)}.")
    return found


def _toldOfPlatform(platform: Any, named: bool) -> str:
    """Where a process computes. A node whose GPU does not work, or that has none, is noticed by it."""
    name = platform.getName()
    return f"This process computes with {name}." + (
        " (No GPU works here. A platform that is named, as with --platform CUDA, has to.)" if not named and name in ("CPU", "Reference") else "")


def _toldOfTask(result: Mapping[str, Any]) -> str:
    return f"{result['deltaG']:.2f} +/- {result['std']:.2f} kJ/mol, smallest overlap of two windows {result['overlapMin']:.2f}"


def _toldOfTitration(result: Mapping[str, Any]) -> str:
    return "; ".join(f"{one['residue']}:{one['channel']} pKa {one['pKa']:.2f} +/- {one['pKaSD']:.2f} for {one['referencePKa']:.2f}" for one in result["channels"])


def _toldOfFailures(folders: Mapping[str, str]) -> str:
    """Which of the tasks in these folders have failed, and what becomes of them."""
    failed = [name for name, folder in folders.items() if claims.failuresOf(folder)]
    return (f" Failed: {', '.join(failed)} (their folders have the tracebacks). Another node tries them once more, and --retry, or retry=True, "
            f"also this one." if failed else "")


def _doneHere(simulation: Any, ns: float, seconds: float, seed: int) -> Dict[str, Any]:
    """What a result says of the process that it is from, which computed so many nanoseconds."""
    return {"seconds": seconds, "nsPerDay": ns / seconds * 86400.0 if ns else math.nan, "seed": seed,
            "platform": simulation.context.getPlatform().getName(), "versions": _versions(), "by": claims.whoAmI()}


def _toldOfProgress(part: float, nsPerDay: float, hoursLeft: float, note: str) -> str:
    return f"{100.0 * part:4.0f} %" + (f"   {nsPerDay:.0f} ns/day, {_hours(hoursLeft)} to go" if math.isfinite(hoursLeft) else "") + (f"   {note}" if note else "")


def _versions() -> Dict[str, str]:
    from .. import __version__
    return {"protonica": __version__, "openmm": mm.version.version, "python": machine.python_version(), "numpy": np.__version__}


def _said(versions: Mapping[str, str]) -> str:
    return f"Protonica {versions['protonica']} and OpenMM {versions['openmm']}"


def _finite(value: Any) -> Any:
    """What JSON can hold of a record: a number that is none becomes ``null``."""
    if isinstance(value, dict):
        return {key: _finite(own) for key, own in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(own) for own in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _long(ns: float) -> str:
    return f"{ns:,.0f} ns" if ns >= 1000.0 else f"{ns:.4g} ns"


def _hours(hours: float) -> str:
    return f"{hours:.0f} h" if hours >= 10.0 else f"{hours:.1f} h" if hours >= 1.0 else f"{60.0 * hours:.0f} min"


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------

_EXAMPLE = """\
# The settings of a calibration, for: protonica calibrate THIS_FILE
# The keys are the arguments of protonica.calibration.CalibrationCampaign. Paths are relative to this file.

directory = "my_calibration"                      # where everything goes; the name of this file, if it is left out
forcefieldFiles = ["my_ff.xml", "tip3p.xml"]      # the constant-pH force field, and the water
forcefield = "my_ff"                              # what the table calls it
structures = ["ASP", "CYS", "GLU", "HIS", "LYS", "TYR"]      # compounds that Protonica has ("NTERM" and "CTERM" as well)
protocol = "production"                           # "quick" to try, "standard", or one of them with changes:
# protocol = {preset = "production", numWindows = 32}
temperature = 298.15                              # K
pressure = 1.0                                    # bar; false leaves the boxes as they were packed
ionicStrength = 0.0                               # mol/L

# For compounds of your own, in place of the list above:
# [structures]
# XYZ = "ACE-XYZ-NME.pdb"
# TAIL = {file = "Ac-AAXAA-OH.pdb", residues = ["3"], termini = true}

# [pKas]                                          # of residues that Protonica has none for
# XYZ = 4.5

# [solvation]                                     # nm and ps
# padding = 1.2
# waterModel = "tip4pew"                          # the geometry for water of four sites, as OPC
"""


def _settingsFrom(path: str) -> Dict[str, Any]:
    """The arguments of a campaign from a file of settings."""
    with open(path, "rb") as file:
        try:
            given = tomllib.load(file)
        except ValueError as error:                                  # (TOMLDecodeError, UnicodeDecodeError)
            raise ValueError(f"{path} is no file of settings (TOML): {error}") from None
    known = {"directory", "structures", "forcefieldFiles", "protocol", "neutralize", "temperature", "pressure", "ionicStrength",
             "solvation", "pKas", "hydrogenDefinitions", "forcefield", "waterModel", "model", "seed"}
    unknown = sorted(set(given) - known)
    if unknown:
        raise ValueError(f"{path}: there is no setting {', '.join(unknown)}. The settings are {', '.join(sorted(known))}.")
    missing = [key for key in ("structures", "forcefieldFiles") if key not in given]
    if missing:
        raise ValueError(f"{path} does not say {' and '.join(missing)}.")
    folder = os.path.dirname(os.path.abspath(path))

    def beside(name: Any) -> Any:
        """A path as this file means it. A name that is no file here can be one of OpenMM's or Protonica's."""
        if not isinstance(name, str) or os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name) if isinstance(name, str) else name
        theirs = _theirs(name)
        if theirs is None:
            raise ValueError(f"{path}: there is no {os.path.join(folder, name)}. Paths begin at the file of settings.")
        return theirs if os.path.exists(name) else name              # (one of that name in the working directory is not meant)

    given["directory"] = os.path.join(folder, given.get("directory", os.path.splitext(os.path.basename(path))[0]))
    for key in ("forcefieldFiles", "hydrogenDefinitions"):
        if key in given:
            given[key] = [beside(name) for name in ([given[key]] if isinstance(given[key], str) else given[key])]
    if isinstance(given["structures"], dict):
        given["structures"] = {name: {**own, "file": beside(own["file"])} if isinstance(own, dict) and "file" in own
                               else beside(own) if isinstance(own, str) else own for name, own in given["structures"].items()}
    if given.get("pressure") is False:
        given["pressure"] = None
    if isinstance(given.get("protocol"), dict):
        fields = {field.name for field in dataclasses.fields(CalibrationProtocol)}
        own = dict(given["protocol"])
        preset = own.pop("preset", "standard")
        if set(own) - fields:
            raise ValueError(f"{path}: [protocol] has no {', '.join(sorted(set(own) - fields))}. It holds preset and {', '.join(sorted(fields))}.")
        given["protocol"] = CalibrationProtocol.preset(preset, **own)
    return given


def _localRank() -> int:
    """Which of the processes on its node this one is, as the launchers of MPI and SLURM say it."""
    for name in ("OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID", "MPI_LOCALRANKID", "PMI_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK"):
        if os.environ.get(name, "").isdigit():
            return int(os.environ[name])
    return 0


def _numRanks() -> int:
    """How many processes were launched together with this one."""
    return max([int(os.environ[name]) for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE", "SLURM_NTASKS")
                if os.environ.get(name, "").isdigit()], default=1)


def _gpuPlatform() -> mm.Platform:
    """The fastest platform that computes on a GPU that is chosen by its number."""
    platforms = [mm.Platform.getPlatform(index) for index in range(mm.Platform.getNumPlatforms())]
    platforms = [platform for platform in platforms if "DeviceIndex" in platform.getPropertyNames()]
    if not platforms:
        raise ValueError("--gpus-per-node: this OpenMM has no platform for a GPU here.")
    return max(platforms, key=lambda platform: platform.getSpeed())


def _printPlan(campaign: CalibrationCampaign) -> None:
    """What there is to do and how long it takes, as far as that is known."""
    protocol, own = campaign.protocol, campaign._record["settings"]["solvation"]
    steps = protocol.numWindows * (protocol.equilibrationSteps + protocol.numSamples * protocol.sampleInterval)
    ns = steps * own.get("timestep", 0.002) * 1e-3
    print(f"\n━━━ {campaign.directory}: {len(campaign.tasks)} tasks of {_long(ns)}, {_long(ns * len(campaign.tasks))} in all ━━━")
    print(f"  {campaign._conditions()}")
    for task in campaign.tasks:
        print(f"  {task.index:3d}  {task}")
    print(f"\n  A task is {protocol.numWindows} windows of {protocol.numSamples * protocol.sampleInterval * own.get('timestep', 0.002) * 1e-3:.3g} ns and "
          f"{protocol.equilibrationSteps * own.get('timestep', 0.002):.3g} ps before each. It goes on behind its last finished window when it was stopped.")
    speeds = [one.nsPerDay for one in campaign.getStatus() if one.state in ("done", "running") and math.isfinite(one.nsPerDay)]
    if speeds:
        speed = float(np.median(speeds))
        print(f"  At the {speed:,.0f} ns/day of the tasks so far it takes {_hours(ns / speed * 24.0)}, and all of them {_hours(ns / speed * 24.0 * len(campaign.tasks))} "
              f"of one GPU.")
    else:
        print("  How long it takes is said here as soon as a task has begun.")


def main(argv: Optional[Sequence[str]] = None, prog: str = "python -m protonica.calibration") -> int:
    """``protonica calibrate SETTINGS [--plan] [--status] [--validate] [--task N] [--retry] [--platform P] [--gpus-per-node N] [--output F]``."""
    parser = argparse.ArgumentParser(
        prog=prog, description="Calibrate reference energies from a file of settings, as tasks that any number of processes share: start it as "
        "often as there are GPUs, and again after a job was stopped.")
    parser.add_argument("settings", nargs="?", metavar="SETTINGS", help="the settings (TOML; --example prints one), or the directory of a campaign that was made")
    parser.add_argument("--example", action="store_true", help="print a file of settings to start from")
    parser.add_argument("--plan", action="store_true", help="make the campaign and say what there is to do, and do nothing of it")
    parser.add_argument("--status", action="store_true", help="say how far the tasks are, and do nothing")
    parser.add_argument("--validate", action="store_true", help="titrate the compounds with the table as well, once it is made")
    parser.add_argument("--task", type=int, metavar="N", help="work on this task alone")
    parser.add_argument("--retry", action="store_true", help="take up the tasks that failed as well")
    parser.add_argument("--platform", metavar="NAME", help="the OpenMM platform (default: the fastest)")
    parser.add_argument("--gpus-per-node", type=int, metavar="N", help="with several processes on a node: share its N GPUs out among them")
    parser.add_argument("--output", metavar="FILE", help="write the table to this file as well")
    args = parser.parse_args(argv)
    if args.example:
        print(_EXAMPLE, end="")
        return 0
    if args.settings is None:
        parser.error("the file of settings is missing (--example prints one)")
    def ended(*_: Any) -> None:
        # A job that is ended by its scheduler gives its task back, so that the next one can go on with it at once. (It may be told twice.)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sys.exit(143)
    before = signal.signal(signal.SIGTERM, ended)
    try:
        settings = {"directory": args.settings} if os.path.isdir(args.settings) else _settingsFrom(args.settings)
        if args.status and not os.path.exists(os.path.join(settings["directory"], "campaign.json")):
            raise ValueError(f"There is no campaign in {settings['directory']} yet. --plan makes it, and so does a run.")
        campaign, table = CalibrationCampaign(**settings), None
        if args.task is not None and not 0 <= args.task < len(campaign.tasks):
            raise ValueError(f"--task {args.task}: the tasks are 0 to {len(campaign.tasks) - 1}.")
        if args.plan:
            _printPlan(campaign)
        elif not args.status:
            platform = mm.Platform.getPlatformByName(args.platform) if args.platform else _gpuPlatform() if args.gpus_per_node else None
            properties = {"DeviceIndex": str(_localRank() % args.gpus_per_node)} if args.gpus_per_node else None
            try:
                table = campaign.run(args.task, platform=platform, platformProperties=properties, retry=args.retry)
                if args.validate and table is not None:
                    campaign.validate(platform=platform, platformProperties=properties, retry=args.retry)
                elif args.validate:
                    print("The compounds are titrated when all tasks are done: start this again then.")
            except (RuntimeError, mm.OpenMMException) as error:      # (the fault of this node, or of its GPU)
                print(f"error: {error}", file=sys.stderr)
                return 0 if _numRanks() > 1 else 1                   # mpirun ends all processes with the first that ends with an error
            if table is None:
                if args.output:
                    print(f"{args.output} is not written: the table is made when all tasks are done.")
                if any(claims.failuresOf(campaign._folder(task)) for task in campaign._missing()):
                    return 0 if _numRanks() > 1 else 1
        elif not campaign._missing():
            table = campaign.getReferenceEnergies()
        if args.status:
            campaign.printStatus()
        elif table is not None:                                      # (the titrations were told of when they were made)
            campaign._printTasks(sys.stdout)
        if table is not None:
            print("\nThe table" + ("" if table.waterDensity is None else f", for {table.waterDensity:.2f} water molecules per nm^3 (above, each value is that of its own box)") + ":")
            for residue in table.getResidues():
                for channel in table.getChannels(residue):
                    found = table.getChannelCalibration(residue, channel)
                    print(f"  {residue + ('' if channel == 'default' else ':' + channel):<14}{found.deltaG:10.2f} ± {found.std:.2f} kJ/mol")
            if args.output:
                table.save(args.output)
                print(f"\nwrote {args.output}")
    except (OSError, ValueError, TypeError, RuntimeError, mm.OpenMMException) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nstopped. The task is given back, and the next start goes on behind its last finished window.", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, before)
    return 0

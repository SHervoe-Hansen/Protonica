"""
Run a calibration as independent tasks in a directory that many jobs can share.

This module contains the class :class:`CalibrationCampaign` and the command ``protonica calibrate``.
There can be as many jobs as there are GPUs.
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

if TYPE_CHECKING:  # only for type hints, because a runtime import would be circular
    from ..cphsimulation import CpHSimulation

# The settings that a campaign accepts in solvation=, with the unit of a bare number for each.
_SOLVATION = {
    "waterModel": None, "padding": "nanometer", "nonbondedCutoff": "nanometer", "positiveIon": None, "negativeIon": None,
    "rigidWater": None, "friction": "picosecond**-1", "timestep": "picosecond", "minimize": None, "minimizeIterations": None,
    "barostatInterval": None, "equilibrationSteps": None,
}

#: The number of steps at constant pressure before the first window, 100 ps at 2 fs. This is the
#: default, which solvation= can change.
_EQUILIBRATION = 50_000

#: The fraction of a titration that is left out at its start.
_BURNIN = 0.1

#: The progress of a task is written to its folder at this interval, in seconds.
_TELLING = 10.0


@dataclasses.dataclass(frozen=True)
class CalibrationTask:
    """
    One task of a campaign, the free energy of a deprotonation from one state of a compound to
    another.

    Attributes
    ----------
    index : int
        The number of the task in the campaign, counted from 0.
    compound : str
        The name of the compound in ``structures``.
    siteIndex : int
        The index of the titration site in the compound.
    residue, channel : str
        The entry of the table to which the result belongs, as in
        ``table.getReferenceEnergy(residue, proton=channel)``.
    protonatedState, deprotonatedState : int
        The indices of the two protonation states of the site.
    side : str
        ``"protonated"`` or ``"deprotonated"``. If the channel has more than one task, this is the
        form that has several states. A carboxylic acid, for example, can have its proton in four
        places.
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
    The status of one task of a campaign.

    Attributes
    ----------
    task : CalibrationTask
        The task.
    state : str
        ``"done"``, ``"running"``, ``"waiting"`` or ``"failed"``. A task is ``"failed"`` if it has
        failed twice and is not tried again.
    progress : float
        The fraction of its steps that is done, from 0 to 1.
    nsPerDay, hoursLeft : float
        The speed of the process that works on the task, and the time that the task still needs at
        this speed. For a task that is done, ``nsPerDay`` is the speed with which it was calculated,
        and ``hoursLeft`` is ``nan``. Both are ``nan`` for a task that is waiting or has failed.
    deltaG, std, overlapMin : float
        The result of a task that is done. This is the free energy and its standard error in kJ/mol,
        and the smallest overlap of two neighboring windows.
    note : str
        The process that works on the task, or the error with which the task failed.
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
    """A job with a separate folder. Only one process at a time works on it.

    The function ``work`` does the job, and ``told`` describes its result in a line of text."""

    folder: str
    name: str
    what: str
    work: Callable[[claims.Claim], Dict[str, Any]]
    told: Callable[[Dict[str, Any]], str]


class CalibrationCampaign:
    """
    A calibration of reference energies that many jobs share, and that can be stopped and continued.

    The result is the same table as from :func:`calibrateReferenceEnergies`. The work is divided
    into tasks in a directory, one for each pair of protonation states whose free energy the table
    needs. Every process that calls :meth:`run` takes one unfinished task after the other, so there
    can be as many processes as there are GPUs. They can be started together or one by one, on any
    node that has access to the directory. A task that was stopped continues after its last finished
    lambda window.

    The first process creates the campaign. It solvates the compounds, and it refuses anything that
    cannot be calibrated. The directory contains the settings, the boxes and copies of the files. If
    the user changes one of the original files later, the campaign is not affected. Files that
    include other files (``<Include>``) are an exception. They are read from their original place.
    Only the directory is needed to open the campaign again::

        campaign = CalibrationCampaign(
            "my_calibration", ["CYS", "HIS"], ["my_ff.xml", "tip3p.xml"],
            protocol="production", forcefield="my_ff")
        campaign.run()                              # in as many jobs as you like

        table = CalibrationCampaign("my_calibration").getReferenceEnergies()

    The method :meth:`validate` titrates the compounds with this table and shares the work in the
    same way. The command ``protonica calibrate settings.toml`` does all of this with settings from
    a file.

    Parameters
    ----------
    directory : str
        The directory of the campaign. If this is the only argument, the existing campaign in the
        directory is opened. If the settings are given as well, the campaign is created if it does
        not exist. An existing campaign must have the same settings.
    structures : dict or sequence of str, optional
        The compounds, as ``{name: path}``. A path can be replaced by a mapping ``{"file": path,
        "residues": [...], "termini": True}``. It contains the ids of the residues that titrate (by
        default all that can), and it says whether the free ends of the chain titrate as well. A
        sequence of names stands for compounds that come with Protonica. These are the compounds of
        :func:`discoverModelCompounds`, including those for the ends of a chain (``"NTERM"``).
    forcefieldFiles : sequence of str, optional
        The constant-pH force field and the files of the water and the ions, as for
        :class:`~protonica.cphforcefield.CpHForceField`.
    protocol : CalibrationProtocol or str, optional
        The schedule, or the name of a :meth:`~CalibrationProtocol.preset`. The default is
        ``"standard"``.
    neutralize, temperature, pressure, ionicStrength, forcefield, waterModel, model
        As for :func:`calibrateReferenceEnergies`.
    solvation : dict, optional
        Settings of :func:`buildSolvatedModelCompound` for the box and its dynamics. The possible
        keys are ``waterModel``, ``padding``, ``nonbondedCutoff``, ``positiveIon``, ``negativeIon``,
        ``rigidWater``, ``friction``, ``timestep``, ``minimize``, ``minimizeIterations``,
        ``barostatInterval`` and ``equilibrationSteps`` (by default 50,000 steps).
    pKas : dict, optional
        As for :func:`calibrateReferenceEnergies`.
    hydrogenDefinitions : sequence of str, optional
        Files with the hydrogens of residues that OpenMM does not know, as for
        ``openmm.app.Modeller.loadHydrogenDefinitions``.
    seed : int, optional
        The seed from which the random numbers of every task are derived. By default, a seed is
        drawn and stored with the campaign.

    Attributes
    ----------
    directory : str
        The directory of the campaign.
    tasks : tuple of CalibrationTask
        The tasks of the campaign.
    protocol : CalibrationProtocol
        The schedule of the campaign.

    Raises
    ------
    FileNotFoundError
        If there is no campaign in the directory, and no ``structures`` are given to create one.
    ValueError
        If the existing campaign has other settings, or if it was created from files with a
        different content. This error is also raised if two compounds have a site with the same key,
        because a table can contain only one value for it.
    TypeError
        If ``solvation`` contains something that a campaign cannot store or does not need, or if
        settings are given without ``structures`` and ``forcefieldFiles``.
    """

    def __init__(self, directory: Union[str, os.PathLike], structures: Union[None, Mapping[str, Any], Sequence[str]] = None,
                 forcefieldFiles: Optional[Sequence[str]] = None, *, protocol: Union[None, str, CalibrationProtocol] = None,
                 neutralize: bool = False, temperature: Any = 298.15 * u.kelvin, pressure: Any = 1.0 * u.bar,
                 ionicStrength: Any = 0.0 * u.molar, solvation: Optional[Mapping[str, Any]] = None,
                 pKas: Optional[Mapping[str, Any]] = None, hydrogenDefinitions: Sequence[str] = (),
                 forcefield: Optional[str] = None, waterModel: Optional[str] = None, model: Optional[str] = None,
                 seed: Optional[int] = None) -> None:
        self.directory = os.fspath(directory)
        self._root = os.path.abspath(self.directory)             # the working directory may change
        there = self._read("campaign.json")
        if structures is None:
            settings = dict(protocol=protocol, neutralize=neutralize, temperature=temperature, pressure=pressure, ionicStrength=ionicStrength,
                            solvation=solvation, pKas=pKas, hydrogenDefinitions=hydrogenDefinitions, forcefield=forcefield, waterModel=waterModel,
                            model=model, seed=seed)
            given = [name for name, default in CalibrationCampaign.__init__.__kwdefaults__.items() if settings[name] is not default]
            if forcefieldFiles is not None or given:
                raise TypeError(f"{', '.join(['forcefieldFiles'] * (forcefieldFiles is not None) + given)} cannot "
                                "be given without structures. Open an existing campaign with its directory only, or "
                                "create a new one with structures and forcefieldFiles.")
            if there is None:
                raise FileNotFoundError(f"There is no campaign in {self.directory}. To create one, give the "
                                        "structures and the force-field files.")
        else:
            if not forcefieldFiles:
                raise TypeError('A campaign needs a force field, for example forcefieldFiles=["my_ff.xml", '
                                '"tip3p.xml"].')
            protocol = _protocolOf(protocol)
            _checkNumbers(temperature=temperature, pressure=pressure, ionicStrength=ionicStrength)
            _checkNumbers(**(solvation or {}))
            if not isinstance(neutralize, bool):
                raise TypeError(f"neutralize must be True or False, not {neutralize!r}.")
            forcefieldFiles, hydrogenDefinitions = ([own] if isinstance(own, (str, os.PathLike)) else list(own)
                                                    for own in (forcefieldFiles, hydrogenDefinitions))
            if there is not None:
                gone = [os.fspath(path) for path in _ownFiles(structures, forcefieldFiles, hydrogenDefinitions) if not os.path.exists(path)]
                if gone:
                    raise FileNotFoundError(f"These files no longer exist: {', '.join(gone)}. The campaign in "
                                            f"{self.directory} has copies of its files. To continue with these "
                                            "copies, open it with its directory only.")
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
                settings["pKas"] = {**there["settings"]["pKas"], **settings["pKas"]}         # a stored pKa that is not given again is kept
            different = _differences(there["settings"], settings)
            if different:
                raise ValueError(f"The campaign in {self.directory} was created with other settings: "
                                 f"{', '.join(different)}. Use another directory for the new settings. To "
                                 "continue the existing campaign, open it with its directory only.")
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
        """Create the campaign by solvating the compounds and determining the tasks.

        If several processes do this at the same time, the campaign of the first one is used."""
        if not settings["structures"]:
            raise ValueError("A campaign needs at least one compound, but structures= is empty.")
        if os.path.isdir(self._root) and any(name.startswith("task_") for name in os.listdir(self._root)):
            if self._read("campaign.json") is not None:              # another process has created the campaign since the last check and already works on it
                return
            raise ValueError(f"{self.directory} contains the tasks of a campaign whose campaign.json is missing. "
                             "Use another directory for this campaign.")
        made = f"made-{os.getpid()}-{os.urandom(4).hex()}"
        os.makedirs(self._path(made))
        try:
            elsewhere = {}
            for name, path in files.items():
                with open(path, "rb") as file:
                    includes = b"<Include" in file.read()
                if includes:                                         # not copied, because the files that it includes are found relative to its own location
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
            owner: Dict[str, str] = {}                               # the compound for each key of the table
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
                except ValueError as error:                          # for example a residue without a template, or no residue that titrates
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
                            f"{name}: its site has the key {site.referenceKey}, which a site of "
                            f"{owner[site.referenceKey]} also has, but a table has only one value for each key. "
                            "Calibrate the two in separate campaigns.")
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
                warnings.warn(f"Protonica has no model pKa for {', '.join(unknown)}, and none was given. The free "
                              "energies do not need it, but the titration that validates them does. Give it with "
                              f'pKas={{"{unknown[0]}": 4.5}}, or under [pKas] in a settings file. You can also add '
                              "it later. Separate pKa values for each proton, as histidine has, must be given "
                              "now, because each of them gets its own task.",
                              UserWarning, stacklevel=3)
            strange = [residue for residue in settings["pKas"] if residue not in owner]
            if strange:
                raise ValueError(f"pKas= contains {', '.join(strange)}, but the sites of the structures have the "
                                 f"keys {', '.join(owner)}.")
            for keyword, said in answers.items():
                if labels[keyword] is None and len(set(said)) == 1:
                    labels[keyword] = said[0]
            record.update(tasks=[dataclasses.asdict(task) for task in tasks], labels={**labels, "model": model})
            writeWhole(self._path("campaign.json"), lambda file: json.dump(record, file, indent=1), replace=False)
        finally:
            # The files are kept if the campaign was created with them. An interruption can come
            # when campaign.json has already been written.
            if (self._read("campaign.json") or {}).get("files") != made:
                shutil.rmtree(self._path(made), ignore_errors=True)

    def _withPKas(self, there: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add model pKa values that were missing when the campaign was created, and return its record.

        A site can get its pKa later, because no free energy depends on it. This does not apply to a
        residue with one pKa for each of its protons. These values create channels with separate
        tasks.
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
        """Return the conditions and the sizes of the boxes in one line. A number in the wrong unit
        can be recognized there."""
        settings, compounds = self._record["settings"], self._record["compounds"].values()
        atoms, waters = sorted(own["atoms"] for own in compounds), sorted({own["water"] or "a custom water model" for own in compounds})
        return (f"{settings['temperature']:g} K, "
                + ("boxes without pressure relaxation, " if settings["pressure"] is None else
                   f"{settings['pressure']:g} bar, ")
                + (f"{settings['ionicStrength']:g} mol/L of salt, " if settings["ionicStrength"] else "no salt, ")
                + f"{' and '.join(waters)}, boxes of "
                + " to ".join(f"{number:,}" for number in dict.fromkeys((atoms[0], atoms[-1]))) + " atoms")

    def _file(self, name: str) -> str:
        """Return the path of a file from which the campaign was created. This is its copy, or the
        name of a file that belongs to OpenMM or Protonica."""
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
        """Return the residues of a compound that titrate, in the form that
        ``addTitratableHydrogens`` needs.

        Water and ions come after the residues of the compound and also have ids, so they are left
        out of the search."""
        return _residuesOf(compound, topology, self._record["settings"]["structures"][compound]["residues"],
                           self._record["compounds"][compound]["residues"])

    def _simulation(self, compound: str, *, forcefield: Optional[CpHForceField] = None, platform: Any = None,
                    platformProperties: Any = None, seed: Optional[int] = None, start: bool = True,
                    referenceEnergies: Optional[ReferenceEnergies] = None) -> "CpHSimulation":
        """Create the simulation of a compound in the box that the campaign has stored for it.

        With ``start``, the box is relaxed first. Without ``referenceEnergies``, the simulation has
        an empty table, because it is not used for a titration."""
        settings, forcefield = self._record["settings"], forcefield or self._forceField()
        structure, own = settings["structures"][compound], settings["solvation"]
        modeller = _structureFromDict(self._read(self._record["files"], self._record["compounds"][compound]["file"]))
        # All atoms are already present, so this call only finds the titration sites.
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
    # Running the tasks
    # ------------------------------------------------------------------

    def run(self, task: Union[None, int, CalibrationTask] = None, *, platform: Any = None,
            platformProperties: Optional[Mapping[str, str]] = None, retry: bool = False, keepSamples: bool = False,
            verbose: bool = True) -> Optional[ReferenceEnergies]:
        """
        Work on the tasks one after the other, until every remaining task belongs to another
        process.

        This method can be called in as many processes as there are GPUs. If all unfinished tasks
        are taken, the process waits until every process that has one of them has given a sign of
        life. A process that has not given one for ten minutes loses its task.

        Parameters
        ----------
        task : CalibrationTask or int, optional
            Work only on this task.
        platform : openmm.Platform, optional
            The platform for the simulations. By default, OpenMM chooses it.
        platformProperties : dict, optional
            The properties of the platform, for example ``{"DeviceIndex": "1"}`` on a node with
            several GPUs. On a GPU, the simulation uses mixed precision unless another precision is
            given here.
        retry : bool, default=False
            Also take tasks that have failed. By default, a failed task is tried once more on
            another node, and after a second failure it is left alone.
        keepSamples : bool, default=False
            Keep the energies of every sample, which take about 500 MB for a task of the production
            schedule. By default, they are removed when the task is done.
        verbose : bool, default=True
            Print what the process is doing.

        Returns
        -------
        ReferenceEnergies or None
            The table (:meth:`getReferenceEnergies`), if all tasks of the campaign are done. It is
            also written to ``reference_energies.json`` in the directory. The result is ``None`` if
            other processes are still working or if a task has failed.

        Raises
        ------
        RuntimeError
            If two tasks failed one after the other in this process. The problem is then probably
            the node. With ``task`` the error is already raised if this one task fails. The
            traceback of each failure is saved in the folder of its task, and :meth:`printStatus`
            lists the failures.
        openmm.OpenMMException
            If the platform does not work on this node. In this case no task is taken.
        ValueError
            If the System of a compound is not the one with which the campaign was created. The
            reason is another version of OpenMM or Protonica, or of one of their files.
        """
        say = print if verbose else (lambda *_arguments, **_settings: None)
        mine = self.tasks if task is None else (self.tasks[task] if isinstance(task, int) else task,)
        # The platform is tested before a task is taken. If it does not work on this node or with
        # these properties, this does not count as a failure of a task.
        named, (platform, platformProperties) = platform is not None, inMixedPrecision(platform, platformProperties)
        say(f"{self.directory}: {len(self.tasks) - len(self._missing())} of {len(self.tasks)} tasks are done. {_toldOfPlatform(platform, named)}", flush=True)
        self._share([_Job(self._folder(own), f"task {own.index}", str(own), functools.partial(self._work, own, platform, platformProperties), _toldOfTask)
                     for own in mine], retry, task is not None, keepSamples, say)
        missing = self._missing()
        if missing:
            say(f"{len(self.tasks) - len(missing)} of {len(self.tasks)} tasks are done"
                + (", and none is left for this process." if task is None else ".")
                + _toldOfFailures({str(own.index): self._folder(own) for own in missing}), flush=True)
            return None
        table = self.getReferenceEnergies()
        writeWhole(self._path("reference_energies.json"), table.save)
        say(f"All tasks are done. The table is {self._path('reference_energies.json')}", flush=True)
        return table

    def validate(self, compound: Optional[str] = None, *, platform: Any = None, platformProperties: Optional[Mapping[str, str]] = None,
                 retry: bool = False, verbose: bool = True) -> Optional[List[ChannelValidation]]:
        """
        Titrate the compounds with the table of the campaign. Each of them should titrate at its
        model pKa.

        This method does the same as :func:`validateReferenceEnergies`, but in the boxes of the
        campaign. There is one task for each compound, and many processes can share these tasks,
        like those of :meth:`run`. The sweeps are saved in blocks of one hundred, and a task that
        was stopped continues after its last finished block. The schedule is that of the campaign,
        with ``validationIterations`` sweeps and ``validationMDSteps`` steps before each of them.
        The first tenth of each run is left out.

        Parameters
        ----------
        compound : str, optional
            Titrate only this compound.
        platform, platformProperties, retry, verbose
            As for :meth:`run`.

        Returns
        -------
        list of ChannelValidation or None
            One entry for each channel (:meth:`getValidation`), if every compound has been titrated.
            The result is ``None`` if other processes are still working or if a titration has
            failed.

        Raises
        ------
        ValueError
            If a task of the calibration is not done, or if a compound has no model pKa.
        RuntimeError
            As for :meth:`run`.
        """
        self._record = self._read("campaign.json") or self._record       # a pKa may have been added since the campaign was opened
        say, table = print if verbose else (lambda *_arguments, **_settings: None), self.getReferenceEnergies()
        sites = self._sites()
        if compound is not None and compound not in self._record["compounds"]:
            raise ValueError(f"The campaign has no compound {compound}. Its compounds are "
                             f"{', '.join(self._record['compounds'])}.")
        for name, siteIndex in sites:
            if self._record["compounds"][name]["pKas"][siteIndex] is None:
                raise ValueError(f"{name} has no model pKa, so the pH at which half of it is protonated is not "
                                 "known. Add it to the settings of the campaign (pKas=, or [pKas] in the "
                                 "settings file). The free energies do not change.")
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
        """Return the titration sites, by compound and index, each with the folder of its titration."""
        return {site: self._path(f"titration_{index:02d}")
                for index, site in enumerate(dict.fromkeys((task.compound, task.siteIndex) for task in self.tasks))}

    def _halfPoint(self, compound: str, siteIndex: int) -> float:
        return _halfPoint(self._record["compounds"][compound]["pKas"][siteIndex])

    def _missing(self) -> List[CalibrationTask]:
        """Return the tasks that have no result."""
        return [task for task in self.tasks if not os.path.exists(os.path.join(self._folder(task), "result.json"))]

    def _share(self, jobs: Sequence[_Job], retry: bool, alone: bool, keepPieces: bool, say: Callable[..., None]) -> None:
        """Work on the jobs that no other process works on, one after the other.

        ``alone`` is set if the caller asked for one particular job. If this job fails, an error is
        raised."""
        if retry:
            for job in jobs:
                claims.putAsideFailuresOf(job.folder)
        failures, waited = 0, False
        signs: Dict[str, Tuple[float, float]] = {}                   # for each claim, its sign of life when it was first seen and the time of this observation
        while True:
            claim, job, others = self._take(jobs, signs)
            if claim is None or job is None:
                if not others:
                    return
                if not waited:
                    say(f"[{time.strftime('%H:%M')}] all remaining tasks belong to other processes, waiting for "
                        "them to finish or to stop responding", flush=True)
                waited = True
                time.sleep(min(claims.BEAT, claims.SILENT / 4.0))
                continue
            say(f"[{time.strftime('%H:%M')}] {job.name}: {job.what}", flush=True)
            signs.clear()                                            # the observed signs are out of date after hours of work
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
                say(f"[{time.strftime('%H:%M')}] another process has taken over this task, because this process "
                    f"did not respond for {claims.SILENT / 60.0:.0f} minutes", flush=True)
            except _AnotherSystem:                                   # must come before the next clause, which catches all other errors
                raise
            except Exception as error:
                failures += 1
                say(f"[{time.strftime('%H:%M')}]   failed: {type(error).__name__}: {error}", flush=True)
                if failures == 2 or alone:
                    raise RuntimeError(f"{job.name.capitalize()} failed"
                                       + (", like the task before it." if failures == 2 else ".")
                                       + f" The traceback is in {claim.folder}.") from error

    def _take(self, jobs: Sequence[_Job], signs: Dict[str, Tuple[float, float]]) -> Tuple[Optional[claims.Claim], Optional[_Job], bool]:
        """Claim a job that is free.

        Returns the claim and the job, or ``None`` for both if no job is free. The third value says
        whether it makes sense to look again later, because a process that has a job may be dead."""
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
                if sign == first[0]:                                 # no new sign of life since this process started to look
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
            with claim:                                              # finished since the check above, so the claim is given back
                pass
        return None, None, waiting

    def _begun(self, compound: str, claim: claims.Claim, kind: str, platform: Any, platformProperties: Any,
               referenceEnergies: Optional[ReferenceEnergies] = None) -> Tuple["CpHSimulation", KeptPieces, int, int]:
        """Prepare the work on a claimed task of a compound.

        Returns the simulation, the finished pieces of the earlier claims, the number of these
        pieces and the seed."""
        pieces = KeptPieces(claim.folder, claim.earlier, kind)
        begin = pieces.count()
        # Every claim has different random numbers. If the simulation of a task became unstable, it
        # would become unstable again with the random numbers of the previous claim.
        seed = random.Random(f"{self._record['seed']} {os.path.basename(claim.task)} {os.path.basename(claim.folder)}").randrange(1, 2**31)
        simulation = self._simulation(compound, platform=platform, platformProperties=platformProperties, seed=seed, start=begin == 0,
                                      **({} if referenceEnergies is None else {"referenceEnergies": referenceEnergies}))
        if fingerprintOf(simulation) != self._record["compounds"][compound]["fingerprint"]:
            made, here = _said(self._record["versions"]), _said(_versions())
            raise _AnotherSystem(
                f"The System of {compound} differs from the one that this campaign was created with. "
                + (f"The campaign was created with {made}, and this is {here}." if made != here else
                   "The versions are the same, so another file must have changed. The campaign has no copies of "
                   "the files that a force-field file includes, or of the files of OpenMM and Protonica."))
        return simulation, pieces, begin, seed

    @staticmethod
    def _telling(claim: claims.Claim, ns: float, computed: Callable[[int], float], platform: str) -> Callable[[int, int], None]:
        """
        Return the function that a calculation calls to report its progress.

        The function is called with the finished and the total amount of work, in units of ``ns``
        nanoseconds. ``computed(done)`` returns the number of nanoseconds that this process has
        computed by then.
        """
        began, written = time.monotonic(), -math.inf

        def progress(done: int, total: int) -> None:
            nonlocal written
            now = time.monotonic()
            with contextlib.suppress(OSError):                       # no window is lost if the file system is unavailable or full for a moment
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
        """Calculate the free energy of a task. Windows that are already finished are used, and the
        others are sampled."""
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
        """Titrate a site and return the result for each of its channels. Stretches of sweeps that
        are already finished are used, and the others are run."""
        simulation, stretches, begin, seed = self._begun(compound, claim, "stretch", platform, platformProperties, table)
        # A move proposes every form of its site with the same probability. This includes the
        # current form, for which no switch is needed.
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
    # Status and results
    # ------------------------------------------------------------------

    def getStatus(self) -> List[CalibrationTaskStatus]:
        """Return the status of each task. Nothing is changed, so this can be called at any time and
        from anywhere."""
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
        """Return the progress of a task without a result.

        The values are its state, the fraction that is done, the speed in ns/day, the remaining
        hours and a note."""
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
        """Return the results of the titrations that are done (:meth:`validate`), one for each
        channel."""
        results = [self._read(folder, "result.json") for folder in self._sites().values()]
        return [ChannelValidation(**one) for result in results if result is not None for one in result["channels"]]

    def printStatus(self, file: Any = None) -> None:
        """Print the status of each task and a summary of the results so far."""
        self._printTasks(file or sys.stdout)
        self._printTitrations(file or sys.stdout)

    def _printTasks(self, file: Any) -> None:
        found = self.getStatus()
        counts = {state: sum(one.state == state for one in found) for state in ("done", "running", "waiting", "failed")}
        print(f"\n━━━ {self.directory}: " + ", ".join(f"{count} {state}" for state, count in counts.items() if count) + " ━━━", file=file)
        print(f"  {self._conditions()}", file=file)
        width = max(len(str(one.task)) for one in found)
        for one in found:
            what = ((f"{one.deltaG:9.2f} ± {one.std:.2f} kJ/mol   overlap {one.overlapMin:.2f}"
                       + ("  too small, use more windows" if one.overlapMin < _LOW_OVERLAP else "") if one.state == "done" else
                       _toldOfProgress(one.progress, one.nsPerDay, one.hoursLeft, one.note)))
            print(f"  {one.task.index:3d}  {str(one.task):<{width}}  {one.state:<8}{what}", file=file)
        if any(one.note for one in found if one.state in ("waiting", "failed")):
            print("\n  A failed task is tried once more on another node. To run it again on this node, or after "
                  "two failures, use run(retry=True) or --retry. The tracebacks are in the folders of the tasks.", file=file)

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
        Return the table of the campaign, which is calculated from the results of all its tasks.

        If a form has several states, they are combined with :func:`combineChannel`. The free
        energies depend on the water density (:func:`boxOffset`), and the boxes of the compounds
        contain slightly different amounts of water. All values are therefore given for the same
        density, which is the mean of all boxes and is stored in the table. The file of the table
        also contains the schedule, the versions and every single result as it was measured. They
        are in the ``"calibration"`` record of the metadata (``table.asDict()["metadata"]``).

        Raises
        ------
        ValueError
            If a task is not done. If one of its states is missing, a form would have a wrong free
            energy with a small error.

        Warns
        -----
        UserWarning
            If two neighboring windows of a task hardly overlap. The warning is also given if the
            two oxygens of a carboxylic acid, which are equal, gave different results. In both cases
            more sampling is needed.
        """
        settings, results, missing = self._record["settings"], [], []
        for task in self.tasks:
            result = self._read(self._folder(task), "result.json")
            (missing if result is None else results).append(task if result is None else (task, result))
        if missing:
            raise ValueError(f"{len(missing)} of {len(self.tasks)} tasks are not finished: "
                             + ", ".join(f"{task.index} ({task})" for task in missing)
                             + ". Without them, the table would contain wrong values that cannot be recognized as "
                             "such.")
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
                warnings.warn(f"{first.residue}:{first.channel}: two neighboring windows of task "
                              f"{', '.join(map(str, low))} hardly overlap, so its free energy is not reliable. "
                              "Use more windows.", UserWarning, stacklevel=2)
            if report is not None and not report["consistent"]:
                warnings.warn(f"{first.residue}:{first.channel}: the two oxygens of the acid are equivalent, but "
                              'they gave different free energies ("symmetry" in the calibration record of the '
                              "table). Sample longer.", UserWarning, stacklevel=2)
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
    """An error that stops the whole campaign, and not only one task."""


# ---------------------------------------------------------------------------
# The settings
# ---------------------------------------------------------------------------

def _plainSolvation(solvation: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the settings of the boxes as numbers and strings. A setting that a campaign cannot
    store is refused."""
    unknown = [name for name in solvation if name not in _SOLVATION]
    if unknown:
        raise TypeError(f"solvation= of a campaign does not accept {', '.join(unknown)}. The possible settings "
                        f"are {', '.join(_SOLVATION)}. The platform is an argument of run(), and the conditions "
                        "are arguments of the campaign. A campaign always uses the NCMC engine.")
    plain = {name: value if _SOLVATION[name] is None else inUnit(value, _SOLVATION[name], name) for name, value in solvation.items()}
    return {"equilibrationSteps": _EQUILIBRATION, **json.loads(json.dumps(plain))}


def _settingsOf(structures: Union[Mapping[str, Any], Sequence[str]], forcefieldFiles: Sequence[str], hydrogenDefinitions: Sequence[str],
                **settings: Any) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Return the settings of a campaign in a form that JSON can store, and the files to copy.

    The files are given as a dictionary with the names of the copies as keys."""
    bundled = discoverModelCompounds(termini=True)
    if isinstance(structures, str) or not isinstance(structures, Mapping):
        names = [structures] if isinstance(structures, str) else list(structures)
        unknown = [name for name in names if name not in bundled]
        if unknown:
            raise ValueError(f"Protonica has no compound {', '.join(map(str, unknown))}. The bundled compounds "
                             f"are {', '.join(bundled)}. Give your own structure together with its name, as in "
                             '{"XYZ": "ACE-XYZ-NME.pdb"}.')
        structures = {name: bundled[name] for name in names}
    files: Dict[str, str] = {}

    def entry(path: Any) -> Dict[str, Any]:
        """Return the name and the checksum of a file. A file of the user is also added to
        ``files``. A file of OpenMM or Protonica is identified by its name."""
        given = os.fspath(path)
        theirs = given.endswith(".xml") and not os.path.exists(given)
        with open(CpHForceField._resolveXmlPath(given) if theirs else given, "rb") as file:
            content = file.read()
        name = given if theirs else os.path.basename(given)
        if not theirs:
            if files.get(name, given) != given:                      # two files with the same name in different places
                name = f"{len(files)}_{name}"
            files[name] = given
        return {"file": name, "sha256": hashlib.sha256(content).hexdigest()}

    compounds = {}
    for name, structure in structures.items():
        own = dict(structure) if isinstance(structure, Mapping) else {"file": structure}
        strange = set(own) - {"file", "residues", "termini"}
        if strange or "file" not in own:
            raise ValueError(f'structures[{name!r}] must be a path or a mapping with "file" and optionally '
                             '"residues" and "termini"'
                             + (f", but it also contains {', '.join(sorted(strange))}." if strange else "."))
        residues = own.get("residues")
        compounds[str(name)] = {**entry(own["file"]), "residues": None if residues is None else [str(one) for one in residues],
                                "termini": bool(own.get("termini", os.path.basename(os.fspath(own["file"])) in _TERMINAL_COMPOUNDS.values()))}
    return {"structures": compounds, "forcefieldFiles": [entry(path) for path in forcefieldFiles],
            "hydrogenDefinitions": [entry(path) for path in hydrogenDefinitions], **json.loads(json.dumps(settings))}, files


def _theirs(name: str) -> Optional[str]:
    """Return the path of the file that OpenMM or Protonica has under this name
    (``"amber19/opc.xml"``), or ``None``."""
    return next((path for path in (os.path.join(directory, name) for directory in _dataDirectories()) if os.path.isfile(path)), None)


def _ownFiles(structures: Any, forcefieldFiles: Sequence[Any], hydrogenDefinitions: Sequence[Any]) -> List[Any]:
    """Return the given files, without those that OpenMM or Protonica has under their names."""
    paths = [own["file"] if isinstance(own, Mapping) and "file" in own else own for own in structures.values()] if isinstance(structures, Mapping) else []
    return [path for path in (*paths, *(name for name in (*forcefieldFiles, *hydrogenDefinitions) if _theirs(os.fspath(name)) is None))
            if isinstance(path, (str, os.PathLike))]


def _differences(there: Mapping[str, Any], here: Mapping[str, Any]) -> List[str]:
    """Return the differences between the settings of a campaign and the given ones, as text for the
    user."""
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
                    found += [(f"{key}: the content of {name} has changed" if part == "sha256" else
                                 f"{key}: {part} of {name} is {_short(one.get(part))} there and "
                                 f"{_short(other.get(part))} here")
                              for part in other if one.get(part) != other[part]]
                else:
                    found.append(f"{key}: {name} is {_short(one)} there and {_short(other)} here")
        elif isinstance(here[key], list):
            one, other = ([entry["file"] for entry in side] for side in (there.get(key, []), here[key]))
            found.append((f"{key} is {one} there and {other} here" if one != other else
                            f"{key}: the content of a file has changed"))
        else:
            found.append(f"{key} is {_short(there.get(key))} there and {_short(here[key])} here")
    return found


def _short(value: Any) -> str:
    return value["file"] if isinstance(value, dict) and "file" in value else "not set" if value is None else str(value)


def _residuesOf(name: str, topology: Any, ids: Optional[Sequence[str]], number: int) -> Any:
    """Return the residues with these ids among the first ``number`` residues of a structure.

    If ``ids`` is ``None``, the function returns ``None``, which stands for all residues that
    titrate."""
    if ids is None:
        return None
    own = [residue for residue in topology.residues() if residue.index < number and residue.name not in WATER_RESIDUE_NAMES]
    found = [residue for residue in own if residue.id in ids]
    if sorted(residue.id for residue in found) != sorted(ids):
        raise ValueError(f"{name}: residues={list(ids)} must contain the ids of residues of the structure, and "
                         "each id must belong to exactly one residue. The residues are "
                         f"{', '.join(f'{residue.name} {residue.id}' for residue in own)}.")
    return found


def _toldOfPlatform(platform: Any, named: bool) -> str:
    """Return a sentence that says on which platform this process computes. The user can see from it
    that a node has no GPU, or that its GPU does not work."""
    name = platform.getName()
    return (f"This process computes with {name}."
            + (" No GPU works here. To get an error in this case, select a GPU platform, for example with "
               "--platform CUDA." if not named and name in ("CPU", "Reference") else
               ""))


def _toldOfTask(result: Mapping[str, Any]) -> str:
    return f"{result['deltaG']:.2f} +/- {result['std']:.2f} kJ/mol, smallest overlap of two windows {result['overlapMin']:.2f}"


def _toldOfTitration(result: Mapping[str, Any]) -> str:
    return ", ".join(f"{one['residue']}:{one['channel']} pKa {one['pKa']:.2f} +/- {one['pKaSD']:.2f} (reference {one['referencePKa']:.2f})" for one in result["channels"])


def _toldOfFailures(folders: Mapping[str, str]) -> str:
    """Return a text that names the failed tasks in these folders and explains what happens to them."""
    failed = [name for name, folder in folders.items() if claims.failuresOf(folder)]
    return ((f" Failed: {', '.join(failed)} (the tracebacks are in their folders). Another node tries them once "
               "more. To try them again on this node, use --retry or retry=True." if failed else
               ""))


def _doneHere(simulation: Any, ns: float, seconds: float, seed: int) -> Dict[str, Any]:
    """Return what a result records about the process that calculated it. ``ns`` is the number of
    nanoseconds that this process computed."""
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
    """Return a record in a form that JSON can store. A number that is not finite becomes ``null``."""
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
# The command protonica calibrate
# ---------------------------------------------------------------------------

_EXAMPLE = """\
# Settings for a calibration with the command: protonica calibrate THIS_FILE
# The keys are the arguments of protonica.calibration.CalibrationCampaign. Paths are relative to this file.

directory = "my_calibration"                      # output directory (default: the name of this file)
forcefieldFiles = ["my_ff.xml", "tip3p.xml"]      # constant-pH force field and water
forcefield = "my_ff"                              # its name in the table
structures = ["ASP", "CYS", "GLU", "HIS", "LYS", "TYR"]      # bundled compounds, which also include "NTERM" and "CTERM"
protocol = "production"                           # or "standard", or "quick" for a test. To change single values, use:
# protocol = {preset = "production", numWindows = 32}
temperature = 298.15                              # K
pressure = 1.0                                    # bar (with false, the boxes keep their initial volume)
ionicStrength = 0.0                               # mol/L

# For your own compounds, use this instead of the list above:
# [structures]
# XYZ = "ACE-XYZ-NME.pdb"
# TAIL = {file = "Ac-AAXAA-OH.pdb", residues = ["3"], termini = true}

# [pKas]                                          # for residues without a pKa in Protonica
# XYZ = 4.5

# [solvation]                                     # in nm and ps
# padding = 1.2
# waterModel = "tip4pew"                          # box for water with four sites, such as OPC
"""


def _settingsFrom(path: str) -> Dict[str, Any]:
    """Read the arguments of a campaign from a settings file."""
    with open(path, "rb") as file:
        try:
            given = tomllib.load(file)
        except ValueError as error:                                  # TOMLDecodeError or UnicodeDecodeError
            raise ValueError(f"{path} is not a valid settings file (TOML): {error}") from None
    known = {"directory", "structures", "forcefieldFiles", "protocol", "neutralize", "temperature", "pressure", "ionicStrength",
             "solvation", "pKas", "hydrogenDefinitions", "forcefield", "waterModel", "model", "seed"}
    unknown = sorted(set(given) - known)
    if unknown:
        raise ValueError(f"{path} contains unknown settings: {', '.join(unknown)}. The possible settings are "
                         f"{', '.join(sorted(known))}.")
    missing = [key for key in ("structures", "forcefieldFiles") if key not in given]
    if missing:
        raise ValueError(f"{path} must contain {' and '.join(missing)}.")
    folder = os.path.dirname(os.path.abspath(path))

    def beside(name: Any) -> Any:
        """Return the path that a name in the settings file stands for. It is relative to the
        settings file. If there is no such file, the name can belong to a file of OpenMM or
        Protonica."""
        if not isinstance(name, str) or os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name) if isinstance(name, str) else name
        theirs = _theirs(name)
        if theirs is None:
            raise ValueError(f"{path}: the file {os.path.join(folder, name)} does not exist. Paths are relative "
                             "to the settings file.")
        return theirs if os.path.exists(name) else name              # a file with this name in the working directory is not used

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
            raise ValueError(f"{path}: [protocol] contains unknown fields: {', '.join(sorted(set(own) - fields))}. "
                             f"The fields are preset and {', '.join(sorted(fields))}.")
        given["protocol"] = CalibrationProtocol.preset(preset, **own)
    return given


def _localRank() -> int:
    """Return the rank of this process on its node, as set by the launchers of MPI and SLURM."""
    for name in ("OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID", "MPI_LOCALRANKID", "PMI_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK"):
        if os.environ.get(name, "").isdigit():
            return int(os.environ[name])
    return 0


def _numRanks() -> int:
    """Return the number of processes that were launched together, including this one."""
    return max([int(os.environ[name]) for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE", "SLURM_NTASKS")
                if os.environ.get(name, "").isdigit()], default=1)


def _gpuPlatform() -> mm.Platform:
    """Return the fastest platform on which a GPU can be selected by its number."""
    platforms = [mm.Platform.getPlatform(index) for index in range(mm.Platform.getNumPlatforms())]
    platforms = [platform for platform in platforms if "DeviceIndex" in platform.getPropertyNames()]
    if not platforms:
        raise ValueError("--gpus-per-node: OpenMM has no GPU platform on this machine.")
    return max(platforms, key=lambda platform: platform.getSpeed())


def _printPlan(campaign: CalibrationCampaign) -> None:
    """Print the tasks and the time that they take, as far as it is known."""
    protocol, own = campaign.protocol, campaign._record["settings"]["solvation"]
    steps = protocol.numWindows * (protocol.equilibrationSteps + protocol.numSamples * protocol.sampleInterval)
    ns = steps * own.get("timestep", 0.002) * 1e-3
    print(f"\n━━━ {campaign.directory}: {len(campaign.tasks)} tasks of {_long(ns)}, "
          f"{_long(ns * len(campaign.tasks))} in total ━━━")
    print(f"  {campaign._conditions()}")
    for task in campaign.tasks:
        print(f"  {task.index:3d}  {task}")
    print(f"\n  Each task has {protocol.numWindows} windows of "
          f"{protocol.numSamples * protocol.sampleInterval * own.get('timestep', 0.002) * 1e-3:.3g} ns, with "
          f"{protocol.equilibrationSteps * own.get('timestep', 0.002):.3g} ps of equilibration before each "
          "window. A task that was stopped continues after its last finished window.")
    speeds = [one.nsPerDay for one in campaign.getStatus() if one.state in ("done", "running") and math.isfinite(one.nsPerDay)]
    if speeds:
        speed = float(np.median(speeds))
        print(f"  At the speed of the tasks so far ({speed:,.0f} ns/day), a task takes "
              f"{_hours(ns / speed * 24.0)}, and all tasks together take "
              f"{_hours(ns / speed * 24.0 * len(campaign.tasks))} on one GPU.")
    else:
        print("  The expected time is shown here as soon as a task has started.")


def main(argv: Optional[Sequence[str]] = None, prog: str = "python -m protonica.calibration") -> int:
    """Run the command ``protonica calibrate``.

    Usage: ``protonica calibrate SETTINGS [--plan] [--status] [--validate] [--task N] [--retry]
    [--platform P] [--gpus-per-node N] [--output F]``."""
    parser = argparse.ArgumentParser(
        prog=prog, description="Calibrate reference energies with the settings in a file. The work is divided "
                               "into tasks that any number of processes can share. Start one process for each "
                               "GPU, and start it again after a job was stopped.")
    parser.add_argument("settings", nargs="?", metavar="SETTINGS", help="settings file (TOML, --example prints one), or the "
                                                                        "directory of an existing campaign")
    parser.add_argument("--example", action="store_true", help="print an example of a settings file")
    parser.add_argument("--plan", action="store_true", help="create the campaign and list its tasks without running "
                                                            "them")
    parser.add_argument("--status", action="store_true", help="show the progress of the tasks without running them")
    parser.add_argument("--validate", action="store_true", help="also titrate the compounds with the finished table")
    parser.add_argument("--task", type=int, metavar="N", help="run only this task")
    parser.add_argument("--retry", action="store_true", help="also run the tasks that failed")
    parser.add_argument("--platform", metavar="NAME", help="the OpenMM platform (default: the fastest)")
    parser.add_argument("--gpus-per-node", type=int, metavar="N", help="number of GPUs on the node, if several processes on it "
                                                                       "should share them")
    parser.add_argument("--output", metavar="FILE", help="also write the table to this file")
    args = parser.parse_args(argv)
    if args.example:
        print(_EXAMPLE, end="")
        return 0
    if args.settings is None:
        parser.error("the settings file is missing (--example prints one)")
    def ended(*_: Any) -> None:
        # If the scheduler ends the job, the task is given back, so that the next job can continue
        # it at once. The signal can come twice, and the second one is ignored.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sys.exit(143)
    before = signal.signal(signal.SIGTERM, ended)
    try:
        settings = {"directory": args.settings} if os.path.isdir(args.settings) else _settingsFrom(args.settings)
        if args.status and not os.path.exists(os.path.join(settings["directory"], "campaign.json")):
            raise ValueError(f"There is no campaign in {settings['directory']} yet. Create it with --plan, or "
                             "start a run.")
        campaign, table = CalibrationCampaign(**settings), None
        if args.task is not None and not 0 <= args.task < len(campaign.tasks):
            raise ValueError(f"--task {args.task}: the tasks are numbered from 0 to {len(campaign.tasks) - 1}.")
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
                    print("The compounds are titrated when all tasks are done. Start this command again at that "
                          "time.")
            except (RuntimeError, mm.OpenMMException) as error:      # a problem of this node or of its GPU
                print(f"error: {error}", file=sys.stderr)
                return 0 if _numRanks() > 1 else 1                   # mpirun ends all processes as soon as one of them ends with an error
            if table is None:
                if args.output:
                    print(f"{args.output} is not written yet, because the table is only complete when all tasks "
                          "are done.")
                if any(claims.failuresOf(campaign._folder(task)) for task in campaign._missing()):
                    return 0 if _numRanks() > 1 else 1
        elif not campaign._missing():
            table = campaign.getReferenceEnergies()
        if args.status:
            campaign.printStatus()
        elif table is not None:                                      # the results of the titrations were already printed
            campaign._printTasks(sys.stdout)
        if table is not None:
            print("\nThe table" + ("" if table.waterDensity is None else
                     f", for {table.waterDensity:.2f} water molecules per nm^3 (the values above belong to the "
                     "density of their own box)") + ":")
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
        print("\nStopped. The task is released, and the next start continues after its last finished window.", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, before)
    return 0

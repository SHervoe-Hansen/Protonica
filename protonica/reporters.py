"""
reporters.py: Reporters for the pH and the protonation states of a simulation.

A trajectory file stores the coordinates and the box of each frame, together with a step and a time.
It does not store the pH at which the frame was sampled or the protonation states of the titratable
residues. In constant-pH MD both can change along a trajectory. The states change in the titration
sweeps. In pH replica exchange the pH changes with every swap, so the file of a replica contains
frames from all the pH values that the replica visited. The step of a frame does not help to find
the pH and the states afterwards. The XTC and DCD writers of OpenMM number the frames by their count
times the report interval, and not by the simulation step.

This module has two reporters that record this information. Each of them writes a log in the format
of :mod:`protonica.io`.

:class:`ProtonationReporter` writes a *protonation log*. Every ``reportInterval`` steps it adds one
record with the step and the time of the simulation, the pH and the state of every titratable
residue. The titration curves are computed from this log (:mod:`protonica.analysis`).

:class:`FrameLogReporter` wraps the reporter that writes the trajectory. In the same call that writes
a frame, it adds one record to a *frame log* next to the trajectory. The record contains the step
and the time of the simulation, the pH and the state of every titratable residue at the moment when
the frame was written. Record ``i`` always describes frame ``i``, whatever the report interval is
and however the trajectory was written. A frame log has the same format as a protonation log, but
its header marks it as a frame log (:data:`~protonica.io.FRAME_LOG_FORMAT`). :mod:`protonica.demux`
reads it to sort the frames of a replica-exchange run by pH.

A protonation log that is written at the interval of the trajectory cannot replace a frame log. Its
records belong to simulation steps, and the frames of a trajectory file do not contain these steps.
The two files match only as long as both reporters were attached and continued together.

This software is part of the Protonica project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi

Institution: The University of Osaka

Copyright (c) 2025 Stefan Hervø-Hansen, Nobuyuki Matubayasi.
All rights reserved.

License: MIT License
See the LICENSE file for details.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

For citation details, see the `CITATION` file in the root directory.
"""
__author__ = "Stefan Hervø-Hansen"

import errno
import math
import os
import weakref
from typing import Any, Callable, Optional

from ._quantities import checkedCount, inUnit
from .io import (FRAME_LOG_FORMAT, PROTONATION_LOG_FORMAT, CpHMDLogWriter, _names_no_file,
                 _no_file_reason, _sameResidues, isFrameLog, iterRecords, readHeader)
from ._warnings import warnTheScript

__all__ = ["ProtonationReporter", "FrameLogReporter"]


def _recordOf(simulation: Any, state: Any) -> dict:
    """Return the content of a log record: step, time, pH and the state of every titratable site.

    Raises an error if the pH of the simulation is not set."""
    from openmm import unit

    return dict(
        step=int(simulation.currentStep),
        time=float(state.getTime().value_in_unit(unit.picosecond)),
        pH=float(simulation.pH),
        states={str(site.residueIndex): int(site.currentState) for site in simulation.titrationSites},
    )


def _offsetsOf(simulation: Callable[[], Any]) -> Callable[[Any], float]:
    """
    Return a function that calculates the box offset of a simulation for one of its States.

    The box offset is the number of pH units by which the pKa values of a run are too high because
    of its box (:func:`protonica.calibration.boxOffset`). It depends on the current volume of the
    box, so it is calculated for each State. The function returns NaN if the offset is not known.
    The argument ``simulation`` is a weak reference to the simulation.
    """
    from openmm import unit
    from .calibration._box import _boxOfRun

    box, _ = _boxOfRun(simulation())
    if box is None:
        return lambda state: math.nan
    return lambda state: box.offset(state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3), simulation().temperature)


def _requireCpHSimulation(simulation: Any, reporter: str) -> None:
    """Check that an object is a constant-pH simulation and that its pH is set.

    Raises a ``TypeError`` if it is not a constant-pH simulation. If the pH is not set, the
    ``AttributeError`` from reading it is passed on."""
    for needed in ("titrationSites", "_buildLogHeader"):
        if not hasattr(simulation, needed):
            raise TypeError(f"{reporter} records the pH and the protonation states of a CpHSimulation, but "
                            f"{type(simulation).__name__} has none.")
    try:
        simulation.pH                                   # noqa: B018 (raises if the pH is not set yet)
    except AttributeError:
        if "pH" in dir(simulation):
            raise                                       # a CpHSimulation whose pH is not set
        raise TypeError(f"{reporter} records the pH and the protonation states of a CpHSimulation, but "
                        f"{type(simulation).__name__} has no pH.") from None


def _prepareLogFile(path: str, kind: str, append: bool) -> None:
    """
    Check the path of a log when its reporter is created.

    With ``append=True`` the log must already exist. Otherwise an existing log is removed, in the
    same way as the OpenMM reporters start their files again.

    If the path is a symbolic link, the link is kept. The file it points to is removed, and the new
    log is written through the link. Devices and pipes are refused. A log is read back while it is
    written, which does not work with them, and removing one could do damage. An empty path is also
    refused. The same applies to a path that ends in a separator, in ``.`` or in ``..``, because the
    log would get a different name than the one that was given. An existing log that is
    write-protected is kept, as with the OpenMM reporters, and the new log is refused.
    """
    if os.path.isdir(path):
        raise IsADirectoryError(f"The {kind} '{path}' is a directory.")
    if _names_no_file(path):
        raise ValueError(f"The {kind} {path!r} is not a valid file name, because {_no_file_reason(path)}.")
    if os.path.exists(path) and not os.path.isfile(path):
        raise ValueError(f"The {kind} '{path}' is not a regular file. A log is read again while it is written, "
                         "which is not possible with a device or a pipe.")
    if append:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"The {kind} '{path}' does not exist, but append=True continues an existing "
                                    "one."
                                    + (" A trajectory that was written without a frame log cannot get one later. "
                                       "Start another trajectory with its own frame log." if kind == "frame log" else
                                       ""))
    elif os.path.isfile(path):
        if not os.access(path, os.W_OK):
            raise PermissionError(errno.EACCES, f"The {kind} is write-protected, but a new log would replace it. "
                                                "Give the new log another name, or remove the protection", path)
        os.remove(os.path.realpath(path))


def _newLog(path: str, header: dict, kind: str, sync: bool) -> CpHMDLogWriter:
    """
    Start the log of a reporter that was created without ``append=True``.

    An older file at the path was already removed when the reporter was created. If a file exists
    now, it was written after that. This happens when another reporter with the same path has
    started its log first. That log is not overwritten. An error is raised instead, before the
    simulation takes a step.

    If this reporter cannot finish creating its log, for example because the disk is full or because
    it is interrupted, the incomplete file is removed. The reporter can then try again.
    """
    try:
        return CpHMDLogWriter.create(path, header, overwrite=False, sync=sync)
    except FileExistsError:
        # A relative path refers to the working directory of the process, which may have changed
        # since the reporter was created. The path is not converted to an absolute one at that
        # point. The XTCReporter of OpenMM opens its trajectory by name at the first frame, and a
        # frame log belongs next to its trajectory.
        moved = (("" if os.path.isabs(path) else
                    " The other possible reason is that the working directory of the process has changed since "
                    f"then. '{path}' is a relative path, so the file is the one in the current directory."))
        raise FileExistsError(
            f"The {kind} '{path}' already exists, although this reporter removed an existing file when it was "
            "created. The most likely reason is that another reporter writes to the same file. Two reporters "
            f"would overwrite each other's records, so give each reporter its own file.{moved}") from None


def _headerToContinue(path: str, kind: str) -> dict:
    """
    Read the header of a log that is continued with ``append=True``.

    The header is read before the log is opened for writing. Opening the log removes an incomplete
    record that a killed run may have left at the end, and a file that is refused should not be
    changed. A file that is not a log at all is refused here, with its name in the error message.
    """
    if os.path.getsize(path) == 0:
        raise ValueError(f"'{path}' is empty, so there is no {kind} to continue. An empty file remains if the "
                         "header of a log was never written. Start a new log.")
    try:
        return readHeader(path)
    except (EOFError, ValueError) as error:
        raise ValueError(f"'{path}' cannot be continued as a {kind}. It was not written by Protonica, or its "
                         f"header is damaged ({error}).") from None


class ProtonationReporter:
    """
    Write the protonation states of a constant-pH simulation to a log at regular intervals.

    It is used in the same way as OpenMM's reporters::

        from protonica.reporters import ProtonationReporter

        simulation.reporters.append(ProtonationReporter("states.pro", 500))
        simulation.run(1_000_000)

    Every ``reportInterval`` steps, one record is added to the log. The record contains the step and
    the time of the simulation, the solution pH and the state of every titratable site. If the box
    offset is known, it is recorded as well. This is the number of pH units by which the pKa values
    of the run are too high because of its box (:func:`protonica.calibration.boxOffset`).

    In :meth:`~protonica.cphsimulation.CpHSimulation.run` a reporter writes before the sweep of its
    step. A record therefore contains the states in which the dynamics up to that step were run, and
    it describes the same instant as a trajectory frame that is written at that step.

    If ``reportInterval`` is equal to the ``titrationInterval`` of the simulation, there is one
    record for every sweep, and the titration curves are computed from these records
    (:class:`~protonica.analysis.TitrationCurves`). The first record then contains the states from
    the start of the run. The states after the last sweep are not in the log, but the simulation and
    its checkpoints contain them. Anything that runs before the reporter is appended, such as an
    equilibration, is not recorded.

    The log has the crash-safe format of :mod:`protonica.io`. Every record is passed to the
    operating system before :meth:`report` returns, so the log of a killed run can be read up to its
    last complete record. With ``sync`` (the default) the record is also on the disk by then.

    Parameters
    ----------
    file : str or path-like
        The log to write.
    reportInterval : int
        The number of steps between two records.
    append : bool, default=False
        Continue an existing log. It must belong to the same titratable sites. With ``False``, an
        existing file is replaced when the reporter is created, as the OpenMM reporters do. If
        ``file`` is a symbolic link, the file it points to is replaced. If the run was restarted
        from an older checkpoint, some steps are already in the log. The log is then continued with
        a warning, and it contains these steps twice.
    systemName : str, optional
        A label that is stored in the header of the log. The default is ``"Protonica"``. It is only
        used for a new log.
    ionicStrength : openmm.unit.Quantity or float, optional
        The ionic strength (a bare number is in mol/L). It is stored in the header as metadata, and
        the default is 0. It is only used for a new log.
    sync : bool, default=True
        Call ``fsync`` after every record, so that it survives a crash of the machine as well as one
        of the process. With one record per titration sweep the cost is not noticeable.

    Attributes
    ----------
    path : str
        The path of the log.
    reportInterval : int
        The number of steps between two records.
    writer : CpHMDLogWriter or None
        The open log. It is ``None`` until the simulation first asks the reporter when its next
        record is due, and again after :meth:`close`.

    Raises
    ------
    TypeError
        If ``reportInterval`` is not a whole number.
    ValueError
        If ``reportInterval`` is less than one.
    FileNotFoundError
        If ``append`` is set and ``file`` does not exist.
    IsADirectoryError, ValueError
        If ``file`` is a directory, or something else that is not a regular file (a device, a pipe).
    PermissionError
        If ``append`` is not set and the existing log is write-protected. The log is kept.

    Notes
    -----
    The simulation must be a :class:`~protonica.cphsimulation.CpHSimulation` whose pH is set. The
    log is opened when the simulation first asks the reporter when its next record is due. This
    happens before the simulation takes a step, so a run that cannot be recorded stops there and not
    after ``reportInterval`` steps.

    Use one reporter for each simulation and one log for each reporter. Two reporters with the same
    file would overwrite each other's records. If both start a new log, the second one is refused
    with a ``FileExistsError`` when the simulation first asks it for its next record. A new reporter
    can also be created for a log that another reporter is still writing. It then replaces that log,
    or writes into it with ``append=True``. The writer that finds its file changed or removed raises
    an error at its next record (:meth:`CpHMDLogWriter.append
    <protonica.io.CpHMDLogWriter.append>`).

    ``reportInterval`` does not have to be a multiple of the ``titrationInterval`` of the
    simulation. The states change only in a sweep, so the records between two sweeps repeat the same
    states. This does no harm, but it adds no information.

    If the user assigns a new pH during a run, the first record after that contains the new pH, but
    its states were sampled at the old pH. Leave this record out of an analysis. The burn-in of
    :class:`~protonica.analysis.TitrationCurves` does this if each pH is assigned only once. It
    leaves out the first records at each pH, but not the first records after each assignment.

    If the simulation goes back to an earlier step while the log is open (``loadCheckpoint()``,
    ``loadState()``), the steps from there on are recorded a second time. A warning is given at the
    first of them.

    Reporters are called at simulation steps. Sweeps without any dynamics between them
    (:meth:`~protonica.cphsimulation.CpHSimulation.titrate` in a loop) are therefore not recorded,
    but the user can call :meth:`report` after each of them.
    """

    def __init__(self, file: Any, reportInterval: int, append: bool = False, *,
                 systemName: Optional[str] = None, ionicStrength: Any = None,
                 sync: bool = True) -> None:
        self.path = os.fspath(file)
        self.reportInterval = checkedCount(reportInterval, "reportInterval", least=1, of=" of steps")
        self._append = bool(append)
        self._system_name = systemName
        self._ionic_strength_M = inUnit(ionicStrength, "molar", "ionicStrength", optional=True)
        self._sync = bool(sync)
        self._simulation: Any = None                    # weak reference to the simulation of this reporter
        self._last_step: Optional[int] = None           # step of the last record in the log
        self._seen_step: Optional[int] = None           # step of the simulation at the last call
        self._set_back = False                          # whether the simulation went back since the last record
        self._said_twice = False                        # whether the warning about repeated steps was given
        self.writer: Optional[CpHMDLogWriter] = None
        self._offset: Callable[[Any], float] = lambda state: math.nan            # see _offsetsOf
        _prepareLogFile(self.path, "protonation log", self._append)

    # ------------------------------------------------------------------ the reporter protocol

    def describeNextReport(self, simulation: Any) -> Any:
        """
        Return the number of steps until the next record is due.

        The record needs no positions, velocities, forces or energies from the State. The log is
        opened here at the first call. A simulation that cannot be recorded, because it is not a
        constant-pH simulation or because its pH is not set, is therefore refused before it takes a
        step.
        """
        if self.writer is None or self._simulation is None or self._simulation() is not simulation:
            self._open(simulation)
        self._see(int(simulation.currentStep))
        steps = self.reportInterval - simulation.currentStep % self.reportInterval
        return (steps, False, False, False, False, None)

    def _see(self, step: int) -> None:
        """Store the current step and check whether the simulation went back since the last call.

        It goes back when a checkpoint or a state is loaded, or when the step count is assigned."""
        if self._seen_step is not None and step < self._seen_step:
            self._set_back = True
        self._seen_step = step

    def report(self, simulation: Any, state: Any) -> None:
        """
        Append the record of this step to the log.

        Parameters
        ----------
        simulation : CpHSimulation
            The simulation to report on.
        state : openmm.State
            Its current state, as OpenMM passes it to the reporters.

        Raises
        ------
        AttributeError
            If the pH of the simulation is not set. Nothing is written in this case.
        TypeError
            If ``simulation`` is not a :class:`~protonica.cphsimulation.CpHSimulation`.
        ValueError
            At the first record of a continued log (``append=True``), if the log was not written for
            the titratable sites of this simulation or if it is a frame log.
        RuntimeError
            If the log was changed, cut, removed or replaced by something else since the last record
            of this reporter (:meth:`CpHMDLogWriter.append <protonica.io.CpHMDLogWriter.append>`).
        """
        if self.writer is None or self._simulation is None or self._simulation() is not simulation:
            self._open(simulation)
        record = {**_recordOf(simulation, state), "boxOffset": self._offset(state)}
        step = record["step"]
        self._see(step)
        # If the simulation goes back to an earlier step while the log is open, some steps are
        # written twice. _open() warns about this only when it opens an existing log. Two records at
        # the same step are not enough to detect it, because calling report() after each titrate()
        # in a loop writes such records on purpose.
        before = self._last_step
        twice = (before is not None and not self._said_twice
                 and (step < before or (step == before and self._set_back)))
        self.writer.append(**record)
        self.writer.flush()
        self._last_step, self._set_back = step, False
        if twice:
            # The warning is given after the record is written. If warnings are treated as errors,
            # the run stops here with this record in the log, and it can be continued from there.
            self._said_twice = True
            warnTheScript(
                f"'{self.path}' contains a record at step {before}, but this simulation now writes one at step "
                f"{step}. The simulation went back to an earlier step while the log was open, through "
                "loadCheckpoint(), loadState() or a new value of its step count. The log will contain the steps "
                "from here on twice, so a step no longer identifies a record.")

    def close(self) -> None:
        """Close the log. Calling it again has no effect, and a later report reopens the log and
        continues it."""
        # The reporter drops the writer before closing it. A writer is closed even if its close()
        # raises an error, and if the reporter kept it, every record of the next run would be
        # refused.
        writer, self.writer = self.writer, None
        if writer is not None:
            writer.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:                               # interpreter shutdown, nothing left to do
            pass

    # ------------------------------------------------------------------ opening the log

    def _open(self, simulation: Any) -> None:
        """Create the log, or open the existing one to continue it.

        A reporter works for one simulation only, and another simulation is refused."""
        if self._simulation is not None and self._simulation() is not simulation:
            raise ValueError(
                f"This ProtonationReporter already writes '{self.path}' for another simulation, but a log can "
                "only contain the records of one. Give each simulation its own reporter and its own file.")
        _requireCpHSimulation(simulation, "ProtonationReporter")
        self._offset = _offsetsOf(weakref.ref(simulation))
        header = simulation._buildLogHeader(
            self._system_name if self._system_name is not None else "Protonica",
            self._ionic_strength_M if self._ionic_strength_M is not None else 0.0)
        last_step = None
        earlier = False
        if not self._append:
            writer = _newLog(self.path, header, "protonation log", self._sync)
        else:
            # All checks that can refuse the log are made on its header, before the log is opened
            # for writing. Opening the log removes an incomplete record at its end.
            existing = _headerToContinue(self.path, "protonation log")
            if isFrameLog(existing):
                raise ValueError(f"'{self.path}' is a frame log, which belongs to a trajectory "
                                 "(FrameLogReporter), so it cannot be continued as a protonation log.")
            if existing["format"] != PROTONATION_LOG_FORMAT:
                raise ValueError(f"'{self.path}' has the format {existing['format']!r} and not that of a "
                                 f"protonation log ({PROTONATION_LOG_FORMAT!r}), so it cannot be continued as one.")
            if not _sameResidues(existing["residues"], header["residues"]):
                raise ValueError(f"The protonation log '{self.path}' was written for other titratable residues "
                                 "than those of this simulation.")
            writer = CpHMDLogWriter.openExisting(self.path, sync=self._sync)
            try:
                for record in iterRecords(self.path, statesAsDict=False):
                    last_step = int(record["step"])
            except BaseException:
                writer.close()
                raise
            earlier = last_step is not None and last_step > int(simulation.currentStep)
        self.writer = writer
        self._last_step = last_step
        self._simulation = weakref.ref(simulation)
        self._append = True                             # after close() the log is reopened and continued
        if earlier:
            # The warning is given after the log is opened. If warnings are treated as errors, the
            # run stops here, and the warning is not repeated when it is run again.
            self._said_twice = True
            warnTheScript(
                f"'{self.path}' ends with a record at step {last_step}, but this simulation continues from the "
                f"earlier step {int(simulation.currentStep)}, probably because it was restarted from an older "
                "file. The log will contain the steps from there on twice, so a step no longer identifies a "
                "record.")


class FrameLogReporter:
    """
    Write a trajectory through another reporter and log the pH and protonation states of each frame.

    Use it in place of the trajectory reporter that it wraps::

        from openmm import app
        from protonica.reporters import FrameLogReporter

        simulation.reporters.append(FrameLogReporter(app.XTCReporter("replica_03.xtc", 5000),
                                                     "replica_03.frames.pro"))

    The wrapped reporter decides when a frame is due and writes it as usual. For each frame, one
    record is added to the frame log. It contains the step and the time of the simulation, the pH
    and the current state of every titratable residue. These are the states in which the coordinates
    of the frame were sampled. At a step with a titration sweep, they are the states *before* that
    sweep.

    The record is passed to the operating system before :meth:`report` returns. If a run is killed,
    its trajectory and its log therefore have the same length (see ``append`` for the one
    exception).

    Parameters
    ----------
    reporter : reporter
        The reporter that writes the trajectory. It can be the ``XTCReporter`` or the
        ``DCDReporter`` of OpenMM, or any other object with the methods ``describeNextReport`` and
        ``report``.
    file : str or path-like
        The frame log to write. By convention it has the name of the trajectory with ``.frames.pro``
        in place of the extension. :mod:`protonica.demux` looks for it under this name.
    append : bool, default=False
        Continue an existing frame log, as ``append=True`` continues the trajectory in the wrapped
        reporter. Give both reporters the same value. With ``False``, an existing file is replaced,
        as the wrapped reporter replaces its trajectory. If ``file`` is a symbolic link, the file it
        points to is replaced. Anything that is not a regular file is refused.

        When an XTC file is continued, its frames are counted first. If a run was killed after it
        wrote a frame but before it wrote the record, the file has more frames than the log has
        records. The log is then filled up with records that mark these frames as unknown
        (:func:`~protonica.io.isVoidRecord`), and a warning is given. If the file has fewer frames
        than the log has records, or if it ends in an incomplete frame, a ``ValueError`` explains
        what to do.
    systemName : str, optional
        A label that is stored in the header of the log. The default is ``"Protonica"``. It is only
        used for a new log.
    ionicStrength : openmm.unit.Quantity or float, optional
        The ionic strength (a bare number is in mol/L). It is stored in the header as metadata, and
        the default is 0. It is only used for a new log.
    sync : bool, default=False
        Call ``fsync`` after every record, so that it survives a crash of the machine as well as one
        of the process. This is slower and rarely useful, because the trajectory is not written that
        way either.
    trajectory : str or path-like, optional
        The trajectory file that ``reporter`` writes. It is only needed to count the frames with
        ``append=True``. For the ``XTCReporter`` of OpenMM it is found automatically.

    Attributes
    ----------
    path : str
        The path of the frame log.
    writer : CpHMDLogWriter or None
        The open log. It is ``None`` until the simulation first asks the reporter when its next
        frame is due, and again after :meth:`close`.

    Notes
    -----
    The simulation must be a :class:`~protonica.cphsimulation.CpHSimulation`. Its pH
    (:attr:`~protonica.cphsimulation.CpHSimulation.pH`) must be set before it takes a step with the
    reporter attached. In replica exchange, :class:`~protonica.replica_exchange.PHReplicaExchange`
    sets it.

    A frame with an unknown pH could not be sorted afterwards. The run is therefore refused before
    its first step if the pH is not set, and :meth:`report` raises an error instead of writing such
    a frame. If some MD runs before the pH is set, such as an equilibration, attach the reporter
    after it.
    """

    def __init__(self, reporter: Any, file: str, *, append: bool = False,
                 systemName: Optional[str] = None, ionicStrength: Optional[float] = None,
                 sync: bool = False, trajectory: Optional[str] = None) -> None:
        for method in ("describeNextReport", "report"):
            if not callable(getattr(reporter, method, None)):
                raise TypeError(f"reporter must be a trajectory reporter with a {method} method, "
                                f"got {type(reporter).__name__}.")
        self._reporter = reporter
        self.path = os.fspath(file)
        self._append = bool(append)
        self._system_name = systemName
        self._ionic_strength_M = inUnit(ionicStrength, "molar", "ionicStrength", optional=True)
        self._sync = bool(sync)
        if trajectory is None:
            # The XTCReporter of OpenMM stores its file name here. If a reporter does not, its
            # trajectory is not checked.
            trajectory = getattr(reporter, "_fileName", None)
        self._trajectory = os.fspath(trajectory) if isinstance(trajectory, (str, os.PathLike)) else None
        self.writer: Optional[CpHMDLogWriter] = None
        self._offset: Callable[[Any], float] = lambda state: math.nan            # see _offsetsOf
        continues = getattr(reporter, "_append", None)      # the OpenMM reporters store the argument here
        if continues is not None and bool(continues) != self._append:
            raise ValueError(
                f"The trajectory reporter has append={bool(continues)}, but its frame log '{self.path}' has "
                f"append={self._append}. " + ("The records of the existing frames would be lost" if continues else
                   "The log would keep the records of frames that no longer exist")
                + ". Use the same value for both."
                + (" If the trajectory was written without a frame log, start another trajectory with a new "
                   "frame log." if continues else
                   ""))
        # The wrapped reporter starts a new trajectory, so the log of an earlier run would describe
        # frames that no longer exist. It is removed here and not at the first frame.
        _prepareLogFile(self.path, "frame log", self._append)

    # ------------------------------------------------------------------ the reporter protocol

    def describeNextReport(self, simulation: Any) -> Any:
        """
        Return when the next frame is due and what it needs, as given by the wrapped reporter.

        The frame log is opened here at the first call, which is before the simulation takes a step.
        If the log cannot be written or continued, or if the simulation cannot be recorded, the run
        stops there and not at its first frame.
        """
        if self.writer is None:
            self._open(simulation)
        return self._reporter.describeNextReport(simulation)

    def report(self, simulation: Any, state: Any) -> None:
        """
        Write a frame through the wrapped reporter and append its record to the frame log.

        Parameters
        ----------
        simulation : CpHSimulation
            The simulation to report on.
        state : openmm.State
            Its current state, as OpenMM passes it to the reporters.

        Raises
        ------
        AttributeError
            If the pH of the simulation is not set. Nothing is written in this case.
        TypeError
            If ``simulation`` is not a :class:`~protonica.cphsimulation.CpHSimulation`.
        ValueError
            At the first frame of a continued log (``append=True``), if the log does not fit its
            trajectory or this simulation (see ``append``).
        RuntimeError
            If the log was changed, cut, removed or replaced by something else since the last record
            of this reporter (:meth:`CpHMDLogWriter.append <protonica.io.CpHMDLogWriter.append>`).
            The frame of this step has already been written in this case.
        """
        # Everything that the record needs is read before the frame is written. If the pH is not
        # set, the error comes first, and no frame is left without a record.
        if self.writer is None:
            self._open(simulation)
        record = {**_recordOf(simulation, state), "boxOffset": self._offset(state)}
        self._reporter.report(simulation, state)
        self.writer.append(**record)
        self.writer.flush()

    def close(self) -> None:
        """Close the frame log. Calling it again has no effect. The wrapped reporter is not changed."""
        writer, self.writer = self.writer, None         # as in ProtonationReporter
        if writer is not None:
            writer.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:                               # interpreter shutdown, nothing left to do
            pass

    # ------------------------------------------------------------------ opening the log

    def _open(self, simulation: Any) -> None:
        """Create the frame log, or open the existing one so that it matches the trajectory."""
        _requireCpHSimulation(simulation, "FrameLogReporter")
        self._offset = _offsetsOf(weakref.ref(simulation))
        header = simulation._buildLogHeader(
            self._system_name if self._system_name is not None else "Protonica",
            self._ionic_strength_M if self._ionic_strength_M is not None else 0.0,
            FRAME_LOG_FORMAT)

        if not self._append:
            self.writer = _newLog(self.path, header, "frame log", self._sync)
            self._append = True                         # after close() the log is reopened and continued
            return

        # As in ProtonationReporter, the header is checked before the log is opened for writing.
        existing = _headerToContinue(self.path, "frame log")
        if not isFrameLog(existing):
            raise ValueError(f"'{self.path}' is not a frame log (its format is {existing['format']!r}). A "
                             "protonation log cannot be continued as a frame log.")
        if not _sameResidues(existing["residues"], header["residues"]):
            raise ValueError(f"The frame log '{self.path}' was written for other titratable residues than those "
                             "of this simulation.")
        # The trajectory is also checked before the log is opened. If the log does not fit it, the
        # log is refused and stays unchanged, even if it ends in an incomplete record.
        missing = self._framesWithoutRecord()
        writer = CpHMDLogWriter.openExisting(self.path, sync=self._sync)
        if missing:
            try:
                states = {str(site.residueIndex): int(site.currentState)
                          for site in simulation.titrationSites}
                for _ in range(missing):
                    writer.append(step=-1, time=math.nan, pH=math.nan, states=states)
                writer.flush()
            except BaseException:
                writer.close()
                raise
        self.writer = writer
        if missing:
            warnTheScript(
                f"'{self._trajectory}' has {missing} more frame(s) than '{self.path}' has records, because a run "
                "was stopped between writing a frame and its record. These frames are marked as unknown in the "
                "log and will be left out when the frames are sorted by pH.")

    def _framesWithoutRecord(self) -> int:
        """
        Count the frames of the trajectory that have no record in the continued log.

        This is the number of records that must be added to the log. The frames can only be counted
        in an XTC file. For another format, the result is 0.

        A trajectory that ends in an incomplete frame is refused, and so is a trajectory with fewer
        frames than the log has records. The log is only read here, and nothing is written.
        """
        if self._trajectory is None or not self._trajectory.lower().endswith(".xtc"):
            return 0
        from .demux import indexXTC

        index = indexXTC(self._trajectory)
        if index.trailing:
            raise ValueError(
                f"'{self._trajectory}' ends with {index.trailing} bytes of an incomplete frame, because a run was "
                f"killed while writing it. Remove these bytes before you continue (truncate -s {index.end} "
                f"'{self._trajectory}').")
        frames = len(index)
        records = sum(1 for _ in iterRecords(self.path, statesAsDict=False))
        if frames < records:
            raise ValueError(
                f"'{self._trajectory}' has {frames} frames but its frame log '{self.path}' has "
                f"{records} records, so they no longer belong together. Continue both from the "
                f"same run, or start new files.")
        return frames - records

"""
reporters.py: Reporters that record what a trajectory file cannot hold.

A trajectory file stores coordinates, a box, and a step and time per frame. It stores neither the pH
a frame was sampled at nor the protonation states of its titratable residues, and in constant-pH MD
both change along a trajectory: the states at every titration sweep, the pH at every swap of a pH
replica-exchange run, where a replica's file is a patchwork of all the pH values it visited. The
step a frame carries is no way back to them either, since OpenMM's XTC and DCD writers number
frames by their count times the report interval, not by the simulation step.

Two reporters write them down, each to a log in the container of :mod:`protonica.io`.

:class:`ProtonationReporter` writes a *protonation log*: every ``reportInterval`` steps one record
with the simulation's step and time, the pH, and the state of every titratable residue. The
titration curves are computed from it (:mod:`protonica.analysis`).

:class:`FrameLogReporter` wraps the reporter that writes the trajectory and, in the same call that
writes a frame, appends one record to a *frame log* beside it: the simulation step and time, the
pH, and the state of every titratable residue, as they were when the frame was written. Record
``i`` describes frame ``i``, so the pair stays in step whatever the report interval and however the
trajectory was written. The frame log has the format of a protonation log and is marked as a frame
log in its header (:data:`~protonica.io.FRAME_LOG_FORMAT`); :mod:`protonica.demux` reads it to sort
the frames of a replica-exchange run by pH.

A protonation log written at the trajectory's interval is not a substitute. Its records are tied
to steps, which the frames of a trajectory file do not carry, so the two line up only as long as
both reporters were attached, and continued, together.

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
import warnings
import weakref
from typing import Any, Callable, Optional

from ._quantities import checkedCount, inUnit
from .io import (FRAME_LOG_FORMAT, PROTONATION_LOG_FORMAT, CpHMDLogWriter, _names_no_file,
                 _no_file_reason, _sameResidues, isFrameLog, iterRecords, readHeader)

__all__ = ["ProtonationReporter", "FrameLogReporter"]


def _recordOf(simulation: Any, state: Any) -> dict:
    """What a record says of a simulation at the instant a reporter is called: its step, its time,
    its pH and the state of every titratable site. Reading the pH raises if it is not set."""
    from openmm import unit

    return dict(
        step=int(simulation.currentStep),
        time=float(state.getTime().value_in_unit(unit.picosecond)),
        pH=float(simulation.pH),
        states={str(site.residueIndex): int(site.currentState) for site in simulation.titrationSites},
    )


def _offsetsOf(simulation: Callable[[], Any]) -> Callable[[Any], float]:
    """
    What tells for a State of a simulation (a weak reference to it) by how many pH units the run comes out too high in its box
    as it is then (:func:`protonica.calibration.boxOffset`): not a number where that is not known.
    """
    from openmm import unit
    from .calibration._box import _boxOfRun

    box, _ = _boxOfRun(simulation())
    if box is None:
        return lambda state: math.nan
    return lambda state: box.offset(state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3), simulation().temperature)


def _requireCpHSimulation(simulation: Any, reporter: str) -> None:
    """Refuse what is not a constant-pH simulation (``TypeError``), and one whose pH is not set
    (the ``AttributeError`` of reading it)."""
    for needed in ("titrationSites", "_buildLogHeader"):
        if not hasattr(simulation, needed):
            raise TypeError(f"{reporter} records the pH and protonation states of a "
                            f"CpHSimulation; {type(simulation).__name__} has none.")
    try:
        simulation.pH                                   # noqa: B018 (raises if the pH is not set yet)
    except AttributeError:
        if "pH" in dir(simulation):
            raise                                       # a CpHSimulation whose pH is not set
        raise TypeError(f"{reporter} records the pH and protonation states of a "
                        f"CpHSimulation; {type(simulation).__name__} has no pH.") from None


def _prepareLogFile(path: str, kind: str, append: bool) -> None:
    """
    Look at what stands at a log's path when its reporter is made: the file ``append=True``
    continues has to be there, and the one a new log replaces is removed, as OpenMM's reporters
    start theirs anew.

    A path that is a symbolic link stays one. The file it points to is removed and the new log is
    written through the link, into the file an OpenMM reporter would have emptied. What is no file
    is refused: a log is read back while it is written, which a device or a pipe does not allow,
    and removing one would do harm. So is a path that names no file, one that is empty or ends in
    a separator or in ``.`` or ``..``: the log would be made under another name than the one that
    was given. A log that is write-protected is kept, as OpenMM's reporters keep such a file:
    the new log is refused.
    """
    if os.path.isdir(path):
        raise IsADirectoryError(f"The {kind} '{path}' is a directory.")
    if _names_no_file(path):
        raise ValueError(f"The {kind} {path!r} names no file: {_no_file_reason(path)}.")
    if os.path.exists(path) and not os.path.isfile(path):
        raise ValueError(f"The {kind} '{path}' is no regular file. A log is read back while it is "
                         f"written, which a device or a pipe does not allow.")
    if append:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"The {kind} '{path}' does not exist; append=True continues an existing one."
                                    + (" (A trajectory that was written without a frame log cannot be given one: begin "
                                       "another trajectory, with a frame log of its own.)" if kind == "frame log" else ""))
    elif os.path.isfile(path):
        if not os.access(path, os.W_OK):
            raise PermissionError(errno.EACCES, f"The {kind} is write-protected, and a new log would "
                                                f"replace it (give the new log another name, or "
                                                f"lift the protection)", path)
        os.remove(os.path.realpath(path))


def _newLog(path: str, header: dict, kind: str, sync: bool) -> CpHMDLogWriter:
    """
    Start the log of a reporter that was made without ``append=True``.

    What stood at its path was removed when the reporter was made. A file that stands there now
    was put there since, which another reporter given the same file does when it is first asked:
    that log is not written over, and this reporter is refused, before a step is taken. (A log
    that this reporter could not finish creating, on a full disk or when it was interrupted, is
    not left there: the reporter may be asked again.)
    """
    try:
        return CpHMDLogWriter.create(path, header, overwrite=False, sync=sync)
    except FileExistsError:
        # A relative path is read where the process is, now and when the reporter was made. (It
        # is not made absolute when the reporter is: OpenMM's XTCReporter opens its trajectory by
        # its name at the first frame, and a frame log belongs beside its trajectory.)
        moved = "" if os.path.isabs(path) else (
            f" Or the process has changed its directory since the reporter was made: '{path}' is "
            f"a relative path, and the file is that of the directory the process is in now.")
        raise FileExistsError(
            f"A file stands at '{path}', where this reporter is to start its {kind}, and it has "
            f"come there since the reporter was made (which removed what stood there then): "
            f"another reporter given the same file has started its log there, most likely. A log "
            f"has one writer, and two would overwrite each other's records; give each reporter a "
            f"file of its own.{moved}") from None


def _headerToContinue(path: str, kind: str) -> dict:
    """
    The header of the log ``append=True`` continues, read before the log is opened for writing.

    Opening cuts off a record that a killed run left half written, which a file that is then
    refused should be spared. What is no log at all is refused here, by its name.
    """
    if os.path.getsize(path) == 0:
        raise ValueError(f"'{path}' is empty, and no {kind} to continue. (An empty file is what "
                         f"is left of a log whose header was never written; start a new one.)")
    try:
        return readHeader(path)
    except (EOFError, ValueError) as error:
        raise ValueError(f"'{path}' cannot be continued as a {kind}: it is not a log written by "
                         f"Protonica, or its header is damaged ({error}).") from None


def _skippedInWarnings() -> tuple:
    """The directories whose lines a warning is not attributed to: this package's and OpenMM's,
    through which a reporter is called. What is left is the line that ran the simulation."""
    import openmm

    return tuple(os.path.join(os.path.dirname(os.path.abspath(file)), "")
                 for file in (__file__, openmm.__file__))


class ProtonationReporter:
    """
    Write the protonation states of a constant-pH simulation to a log, every ``reportInterval``
    steps.

    It is a reporter like OpenMM's own, and is used like one::

        from protonica.reporters import ProtonationReporter

        simulation.reporters.append(ProtonationReporter("states.pro", 500))
        simulation.run(1_000_000)

    Each report appends one record to the log: the simulation's step and time, its solution pH, the
    state of every titratable site, and by how many pH units the run comes out too high in its box
    (:func:`protonica.calibration.boxOffset`, where that is known), as they stand at that step. In
    :meth:`~protonica.cphsimulation.CpHSimulation.run` a reporter writes before the sweep of its
    step, so a record holds the states the dynamics up to that step ran in, and it describes the
    same instant as a trajectory frame written at that step. The log starts with the states the
    run started from; the states the last sweep left are the simulation's, and a checkpoint's.
    With ``reportInterval`` equal to the simulation's ``titrationInterval`` there is one record
    for every sweep, which is what the titration curves are computed from
    (:class:`~protonica.analysis.TitrationCurves`). What runs before the reporter is appended, an
    equilibration, say, is not recorded.

    The log is the crash-safe container of :mod:`protonica.io`: every record has left the process
    before :meth:`report` returns, so a run that is killed leaves a log that reads up to its last
    whole record, and with ``sync`` (the default) the record is on disk by then as well.

    Parameters
    ----------
    file : str or path-like
        The log to write.
    reportInterval : int
        The number of steps between two records.
    append : bool, default=False
        Continue an existing log, of this simulation's titratable sites. With ``False``, a file at
        ``file`` is replaced when the reporter is made, as OpenMM's reporters replace theirs (if
        ``file`` is a symbolic link, the file it points to). A log that already holds the step
        the simulation continues from (a run restarted from an older checkpoint) is continued all
        the same, with a warning: those steps are then in it twice.
    systemName : str, optional
        A label stored in the log's header (``"Protonica"`` if not given). Only read for a new log.
    ionicStrength : openmm.unit.Quantity or float, optional
        The ionic strength (a bare number is in mol/L), stored in the header as metadata (0 if not
        given). Only read for a new log.
    sync : bool, default=True
        ``fsync`` every record, which makes it survive a crash of the machine and not only of the
        process. At one record per titration sweep the cost is not felt.

    Attributes
    ----------
    path : str
        The log's path.
    reportInterval : int
        The number of steps between two records.
    writer : CpHMDLogWriter or None
        The open log; ``None`` until the simulation first asks when a record is due, and after
        :meth:`close`.

    Raises
    ------
    TypeError
        If ``reportInterval`` is not a whole number.
    ValueError
        If it is less than one.
    FileNotFoundError
        If ``append`` is set and ``file`` does not exist.
    IsADirectoryError, ValueError
        If ``file`` is a directory, or something else that is no regular file (a device, a pipe).
    PermissionError
        If ``append`` is not set and the log that is there is write-protected: it is kept.

    Notes
    -----
    The simulation must be a :class:`~protonica.cphsimulation.CpHSimulation` whose pH is set. The
    log is opened when the simulation first asks when a record is due, which is before it takes a
    step, so a run that could not be recorded stops there and not ``reportInterval`` steps later.
    One reporter serves one simulation, and one log takes the records of one reporter. Two that
    are given the same file would overwrite each other's records. Of two new ones the second is
    refused when the simulation first asks it (``FileExistsError``); one that is made for a log
    another still writes replaces that log, and one that continues it writes into it: the writer
    that then finds its file changed under it, or gone, raises at its next record
    (:meth:`CpHMDLogWriter.append <protonica.io.CpHMDLogWriter.append>`).

    ``reportInterval`` need not be a multiple of the simulation's ``titrationInterval``. The states
    change only in a sweep, so records written between two sweeps repeat each other; nothing is
    wrong with them, and nothing is gained. After a pH assigned by hand, the first record still
    holds states that were sampled at the old pH, under the new one; leave it out of an analysis
    (the burn-in of :class:`~protonica.analysis.TitrationCurves` does, for a pH that is assigned
    once: it leaves out the first records at each pH, not the first after each assignment).

    A simulation set back with the log open (``loadCheckpoint()``, ``loadState()``) records the
    steps from there on a second time, and a warning says so at the first of them.

    Sweeps made with no dynamics between them
    (:meth:`~protonica.cphsimulation.CpHSimulation.titrate` in a loop) are not recorded, a
    reporter being called at steps; :meth:`report` can be called by hand after each of them.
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
        self._simulation: Any = None                    # a weak reference to the one it serves
        self._last_step: Optional[int] = None           # the step of the last record in the log
        self._seen_step: Optional[int] = None           # the step the simulation stood at when last seen
        self._set_back = False                          # whether it has gone back since the last record
        self._said_twice = False                        # whether the warning of steps in it twice was given
        self.writer: Optional[CpHMDLogWriter] = None
        self._offset: Callable[[Any], float] = lambda state: math.nan            # (see _offsetsOf)
        _prepareLogFile(self.path, "protonation log", self._append)

    # ------------------------------------------------------------------ the reporter protocol

    def describeNextReport(self, simulation: Any) -> Any:
        """
        The steps until the next record is due; nothing but the time is needed of the State.

        The log is opened here, the first time the simulation asks: a simulation that cannot be
        recorded (it is not a constant-pH one, or its pH is not set) is refused before it takes a
        step.
        """
        if self.writer is None or self._simulation is None or self._simulation() is not simulation:
            self._open(simulation)
        self._see(int(simulation.currentStep))
        steps = self.reportInterval - simulation.currentStep % self.reportInterval
        return (steps, False, False, False, False, None)

    def _see(self, step: int) -> None:
        """Note the step the simulation stands at, and whether it has gone back since it was last
        seen: a checkpoint or a state was loaded, or the step count assigned."""
        if self._seen_step is not None and step < self._seen_step:
            self._set_back = True
        self._seen_step = step

    def report(self, simulation: Any, state: Any) -> None:
        """
        Append the record of this step to the log.

        Parameters
        ----------
        simulation : CpHSimulation
            The simulation being reported on.
        state : openmm.State
            Its current state, as OpenMM hands it to reporters.

        Raises
        ------
        AttributeError
            If the simulation's pH has not been set. Nothing is written then.
        TypeError
            If ``simulation`` is not a :class:`~protonica.cphsimulation.CpHSimulation`.
        ValueError
            On the first record of a continued log (``append=True``) that was not written for this
            simulation's titratable sites, or that is a frame log.
        RuntimeError
            If the log was written to, cut, removed or replaced by something else since this
            reporter's last record
            (:meth:`CpHMDLogWriter.append <protonica.io.CpHMDLogWriter.append>`).
        """
        if self.writer is None or self._simulation is None or self._simulation() is not simulation:
            self._open(simulation)
        record = {**_recordOf(simulation, state), "boxOffset": self._offset(state)}
        step = record["step"]
        self._see(step)
        # A simulation set back while the log was open writes steps the log already holds. (What
        # _open() says of a log continued from an earlier point, it could not say of this.) A
        # second record at the step of the last one is no sign of it by itself: report() called
        # by hand after every sweep of a loop of titrate() writes such records on purpose.
        before = self._last_step
        twice = (before is not None and not self._said_twice
                 and (step < before or (step == before and self._set_back)))
        self.writer.append(**record)
        self.writer.flush()
        self._last_step, self._set_back = step, False
        if twice:
            # Said after the record is written: where warnings are errors, the run stops here
            # with its record in the log, and goes on from it when it is run again.
            self._said_twice = True
            warnings.warn(
                f"'{self.path}' holds a record at step {before}, and this simulation now "
                f"writes one at step {step}: it was set back with the log open (loadCheckpoint(), "
                f"loadState(), or its step count assigned). Steps are recorded a second time from "
                f"here on: the log will hold them twice, and a step no longer identifies a record.",
                skip_file_prefixes=_skippedInWarnings())

    def close(self) -> None:
        """Close the log. Idempotent; a later report reopens it and continues."""
        # The reporter lets go of the writer first: one whose close() raises is closed all the
        # same, and kept, it would refuse every record of the next run.
        writer, self.writer = self.writer, None
        if writer is not None:
            writer.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:                               # interpreter shutdown: nothing left to do
            pass

    # ------------------------------------------------------------------ opening the log

    def _open(self, simulation: Any) -> None:
        """Create the log, or reopen the one to be continued, for the one simulation it serves."""
        if self._simulation is not None and self._simulation() is not simulation:
            raise ValueError(
                f"This ProtonationReporter writes '{self.path}' for another simulation; a log holds "
                f"the records of one. Give each simulation a reporter and a file of its own.")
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
            # Everything that refuses the log is asked of its header before it is opened for
            # writing, which cuts off a record left half written.
            existing = _headerToContinue(self.path, "protonation log")
            if isFrameLog(existing):
                raise ValueError(f"'{self.path}' is a frame log, which belongs to a trajectory "
                                 f"(FrameLogReporter); it cannot be continued as a protonation log.")
            if existing["format"] != PROTONATION_LOG_FORMAT:
                raise ValueError(f"'{self.path}' has the format {existing['format']!r}, which is "
                                 f"not that of a protonation log ({PROTONATION_LOG_FORMAT!r}); it "
                                 f"cannot be continued as one.")
            if not _sameResidues(existing["residues"], header["residues"]):
                raise ValueError(f"The protonation log '{self.path}' was written for other "
                                 f"titratable residues than this simulation has.")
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
        self._append = True                             # reopened after close(), it continues
        if earlier:
            # Said once the log is open: where warnings are errors the run stops here, and is
            # not told a second time when it is run again.
            self._said_twice = True
            warnings.warn(
                f"'{self.path}' ends with a record at step {last_step}, and this "
                f"simulation continues from step {int(simulation.currentStep)}, before it (it "
                f"was restarted from an earlier point than the log reaches). The steps from "
                f"there on are recorded a second time: the log will hold them twice, and a "
                f"step no longer identifies a record.",
                skip_file_prefixes=_skippedInWarnings())


class FrameLogReporter:
    """
    Write a trajectory through another reporter and log the pH and protonation states of each frame.

    Use it in place of the trajectory reporter it wraps::

        from openmm import app
        from protonica.reporters import FrameLogReporter

        simulation.reporters.append(FrameLogReporter(app.XTCReporter("replica_03.xtc", 5000),
                                                     "replica_03.frames.pro"))

    The wrapped reporter decides when a frame is due and writes it as it always does. Each time it
    does, one record goes to the frame log: the simulation's step and time, its pH, and the current
    state of every titratable residue. The states are those the frame's coordinates were sampled in,
    which for a frame at a step with a titration sweep are the ones *before* that sweep. The
    record is handed to the operating system before :meth:`report` returns, so a run that is killed
    leaves a trajectory and a log of equal length (see ``append`` for the one exception).

    Parameters
    ----------
    reporter : reporter
        The reporter that writes the trajectory: OpenMM's ``XTCReporter`` or ``DCDReporter``, or any
        object with ``describeNextReport`` and ``report``.
    file : str or path-like
        The frame log to write. By convention the trajectory's name with ``.frames.pro`` in place of
        its extension, which is where :mod:`protonica.demux` looks for it.
    append : bool, default=False
        Continue an existing frame log, as ``append=True`` continues the trajectory in the wrapped
        reporter; give both the same value. With ``False``, any file at ``file`` is replaced, as
        the wrapped reporter replaces its trajectory (if ``file`` is a symbolic link, the file it
        points to; what is no regular file is refused). When continuing an XTC file, its frames are
        counted first. If a run that was killed between writing a frame and its record left it
        with more frames than the log has records, the log is filled up with records that mark
        those frames as unknown (:func:`~protonica.io.isVoidRecord`), and a warning says so.
        If it has fewer, or ends in a half-written frame, a ``ValueError`` says what to do.
    systemName : str, optional
        A label stored in the log's header (``"Protonica"`` if not given). Only read for a new log.
    ionicStrength : openmm.unit.Quantity or float, optional
        The ionic strength (a bare number is in mol/L), stored in the header as metadata (0 if not
        given). Only read for a new log.
    sync : bool, default=False
        ``fsync`` every record, which makes it survive a crash of the machine and not only of the
        process. Slower; rarely worth it, since the trajectory is not written that way either.
    trajectory : str or path-like, optional
        The trajectory file ``reporter`` writes. Needed only for the frame count under
        ``append=True``, and found by itself for OpenMM's ``XTCReporter``.

    Attributes
    ----------
    path : str
        The frame log's path.
    writer : CpHMDLogWriter or None
        The open log; ``None`` until the simulation first asks for the next frame, and after
        :meth:`close`.

    Notes
    -----
    The simulation must be a :class:`~protonica.cphsimulation.CpHSimulation` whose pH is set
    (:attr:`~protonica.cphsimulation.CpHSimulation.pH`, which
    :class:`~protonica.replica_exchange.PHReplicaExchange` assigns) before it takes a step with
    the reporter attached. A frame whose pH is unknown could not be placed afterwards, so the
    run is refused before its first step, and :meth:`report` raises instead of writing such a
    frame. For MD that runs before the pH is set, such as an equilibration, attach the reporter
    afterwards.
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
            # OpenMM's XTCReporter keeps its file name here; a reporter that does not goes unchecked.
            trajectory = getattr(reporter, "_fileName", None)
        self._trajectory = os.fspath(trajectory) if isinstance(trajectory, (str, os.PathLike)) else None
        self.writer: Optional[CpHMDLogWriter] = None
        self._offset: Callable[[Any], float] = lambda state: math.nan            # (see _offsetsOf)
        continues = getattr(reporter, "_append", None)      # OpenMM's reporters keep the argument here
        if continues is not None and bool(continues) != self._append:
            raise ValueError(
                f"The trajectory reporter has append={bool(continues)} and its frame log '{self.path}' append="
                f"{self._append}. " + ("The records of the frames that are there would be lost" if continues else
                                       "The log would keep the records of frames that are no longer there")
                + ": give both the same"
                + (" (or, if the trajectory was written without a frame log, begin another one with both)." if continues
                   else "."))
        # The wrapped reporter starts its trajectory afresh, so a log left by an earlier run
        # would describe frames that no longer exist: it is removed here, not at the first frame.
        _prepareLogFile(self.path, "frame log", self._append)

    # ------------------------------------------------------------------ the reporter protocol

    def describeNextReport(self, simulation: Any) -> Any:
        """
        When the next frame is due and what it needs: whatever the wrapped reporter answers.

        The frame log is opened here, the first time the simulation asks, which is before it
        takes a step: a log that cannot be written or continued, and a simulation that could not
        be recorded, stop the run there and not at its first frame.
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
            The simulation being reported on.
        state : openmm.State
            Its current state, as OpenMM hands it to reporters.

        Raises
        ------
        AttributeError
            If the simulation's pH has not been set. Nothing is written then.
        TypeError
            If ``simulation`` is not a :class:`~protonica.cphsimulation.CpHSimulation`.
        ValueError
            On the first frame of a continued log (``append=True``) that does not fit its
            trajectory or this simulation; see ``append``.
        RuntimeError
            If the log was written to, cut, removed or replaced by something else since this
            reporter's last record
            (:meth:`CpHMDLogWriter.append <protonica.io.CpHMDLogWriter.append>`). The frame of
            this step is written by then.
        """
        # Everything the record needs is read before the frame is written, so that a simulation
        # that cannot say its pH leaves no frame without a record behind.
        if self.writer is None:
            self._open(simulation)
        record = {**_recordOf(simulation, state), "boxOffset": self._offset(state)}
        self._reporter.report(simulation, state)
        self.writer.append(**record)
        self.writer.flush()

    def close(self) -> None:
        """Close the frame log. Idempotent; the wrapped reporter is left as it is."""
        writer, self.writer = self.writer, None         # as in ProtonationReporter
        if writer is not None:
            writer.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:                               # interpreter shutdown: nothing left to do
            pass

    # ------------------------------------------------------------------ opening the log

    def _open(self, simulation: Any) -> None:
        """Create the frame log, or reopen it in step with the trajectory it continues."""
        _requireCpHSimulation(simulation, "FrameLogReporter")
        self._offset = _offsetsOf(weakref.ref(simulation))
        header = simulation._buildLogHeader(
            self._system_name if self._system_name is not None else "Protonica",
            self._ionic_strength_M if self._ionic_strength_M is not None else 0.0,
            FRAME_LOG_FORMAT)

        if not self._append:
            self.writer = _newLog(self.path, header, "frame log", self._sync)
            self._append = True                         # reopened after close(), it continues
            return

        # As in ProtonationReporter: asked of the header before the log is opened for writing.
        existing = _headerToContinue(self.path, "frame log")
        if not isFrameLog(existing):
            raise ValueError(f"'{self.path}' is not a frame log (its format is "
                             f"{existing['format']!r}); a protonation log cannot be "
                             f"continued as one.")
        if not _sameResidues(existing["residues"], header["residues"]):
            raise ValueError(f"The frame log '{self.path}' was written for other titratable "
                             f"residues than this simulation has.")
        # So is the trajectory: a log that does not fit it is refused as it was found, with a
        # record that was cut short still in it.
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
            warnings.warn(
                f"'{self._trajectory}' has {missing} more frame(s) than '{self.path}' has "
                f"records (a run was stopped between writing a frame and its record). They are "
                f"marked as unknown in the log and will be left out when the frames are sorted by pH.",
                skip_file_prefixes=_skippedInWarnings())

    def _framesWithoutRecord(self) -> int:
        """
        How many frames the trajectory of a continued log has beyond the log's records, where
        that can be counted (an XTC file): the records the log is to be filled up with.

        A trajectory that ends in a half-written frame, and one with fewer frames than the log has
        records, are refused. Nothing is written here, and the log is only read.
        """
        if self._trajectory is None or not self._trajectory.lower().endswith(".xtc"):
            return 0
        from .demux import indexXTC

        index = indexXTC(self._trajectory)
        if index.trailing:
            raise ValueError(
                f"'{self._trajectory}' ends in {index.trailing} bytes of a half-written frame, left "
                f"by a run that was killed while writing it. Cut them off before continuing "
                f"(truncate -s {index.end} '{self._trajectory}').")
        frames = len(index)
        records = sum(1 for _ in iterRecords(self.path, statesAsDict=False))
        if frames < records:
            raise ValueError(
                f"'{self._trajectory}' has {frames} frames but its frame log '{self.path}' has "
                f"{records} records, so they no longer belong together. Continue both from the "
                f"same run, or start new files.")
        return frames - records

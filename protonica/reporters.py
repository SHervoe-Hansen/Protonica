"""
reporters.py: Reporters that record what a trajectory file cannot hold.

A trajectory file stores coordinates, a box, and a step and time per frame. It stores neither the pH
a frame was sampled at nor the protonation states of its titratable residues, and in constant-pH MD
both change along a trajectory: the states at every titration sweep, the pH at every swap of a pH
replica-exchange run, where a replica's file is a patchwork of all the pH values it visited. The
step a frame carries is no way back to them either, since OpenMM's XTC and DCD writers number
frames by their count times the report interval, not by the simulation step.

:class:`FrameLogReporter` therefore wraps the reporter that writes the trajectory and, in the same
call that writes a frame, appends one record to a *frame log* beside it: the simulation step and
time, the pH, and the state of every titratable residue, as they were when the frame was written.
Record ``i`` describes frame ``i``, so the pair stays in step whatever the report interval and
however the trajectory was written. The frame log is a protonation log in the format of
:mod:`protonica.io`, marked as a frame log in its header (:data:`~protonica.io.FRAME_LOG_FORMAT`);
:mod:`protonica.demux` reads it to sort the frames of a replica-exchange run by pH.

The sweep log of :meth:`~protonica.cphsimulation.CpHSimulation.openProtonationLog` is not a
substitute. It has one record per titration sweep, at intervals of its own, and a frame written on
the last MD step of a cycle precedes that cycle's sweep, whose record carries the same step but the
states the sweep ended in.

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

import math
import os
import warnings
from typing import Any, Optional

from ._quantities import inUnit
from .io import FRAME_LOG_FORMAT, CpHMDLogWriter, isFrameLog, iterRecords

__all__ = ["FrameLogReporter"]


class FrameLogReporter:
    """
    Write a trajectory through another reporter and log the pH and protonation states of each frame.

    Use it in place of the trajectory reporter it wraps::

        from openmm import app
        from protonica.reporters import FrameLogReporter

        sim.reporters.append(FrameLogReporter(app.XTCReporter("replica_03.xtc", 5000),
                                              "replica_03.frames.pro"))

    The wrapped reporter decides when a frame is due and writes it as it always does. Each time it
    does, one record goes to the frame log: the simulation's step and time, its pH, and the current
    state of every titratable residue. The states are those the frame's coordinates were sampled in,
    which for a frame on the last MD step of a cycle are the ones *before* that cycle's sweep. The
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
        the wrapped reporter replaces its trajectory. When continuing an XTC file, its frames are
        counted first. If a run that was killed between writing a frame and its record left it
        with more frames than the log has records, the log is filled up with records that mark
        those frames as unknown (:func:`~protonica.io.isVoidRecord`), and a warning says so.
        If it has fewer, or ends in a half-written frame, a ``ValueError`` says what to do.
    systemName : str, optional
        Label stored in the log's header. Defaults to that of the simulation's open sweep log, or
        ``"Protonica"`` when none is open.
    ionicStrength : openmm.unit.Quantity or float, optional
        Ionic strength (a bare number is in mol/L), stored in the header as metadata. Defaults
        likewise, to that of the open sweep log or 0.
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
        The open log; ``None`` before the first frame and after :meth:`close`.

    Notes
    -----
    The simulation must be a :class:`~protonica.cphsimulation.CpHSimulation` whose pH is set
    (:attr:`~protonica.cphsimulation.CpHSimulation.pH`, which
    :class:`~protonica.replica_exchange.PHReplicaExchange` assigns) before the first frame is due.
    A frame whose pH is unknown could not be placed afterwards, so :meth:`report` raises instead
    of writing one. For MD that runs before the pH is set, such as an equilibration, attach the
    reporter afterwards.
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
        if self._append:
            if not os.path.isfile(self.path):
                raise FileNotFoundError(f"The frame log '{self.path}' does not exist; "
                                        f"append=True continues an existing one.")
        elif os.path.exists(self.path):
            # The wrapped reporter starts its trajectory afresh, so a log left by an earlier run
            # would describe frames that no longer exist.
            os.remove(self.path)

    # ------------------------------------------------------------------ the reporter protocol

    def describeNextReport(self, simulation: Any) -> Any:
        """When the next frame is due and what it needs: whatever the wrapped reporter answers."""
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
        """
        from openmm import unit

        # Everything the record needs is read before the frame is written, so that a simulation
        # that cannot say its pH leaves no frame without a record behind.
        if self.writer is None:
            self._open(simulation)
            self._append = True                         # reopened after close(), it continues
        record = dict(
            step=int(simulation.currentStep),
            time=float(state.getTime().value_in_unit(unit.picosecond)),
            pH=float(simulation.pH),
            states={str(site.residueIndex): int(site.currentState)
                    for site in simulation.titrationSites},
        )
        self._reporter.report(simulation, state)
        self.writer.append(**record)
        self.writer.flush()

    def close(self) -> None:
        """Close the frame log. Idempotent; the wrapped reporter is left as it is."""
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:                               # interpreter shutdown: nothing left to do
            pass

    # ------------------------------------------------------------------ opening the log

    def _open(self, simulation: Any) -> None:
        """Create the frame log, or reopen it in step with the trajectory it continues."""
        for needed in ("titrationSites", "_buildLogHeader"):
            if not hasattr(simulation, needed):
                raise TypeError("FrameLogReporter records the pH and protonation states of a "
                                f"CpHSimulation; {type(simulation).__name__} has none.")
        try:
            simulation.pH                               # noqa: B018 (raises if the pH is not set yet)
        except AttributeError:
            if "pH" in dir(simulation):
                raise                                   # a CpHSimulation whose pH is not set
            raise TypeError("FrameLogReporter records the pH and protonation states of a "
                            f"CpHSimulation; {type(simulation).__name__} has no pH.") from None

        sweep_log = getattr(simulation, "protonationLog", None)
        defaults = sweep_log.header if sweep_log is not None else {}
        header = simulation._buildLogHeader(
            self._system_name if self._system_name is not None
            else defaults.get("system_name", "Protonica"),
            self._ionic_strength_M if self._ionic_strength_M is not None
            else defaults.get("ionic_strength_M", 0.0),
            FRAME_LOG_FORMAT)

        if not self._append:
            self.writer = CpHMDLogWriter.create(self.path, header, overwrite=True, sync=self._sync)
            return

        writer = CpHMDLogWriter.openExisting(self.path, sync=self._sync)
        try:
            if not isFrameLog(writer.header):
                raise ValueError(f"'{self.path}' is not a frame log (its format is "
                                 f"{writer.header.get('format')!r}); a sweep log cannot be continued "
                                 f"as one.")
            if writer.header["residues"] != header["residues"]:
                raise ValueError(f"The frame log '{self.path}' was written for other titratable "
                                 f"residues than this simulation has.")
            self._fill_up(writer, simulation)
        except BaseException:
            writer.close()
            raise
        self.writer = writer

    def _fill_up(self, writer: CpHMDLogWriter, simulation: Any) -> None:
        """Bring a continued log to the length of its trajectory, where that can be counted."""
        if self._trajectory is None or not self._trajectory.lower().endswith(".xtc"):
            return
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
        if frames > records:
            states = {str(site.residueIndex): int(site.currentState)
                      for site in simulation.titrationSites}
            for _ in range(frames - records):
                writer.append(step=-1, time=math.nan, pH=math.nan, states=states)
            writer.flush()
            warnings.warn(
                f"'{self._trajectory}' has {frames - records} more frame(s) than '{self.path}' has "
                f"records (a run was stopped between writing a frame and its record). They are "
                f"marked as unknown in the log and will be left out when the frames are sorted by pH.",
                stacklevel=3)

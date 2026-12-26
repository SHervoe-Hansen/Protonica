"""
demux.py: Sort the output of a pH replica-exchange run by pH.

In pH replica exchange the coordinates stay with their replica and the pH moves, so each replica
writes a trajectory that wanders over the pH ladder, while most analysis wants the ensemble at one
pH: every frame sampled at pH 4, whichever replica held that pH at the time. This module turns one
file per replica into one file per pH::

    protonica demux "replica_*.xtc"

writes ``pH_<value>.xtc`` for every pH of the ladder, each with a frame log ``pH_<value>.frames.pro``
that holds the step, time and protonation states of its frames.

A trajectory file does not say which pH its frames were sampled at. That is read from the frame log
a :class:`~protonica.reporters.FrameLogReporter` wrote beside each trajectory, one record per frame
and in the same call as the frame. Demultiplexing takes three steps:

1. *Pair.* Frame ``i`` of ``replica_03.xtc`` is described by record ``i`` of
   ``replica_03.frames.pro``. If a run was killed between a frame and its record, the two differ in
   length by one and the unpaired tail is left out.
2. *Match.* The frames of different replicas are matched by simulation step. If every log holds
   the same sequence of steps they are matched one by one; if some replica lacks frames the others
   have, by the value of the step, keeping the steps all replicas have.
3. *Check.* At every matched step each pH of the ladder must occur exactly once among the replicas.
   Anything else (a replica missing from the input, a file of another run among them, a damaged
   log) is an error rather than a guess.

:func:`planDemux` does steps 2 and 3 for the logs alone, frame logs or protonation logs, and returns
the result as arrays, which is all that is needed to sort trajectories of a format this module does
not write. For XTC, :func:`demuxXTC` then copies every frame byte for byte into the file of its pH,
which is fast, loses nothing to a second compression, and needs no trajectory library. Only the step
and time in the frame header are replaced, by the simulation's own, since OpenMM numbers the frames
it writes by their count. Protonation logs (``replica_*.pro``) are sorted the same way by
:func:`demuxLogs`.

This software is part of the Protonica project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi
    Kenzo Nagata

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

import argparse
import os
import shutil
import struct
import sys
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .io import CpHMDLogWriter, _expand, _file_key, _sameResidues, isFrameLog, iterRecords, readHeader

PathOrPattern = Union[str, "os.PathLike[str]"]

#: A trajectory's frame log is named after the trajectory, with this in place of the extension.
FRAME_LOG_SUFFIX = ".frames.pro"

XTC_MAGIC = 1995                # the classic XTC frame; 2023 marks the format for very large systems
_XTC_INT32_MAX = 2**31 - 1


# ============================================================
# XTC frames as bytes
# ============================================================

@dataclass
class XTCIndex:
    """
    Where the frames of an XTC file lie.

    Attributes
    ----------
    path : str
        The file.
    natoms : int
        Atoms per frame (0 for a file without a whole frame).
    offsets, sizes : numpy.ndarray
        Byte offset and length of every whole frame, in file order.
    trailing : int
        Bytes after the last whole frame: 0 for an intact file, more if the writer was killed
        while writing a frame.
    """
    path: str
    natoms: int
    offsets: np.ndarray
    sizes: np.ndarray
    trailing: int

    def __len__(self) -> int:
        return len(self.offsets)

    @property
    def end(self) -> int:
        """The byte at which the last whole frame ends."""
        return int(self.offsets[-1] + self.sizes[-1]) if len(self.offsets) else 0


def indexXTC(path: PathOrPattern) -> XTCIndex:
    """
    Locate the frames of an XTC file from their headers, without decompressing any coordinates.

    A frame is a header of big-endian fields (magic number, atom count, step, time, box, atom count
    again) followed, for more than nine atoms, by the precision, the bounds of the integer grid and
    the byte length of the compressed coordinates, padded to a multiple of four; for nine atoms or
    fewer the coordinates follow uncompressed.

    Parameters
    ----------
    path : str or path-like
        The XTC file.

    Returns
    -------
    XTCIndex
        The frames found. A half-written frame at the end is not counted; its bytes are reported in
        ``trailing``.

    Raises
    ------
    ValueError
        If the file is not XTC, is in the large-system format (magic number 2023), or its frames
        differ in atom count.
    """
    path = os.fspath(path)
    offsets: List[int] = []
    sizes: List[int] = []
    natoms = 0
    with open(path, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        position = 0
        while position < size:
            handle.seek(position)
            head = handle.read(92)
            if len(head) < 56:
                break
            magic, atoms = struct.unpack(">ii", head[:8])
            if magic != XTC_MAGIC:
                if magic == 2023:
                    raise ValueError(f"{path} is in the XTC format for very large systems (magic "
                                     f"number 2023), which is not supported.")
                raise ValueError(f"{path} is not an XTC file: no frame starts at byte {position}.")
            if offsets and atoms != natoms:
                raise ValueError(f"{path}: frame {len(offsets)} has {atoms} atoms, the ones before "
                                 f"it {natoms}.")
            natoms = atoms
            if atoms <= 9:
                length = 56 + 12 * atoms
            else:
                if len(head) < 92:
                    break
                length = 92 + (struct.unpack(">i", head[88:92])[0] + 3) // 4 * 4
            if position + length > size:
                break
            offsets.append(position)
            sizes.append(length)
            position += length
    return XTCIndex(path, natoms, np.array(offsets, dtype=np.int64), np.array(sizes, dtype=np.int64),
                    int(size - position))


# ============================================================
# Which record belongs to which pH
# ============================================================

@dataclass
class DemuxPlan:
    """
    Where every record of a set of replica logs belongs on the pH ladder.

    The records are matched across replicas into *sets* of one record per replica, all at the same
    simulation step. With ``n`` sets and ``m`` replicas:

    Attributes
    ----------
    logs : list of str
        The logs, one per replica, in the order they were given.
    ladder : numpy.ndarray
        The ``m`` pH values, ascending.
    steps, times : numpy.ndarray
        Shape ``(n,)``: the simulation step of each set, and its time in ps (as the first log has it).
    records : numpy.ndarray
        Shape ``(n, m)``: ``records[t, r]`` is the index, in log ``r``, of its record in set ``t``.
        For a frame log it is also the index of the frame in the trajectory.
    pHIndex : numpy.ndarray
        Shape ``(n, m)``: ``pHIndex[t, r]`` is the ladder position replica ``r`` is at in set ``t``.
        Every row is a permutation of ``range(m)``.
    numRecords : list of int
        How many records each log holds, matched or not.
    notes : list of str
        What was left out and why (unpaired tails, steps some replica lacks, unknown frames).
    """
    logs: List[str]
    ladder: np.ndarray
    steps: np.ndarray
    times: np.ndarray
    records: np.ndarray
    pHIndex: np.ndarray
    numRecords: List[int] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def replicaAt(self) -> np.ndarray:
        """Shape ``(n, m)``: ``replicaAt[t, k]`` is the replica at position ``k`` in set ``t``."""
        return np.argsort(self.pHIndex, axis=1)

    def source(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Where the trajectory at one pH comes from.

        Parameters
        ----------
        k : int
            A ladder position; the pH is ``ladder[k]``.

        Returns
        -------
        replica, record : numpy.ndarray
            Frame ``t`` of the trajectory at that pH is frame ``record[t]`` of replica
            ``replica[t]`` (an index into :attr:`logs`).
        """
        replica = self.replicaAt[:, k]
        return replica, self.records[np.arange(len(self)), replica]


def _read_clock(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step, time and pH of every record of a log."""
    steps: List[int] = []
    times: List[float] = []
    pHs: List[float] = []
    for record in iterRecords(path, statesAsDict=False):
        steps.append(record["step"])
        times.append(record["time"])
        pHs.append(record["pH"])
    return np.array(steps, dtype=np.int64), np.array(times, dtype=float), np.array(pHs, dtype=float)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def planDemux(logs: Sequence[PathOrPattern], *, limits: Optional[Sequence[int]] = None) -> DemuxPlan:
    """
    Match the records of one log per replica by step and place each on the pH ladder.

    Parameters
    ----------
    logs : sequence of str or path-like
        One log per replica, frame logs or protonation logs. All replicas of the run, and nothing
        else.
    limits : sequence of int, optional
        Per log, how many of its records to consider. For frame logs, the number of frames in the
        trajectory, so that a record without a frame is not used.

    Returns
    -------
    DemuxPlan
        The matched sets and the ladder position of every replica in each.

    Raises
    ------
    ValueError
        If the records cannot be matched, or if at some step the replicas are not at each pH of the
        ladder exactly once.
    """
    logs = [os.fspath(path) for path in logs]
    if not logs:
        raise ValueError("No logs to sort by pH.")
    full = [_read_clock(path) for path in logs]
    numRecords = [len(steps) for steps, _, _ in full]
    if limits is None:
        limits = numRecords
    elif len(limits) != len(logs):
        raise ValueError(f"{len(limits)} limits for {len(logs)} logs.")
    clocks = [(steps[:limit], pHs[:limit]) for (steps, _, pHs), limit in zip(full, limits)]
    names = [os.path.basename(path) for path in logs]
    notes: List[str] = []

    # A record whose pH is not a number marks a frame nothing is known about (see
    # protonica.io.isVoidRecord); it holds its place but can be matched with nothing.
    known = [~np.isnan(pHs) for _, pHs in clocks]
    unknown = sum(int(np.count_nonzero(~k)) for k in known)
    if unknown:
        notes.append(f"{_plural(unknown, 'record')} marked as unknown left out")

    shortest = min(len(steps) for steps, _ in clocks)
    reference = np.full(shortest, -1, dtype=np.int64)
    for (steps, _), k in zip(reversed(clocks), reversed(known)):
        reference[k[:shortest]] = steps[:shortest][k[:shortest]]
    in_step = all(np.array_equal(steps[:shortest][k[:shortest]], reference[k[:shortest]])
                  for (steps, _), k in zip(clocks, known))
    if in_step:
        # The logs hold the same steps in the same order: record i of one is record i of another.
        # This is the ordinary case, and the only one that covers a run continued with its step
        # counter starting over.
        for name, (steps, _) in zip(names, clocks):
            if len(steps) > shortest:
                notes.append(f"{name}: last {_plural(len(steps) - shortest, 'record')} left out, "
                             f"which not every replica has")
        keep = np.flatnonzero(np.all([k[:shortest] for k in known], axis=0))
        records = np.repeat(keep[:, None], len(logs), axis=1)
        set_steps = reference[keep]
    else:
        # Otherwise match by the value of the step, which needs it to identify a record.
        positions = []
        for name, (steps, _), k in zip(names, clocks, known):
            if np.any(np.diff(steps[k]) <= 0):
                raise ValueError(
                    f"The logs do not hold the same steps record by record, and the steps of {name} "
                    f"do not increase throughout, so its records cannot be matched by step either. "
                    f"Sort the parts of a run that restarted its step counter separately.")
            positions.append(np.flatnonzero(k))
        set_steps = clocks[0][0][known[0]]
        for (steps, _), k in zip(clocks[1:], known[1:]):
            set_steps = np.intersect1d(set_steps, steps[k], assume_unique=True)
        columns = []
        for name, (steps, _), k, position in zip(names, clocks, known, positions):
            columns.append(position[np.searchsorted(steps[k], set_steps)])
            dropped = len(position) - len(set_steps)
            if dropped:
                notes.append(f"{name}: {_plural(dropped, 'record')} left out, at steps not every "
                             f"replica has")
        records = np.column_stack(columns)
    if len(set_steps) == 0:
        raise ValueError("The logs have no step in common: " + ", ".join(
            f"{name} ({_plural(len(steps), 'record')})" for name, (steps, _) in zip(names, clocks)))

    pH = np.column_stack([pHs[records[:, r]] for r, (_, pHs) in enumerate(clocks)])
    ladder = np.sort(pH[0])
    odd = np.flatnonzero(np.any(np.sort(pH, axis=1) != ladder, axis=1))
    if len(np.unique(ladder)) != len(logs) or len(odd):
        t = 0 if len(np.unique(ladder)) != len(logs) else int(odd[0])
        hint = ""
        if len(logs) > 1 and len(np.unique(pH[t])) == 1:
            hint = (" If these records are from before PHReplicaExchange placed the replicas on the "
                    "ladder, such as those of an equilibration at one pH, they cannot be sorted: "
                    "attach the reporters once it is constructed.")
        raise ValueError(
            f"At step {int(set_steps[t])} the {len(logs)} replicas are at pH "
            f"{', '.join(f'{v:g}' for v in pH[t])}, "
            + ("which is not each pH once." if t == 0 else
               f"not once at each of {', '.join(f'{v:g}' for v in ladder)} as at step "
               f"{int(set_steps[0])}.")
            + " Give the logs of all replicas of one job, and nothing else (a later job that wrote files of its "
              "own is sorted by itself)." + hint)
    return DemuxPlan(logs, ladder, set_steps, full[0][1][records[:, 0]], records,
                     np.searchsorted(ladder, pH), numRecords, notes)


# ============================================================
# Writing one file per pH
# ============================================================

def pHLabels(ladder: Iterable[float]) -> List[str]:
    """
    The pH values as they appear in file names: with as few decimals as tell them all exactly, and
    at least one (``["-1.0", "0.0", "2.5"]``, or ``["2.25", "2.50"]``).
    """
    values = [float(v) + 0.0 for v in ladder]                    # + 0.0 turns -0.0 into 0.0
    for decimals in range(1, 7):
        labels = [f"{v:.{decimals}f}" for v in values]
        if all(float(label) == v for label, v in zip(labels, values)):
            return labels
    return [repr(v) for v in values]


def frameLogPath(trajectory: PathOrPattern, suffix: str = FRAME_LOG_SUFFIX) -> str:
    """The frame log that goes with a trajectory: its name with ``suffix`` for its extension."""
    return os.path.splitext(os.fspath(trajectory))[0] + suffix


@dataclass
class _Group:
    """Files that are sorted together: where their records belong, and the files to write, in ladder order."""
    plan: DemuxPlan
    logs: List[str]
    trajectories: List[str] = field(default_factory=list)
    indexes: List[XTCIndex] = field(default_factory=list)               # of the trajectories that are read


def _check_outputs(outputs: Sequence[str], inputs: Sequence[str], overwrite: bool) -> None:
    """Refuse to write over the input, over each other, or (unasked) over existing files."""
    files = [_file_key(path) for path in outputs]
    same = sorted({path for path, file in zip(outputs, files) if files.count(file) > 1})
    if same:
        raise ValueError(f"Two of the files to write are the same file: {', '.join(same)}")
    taken = {_file_key(path) for path in inputs}
    clash = [path for path, file in zip(outputs, files) if file in taken]
    if clash:
        raise ValueError(f"{', '.join(clash)} would be both read and written. Choose another "
                         f"--out-prefix, or leave the sorted files out of the input.")
    existing = [path for path in outputs if os.path.exists(path)]
    if existing and not overwrite:
        raise FileExistsError(f"{', '.join(existing)} already exist{'s' if len(existing) == 1 else ''}; "
                              f"pass overwrite=True (--overwrite) to replace them.")
    for path in existing:
        if not os.path.isfile(path):
            raise ValueError(f"{path} is not a file that can be replaced.")
        open(path, "r+b").close()                                # (one that is write-protected is kept)


def _shared_header(logs: Sequence[str]) -> dict:
    """The header the sorted logs get: that of the replicas' logs, which must describe one system."""
    headers = [readHeader(path) for path in logs]
    for path, header in zip(logs[1:], headers[1:]):
        for key, what in (("format", "is another kind of log than"),
                          ("residues", "titrates other residues than"),
                          ("temperature_K", "was run at another temperature than")):
            if not (_sameResidues(header[key], headers[0][key]) if key == "residues" else header[key] == headers[0][key]):
                raise ValueError(f"{os.path.basename(path)} {what} {os.path.basename(logs[0])}.")
    # (The protons of the states are in the newer logs, and what one of them says is so for all.)
    residues = {residueId: next((header["residues"][residueId] for header in headers if header["residues"][residueId].get("protonCounts") is not None), own)
                for residueId, own in headers[0]["residues"].items()}
    return {**headers[0], "residues": residues, "sortedByPH": True}


def _write_frames(group: _Group, paths: Sequence[str]) -> None:
    """Copy every matched frame into the trajectory of the pH it was sampled at."""
    plan = group.plan
    renumber = int(plan.steps.max()) > _XTC_INT32_MAX
    with ExitStack() as opened:
        sources = [opened.enter_context(open(index.path, "rb")) for index in group.indexes]
        sinks = [opened.enter_context(open(path, "wb")) for path in paths]
        for t in range(len(plan)):
            clock = struct.pack(">if", t if renumber else int(plan.steps[t]), plan.times[t])
            for r, source in enumerate(sources):
                i = plan.records[t, r]
                source.seek(group.indexes[r].offsets[i])
                frame = source.read(int(group.indexes[r].sizes[i]))
                sink = sinks[plan.pHIndex[t, r]]
                sink.write(frame[:8])                            # magic number, atom count
                sink.write(clock)                                # step, time
                sink.write(frame[16:])                           # box and coordinates, untouched


def _write_logs(plan: DemuxPlan, header: dict, paths: Sequence[str]) -> None:
    """Copy every matched record into the log of the pH it was sampled at."""
    with ExitStack() as opened:
        writers = [opened.enter_context(CpHMDLogWriter.create(path, header, overwrite=True, sync=False))
                   for path in paths]
        # Every replica's log is read once, front to back, all of them in step with the sets, so
        # that each pH's log is filled in the order of the steps.
        streams = [enumerate(iterRecords(path)) for path in plan.logs]
        for t in range(len(plan)):
            for r, stream in enumerate(streams):
                wanted = plan.records[t, r]
                for index, record in stream:
                    if index == wanted:
                        writers[plan.pHIndex[t, r]].appendRecord(record)
                        break


#: What a sorted file is called until all of them are complete: its name, with this after it.
_UNFINISHED = ".unfinished"


def _place(path: str) -> str:
    """The file that a path to write stands for: a link is written through, and stays."""
    with suppress(FileNotFoundError):
        os.stat(path)                    # (refuses a link that leads back to itself)
    while os.path.islink(path):          # (as it is written: missing/../a.pro is not a.pro)
        path = os.path.join(os.path.dirname(path), os.readlink(path))
    return path


def _sort(groups: Sequence[_Group], overwrite: bool) -> None:
    """
    Write the files of all groups.

    Each is written beside its place, and they take their places, one after the other, when all of them are
    complete. So a call that fails before that, be it for a full disk or an interrupt, leaves what was there, and
    nothing of its own. (One that is killed leaves its unfinished files, and the next one is refused until they
    are deleted: they could be those of a call that is running.)
    """
    outputs = [path for group in groups for path in group.trajectories + group.logs]
    inputs = [path for group in groups for path in [index.path for index in group.indexes] + group.plan.logs]
    _check_outputs(outputs, inputs, overwrite)
    headers = [_shared_header(group.plan.logs) for group in groups]
    places = {path: _place(path) for path in outputs}
    unfinished = {path: place + _UNFINISHED for path, place in places.items()}
    made: List[str] = []
    try:
        for name in unfinished.values():                         # all of them, before the first is filled
            try:
                open(name, "xb").close()
            except FileExistsError:
                raise FileExistsError(f"{name} is there: another call is writing it, or one was killed. Delete what a "
                                      f"killed one left.") from None
            made.append(name)
        for group, header in zip(groups, headers):
            if group.trajectories:
                _write_frames(group, [unfinished[path] for path in group.trajectories])
            _write_logs(group.plan, header, [unfinished[path] for path in group.logs])
        _check_outputs(outputs, inputs, overwrite)               # again: a file may have come since
        for path, name in unfinished.items():
            with suppress(OSError):
                shutil.copymode(path, name)                      # (the permissions of a file that was there)
            os.replace(name, places[path])
    except BaseException:
        for name in made:
            with suppress(OSError):
                os.remove(name)
        raise


def _group_logs(logs: Sequence[PathOrPattern], outPrefix: str, suffix: str) -> _Group:
    """What :func:`demuxLogs` is to do."""
    plan = planDemux(logs)
    return _Group(plan, [f"{outPrefix}{label}{suffix}" for label in pHLabels(plan.ladder)])


def demuxLogs(logs: Sequence[PathOrPattern], outPrefix: str = "pH_", *, suffix: str = ".pro",
               overwrite: bool = False) -> Tuple[DemuxPlan, List[str]]:
    """
    Sort one log per replica into one log per pH.

    Parameters
    ----------
    logs : sequence of str or path-like
        The logs of all replicas of a run: protonation logs or frame logs, not a mixture.
    outPrefix : str, default ``"pH_"``
        The log at pH 4 is written to ``<outPrefix>4.0<suffix>``; it may hold a directory.
    suffix : str, default=".pro"
        Extension of the files written.
    overwrite : bool, default=False
        Replace existing files instead of refusing to. They are replaced when all the new ones are complete,
        so there has to be space for both. Until then the new ones have ``.unfinished`` after their names.
        A call that is killed leaves them so: delete them before the next one.

    Returns
    -------
    plan : DemuxPlan
        How the records were matched and placed.
    outputs : list of str
        The files written, in ladder order.
    """
    group = _group_logs(logs, outPrefix, suffix)
    _sort([group], overwrite)
    return group.plan, group.logs


def _group_trajectories(paths: Sequence[PathOrPattern], outPrefix: str, frameLogSuffix: str) -> _Group:
    """What :func:`demuxXTC` is to do."""
    trajectories = [os.fspath(path) for path in paths]
    frame_logs = [frameLogPath(path, frameLogSuffix) for path in trajectories]
    for trajectory, log in zip(trajectories, frame_logs):
        if not os.path.isfile(log):
            raise FileNotFoundError(
                f"{trajectory} has no frame log {log}, so the pH of its frames is not known. Write "
                f"trajectories through protonica.reporters.FrameLogReporter.")
        if not isFrameLog(readHeader(log)):
            raise ValueError(f"{log} is not a frame log: its records are not one per frame of "
                             f"{trajectory}.")
    indexes = [indexXTC(path) for path in trajectories]
    for index in indexes[1:]:
        if len(index) and len(indexes[0]) and index.natoms != indexes[0].natoms:
            raise ValueError(f"{index.path} has {index.natoms} atoms per frame, {indexes[0].path} "
                             f"{indexes[0].natoms}.")

    plan = planDemux(frame_logs, limits=[len(index) for index in indexes])
    notes = []
    for index, records in zip(indexes, plan.numRecords):
        name = os.path.basename(index.path)
        if index.trailing:
            notes.append(f"{name}: a half-written frame at its end left out")
        if records != len(index):
            notes.append(f"{name}: {_plural(len(index), 'frame')} but {_plural(records, 'record')} in "
                         f"its frame log; the first {min(records, len(index))} are paired")
    plan.notes[:0] = notes
    if int(plan.steps.max()) > _XTC_INT32_MAX:
        plan.notes.append("steps beyond the 32-bit field of an XTC frame: frames numbered from 0 "
                          "instead (their frame logs hold the steps)")
    labels = pHLabels(plan.ladder)
    return _Group(plan, [f"{outPrefix}{label}{frameLogSuffix}" for label in labels],
                  [f"{outPrefix}{label}.xtc" for label in labels], indexes)


def demuxXTC(trajectories: Sequence[PathOrPattern], outPrefix: str = "pH_", *,
              frameLogSuffix: str = FRAME_LOG_SUFFIX, overwrite: bool = False
              ) -> Tuple[DemuxPlan, List[str]]:
    """
    Sort one XTC trajectory per replica into one per pH, by the frame logs written beside them.

    Every frame is copied as the bytes it is. In its header the step and time are replaced by the
    simulation's own, taken from the frame's record (OpenMM writes the frame count times the report
    interval there). Should a step exceed what the 32-bit field holds, the frames of that file are
    numbered from 0 instead. Each trajectory written gets a frame log of its own, so its frames
    keep their step, time and protonation states.

    Parameters
    ----------
    trajectories : sequence of str or path-like
        The XTC files of all replicas of a run. The frame log of ``X.xtc`` is ``X<frameLogSuffix>``.
    outPrefix : str, default ``"pH_"``
        The frames at pH 4 are written to ``<outPrefix>4.0.xtc``, their frame log to
        ``<outPrefix>4.0<frameLogSuffix>``.
    frameLogSuffix : str, default=".frames.pro"
        What a frame log is called, for the ones read and the ones written.
    overwrite : bool, default=False
        Replace existing files instead of refusing to (see :func:`demuxLogs`).

    Returns
    -------
    plan : DemuxPlan
        How the frames were matched and placed.
    outputs : list of str
        The trajectories written, in ladder order.

    Raises
    ------
    FileNotFoundError
        If a trajectory has no frame log.
    ValueError
        If a file is not XTC, the trajectories differ in atom count, or the frames cannot be matched
        and placed (see :func:`planDemux`).
    """
    group = _group_trajectories(trajectories, outPrefix, frameLogSuffix)
    _sort([group], overwrite)
    return group.plan, group.trajectories


# ============================================================
# Command line
# ============================================================

def _report(what: str, plan: DemuxPlan, outputs: Sequence[str], also: str = "") -> None:
    """Print what one group of files was sorted into."""
    for note in plan.notes:
        print(f"note: {note}", file=sys.stderr)
    print(f"{len(plan.logs)} replicas · pH {', '.join(pHLabels(plan.ladder))} · "
          f"{_plural(len(plan), what)} per pH")
    print(f"wrote {outputs[0]} ... {outputs[-1]}{also}" if len(outputs) > 2 else
          f"wrote {', '.join(outputs)}{also}")


def main(argv: Optional[Sequence[str]] = None, prog: str = "python -m protonica.demux") -> int:
    """``protonica demux FILES... [--out-prefix P] [--frame-log-suffix S] [--overwrite]``."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Sort the files of a pH replica-exchange run, one per replica, into one per pH. "
                    "XTC trajectories are sorted by the frame logs written beside them "
                    "(protonica.reporters.FrameLogReporter); logs given without a trajectory by "
                    "their own records.")
    parser.add_argument("files", nargs="+",
                        help="the trajectories (.xtc) and/or the logs (.pro) of all replicas, "
                             "or glob patterns (quote the patterns)")
    parser.add_argument("--out-prefix", default="pH_",
                        help="write <prefix><pH>.xtc, <prefix><pH>.frames.pro and <prefix><pH>.pro "
                             "(default: pH_); it may hold a directory")
    parser.add_argument("--frame-log-suffix", default=FRAME_LOG_SUFFIX,
                        help="the frame log of X.xtc is X<suffix> (default: %(default)s)")
    parser.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = parser.parse_args(argv)

    try:
        files = _expand(args.files)
        trajectories = [path for path in files if path.lower().endswith(".xtc")]
        logs = [path for path in files if path.lower().endswith(".pro")]
        other = [path for path in files if path not in trajectories and path not in logs]
        if other:
            raise ValueError(
                f"{', '.join(other)}: only XTC trajectories (.xtc) and protonation or frame logs "
                f"(.pro) are sorted here. For another trajectory format, protonica.demux.planDemux "
                f"gives the replica and frame of every frame at each pH.")
        paired = {_file_key(frameLogPath(path, args.frame_log_suffix)) for path in trajectories}
        logs = [path for path in logs if _file_key(path) not in paired]
        frame_logs = [path for path in logs if isFrameLog(readHeader(path))]
        protonation_logs = [path for path in logs if path not in frame_logs]
        if trajectories and frame_logs:
            raise ValueError(
                f"{', '.join(frame_logs)}: frame logs without their trajectory among the files. Give "
                f"frame logs with their trajectories, or on their own.")

        groups = []                                              # with what their files hold
        if trajectories:
            groups.append((_group_trajectories(trajectories, args.out_prefix, args.frame_log_suffix), "frame",
                           f", each with its {args.frame_log_suffix}"))
        if frame_logs:
            groups.append((_group_logs(frame_logs, args.out_prefix, args.frame_log_suffix), "frame record", ""))
        if protonation_logs:
            groups.append((_group_logs(protonation_logs, args.out_prefix, ".pro"), "record", ""))
        _sort([group for group, _, _ in groups], args.overwrite)
        for group, what, also in groups:
            _report(what, group.plan, group.trajectories or group.logs, also)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

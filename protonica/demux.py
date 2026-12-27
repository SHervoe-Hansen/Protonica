"""
demux.py: Sort the output of a pH replica-exchange run by pH.

In pH replica exchange the coordinates stay with their replica and the pH moves between the
replicas. The trajectory of a replica therefore visits many pH values. Most analyses need the
ensemble at one pH instead, for example all frames that were sampled at pH 4, whichever replica had
this pH at the time. This module turns one file per replica into one file per pH::

    protonica demux "replica_*.xtc"

This command writes ``pH_<value>.xtc`` for every pH of the ladder. Each of these files has a frame
log ``pH_<value>.frames.pro`` with the step, the time and the protonation states of its frames.

A trajectory file does not contain the pH at which its frames were sampled. The pH is read from the
frame log that a :class:`~protonica.reporters.FrameLogReporter` has written next to each trajectory.
This log has one record per frame, written in the same call as the frame. The files are sorted in
three steps:

1. *Pair.* Frame ``i`` of ``replica_03.xtc`` is described by record ``i`` of
   ``replica_03.frames.pro``. If a run was killed between a frame and its record, the lengths of the
   two files differ by one, and the unpaired frame at the end is left out.
2. *Match.* The frames of different replicas are matched by the simulation step. If all logs have
   the same sequence of steps, the frames are matched one by one. If a replica lacks frames that the
   others have, the frames are matched by the value of the step, and only the steps that all
   replicas have are kept.
3. *Check.* At every matched step, each pH of the ladder must occur exactly once among the replicas.
   Anything else raises an error, and nothing is guessed. Possible reasons are a replica that is
   missing in the input, a file of another run, or a damaged log.

:func:`planDemux` does steps 2 and 3 for the logs alone, which can be frame logs or protonation logs.
It returns the result as arrays. This is all that is needed to sort trajectories in a format that
this module does not write.

For XTC files, :func:`demuxXTC` then copies every frame byte by byte into the file of its pH. This
is fast, needs no trajectory library and avoids the loss of a second compression. Only the step and
the time in the header of each frame are replaced by those of the simulation, because OpenMM numbers
the frames by their count. Protonation logs (``replica_*.pro``) are sorted in the same way by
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

#: The frame log of a trajectory has the name of the trajectory, with this suffix in place of the
#: extension.
FRAME_LOG_SUFFIX = ".frames.pro"

XTC_MAGIC = 1995                # the usual XTC format, while 2023 marks the one for very large systems
_XTC_INT32_MAX = 2**31 - 1


# ============================================================
# XTC frames as bytes
# ============================================================

@dataclass
class XTCIndex:
    """
    The positions of the frames in an XTC file.

    Attributes
    ----------
    path : str
        The path of the file.
    natoms : int
        The number of atoms per frame (0 for a file without a complete frame).
    offsets, sizes : numpy.ndarray
        The byte offset and the length of every complete frame, in the order of the file.
    trailing : int
        The number of bytes after the last complete frame. This is 0 for an intact file, and more if
        the writer was killed while it wrote a frame.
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
        """The byte offset at which the last complete frame ends."""
        return int(self.offsets[-1] + self.sizes[-1]) if len(self.offsets) else 0


def indexXTC(path: PathOrPattern) -> XTCIndex:
    """
    Find the frames of an XTC file from their headers, without decompressing any coordinates.

    A frame starts with a header of big-endian fields. These are the magic number, the number of
    atoms, the step, the time, the box and the number of atoms again. For more than nine atoms, the
    next fields are the precision, the bounds of the integer grid and the byte length of the
    compressed coordinates. The compressed coordinates follow, padded to a multiple of four bytes.
    For nine atoms or fewer, the coordinates follow without compression.

    Parameters
    ----------
    path : str or path-like
        The XTC file.

    Returns
    -------
    XTCIndex
        The frames that were found. An incomplete frame at the end is not counted, but the number of
        its bytes is given in ``trailing``.

    Raises
    ------
    ValueError
        If the file is not an XTC file, if it has the format for very large systems (magic number
        2023), or if its frames have different numbers of atoms.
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
                raise ValueError(f"{path} is not an XTC file, because no frame starts at byte {position}.")
            if offsets and atoms != natoms:
                raise ValueError(f"{path}: frame {len(offsets)} has {atoms} atoms, but the frames before it have "
                                 f"{natoms}.")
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
# Assigning the records to the pH values
# ============================================================

@dataclass
class DemuxPlan:
    """
    The position of every record of the replica logs on the pH ladder.

    The records of the replicas are matched into *sets*. Each set has one record per replica, and
    all of them belong to the same simulation step. In the shapes below, ``n`` is the number of sets
    and ``m`` the number of replicas.

    Attributes
    ----------
    logs : list of str
        The logs, one per replica, in the order in which they were given.
    ladder : numpy.ndarray
        The ``m`` pH values in ascending order.
    steps, times : numpy.ndarray
        Shape ``(n,)``. The simulation step of each set, and its time in ps as given in the first
        log.
    records : numpy.ndarray
        Shape ``(n, m)``. ``records[t, r]`` is the index of the record in log ``r`` that belongs to
        set ``t``. For a frame log this is also the index of the frame in the trajectory.
    pHIndex : numpy.ndarray
        Shape ``(n, m)``. ``pHIndex[t, r]`` is the position of replica ``r`` on the ladder in set
        ``t``. Every row is a permutation of ``range(m)``.
    numRecords : list of int
        The number of records in each log, whether they were matched or not.
    notes : list of str
        What was left out and why (unpaired ends of files, steps that are missing in a replica,
        unknown frames).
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
        """The replica at each position of the ladder, with shape ``(n, m)``.

        ``replicaAt[t, k]`` is the replica at position ``k`` in set ``t``."""
        return np.argsort(self.pHIndex, axis=1)

    def source(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the replicas and frames from which the trajectory at one pH is built.

        Parameters
        ----------
        k : int
            A position on the ladder. Its pH is ``ladder[k]``.

        Returns
        -------
        replica, record : numpy.ndarray
            Frame ``t`` of the trajectory at this pH is frame ``record[t]`` of replica
            ``replica[t]`` (an index into :attr:`logs`).
        """
        replica = self.replicaAt[:, k]
        return replica, self.records[np.arange(len(self)), replica]


def _read_clock(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the step, the time and the pH of every record of a log."""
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
    Match the records of the replica logs by step, and find the position of each on the pH ladder.

    Parameters
    ----------
    logs : sequence of str or path-like
        One log per replica, either frame logs or protonation logs. The logs of all replicas of the
        run must be given, and nothing else.
    limits : sequence of int, optional
        The number of records to use from each log. For a frame log this is the number of frames in
        the trajectory, so that a record without a frame is not used.

    Returns
    -------
    DemuxPlan
        The matched sets, with the ladder position of every replica in each of them.

    Raises
    ------
    ValueError
        If the records cannot be matched, or if there is a step at which the replicas do not have
        each pH of the ladder exactly once.
    """
    logs = [os.fspath(path) for path in logs]
    if not logs:
        raise ValueError("There are no logs to sort by pH.")
    full = [_read_clock(path) for path in logs]
    numRecords = [len(steps) for steps, _, _ in full]
    if limits is None:
        limits = numRecords
    elif len(limits) != len(logs):
        raise ValueError(f"There are {len(limits)} limits for {len(logs)} logs.")
    clocks = [(steps[:limit], pHs[:limit]) for (steps, _, pHs), limit in zip(full, limits)]
    names = [os.path.basename(path) for path in logs]
    notes: List[str] = []

    # A record whose pH is NaN marks a frame about which nothing is known (see
    # protonica.io.isVoidRecord). It keeps its place, but it cannot be matched with any other
    # record.
    known = [~np.isnan(pHs) for _, pHs in clocks]
    unknown = sum(int(np.count_nonzero(~k)) for k in known)
    if unknown:
        notes.append(f"left out {_plural(unknown, 'record')} marked as unknown")

    shortest = min(len(steps) for steps, _ in clocks)
    reference = np.full(shortest, -1, dtype=np.int64)
    for (steps, _), k in zip(reversed(clocks), reversed(known)):
        reference[k[:shortest]] = steps[:shortest][k[:shortest]]
    in_step = all(np.array_equal(steps[:shortest][k[:shortest]], reference[k[:shortest]])
                  for (steps, _), k in zip(clocks, known))
    if in_step:
        # The logs contain the same steps in the same order, so record i of one log belongs to
        # record i of the others. This is the usual case. It is also the only one that works for a
        # run that was continued with its step count starting over.
        for name, (steps, _) in zip(names, clocks):
            if len(steps) > shortest:
                notes.append(f"{name}: {_plural(len(steps) - shortest, 'record')} at the end left out, because not "
                             "every replica has these steps")
        keep = np.flatnonzero(np.all([k[:shortest] for k in known], axis=0))
        records = np.repeat(keep[:, None], len(logs), axis=1)
        set_steps = reference[keep]
    else:
        # Otherwise the records are matched by the value of the step. For this, a step must identify
        # a single record.
        positions = []
        for name, (steps, _), k in zip(names, clocks, known):
            if np.any(np.diff(steps[k]) <= 0):
                raise ValueError(
                    f"The records of the logs do not have the same steps, and the steps of {name} do not always "
                    "increase, so its records cannot be matched by step either. If a run restarted its step "
                    "counter, sort its parts separately.")
            positions.append(np.flatnonzero(k))
        set_steps = clocks[0][0][known[0]]
        for (steps, _), k in zip(clocks[1:], known[1:]):
            set_steps = np.intersect1d(set_steps, steps[k], assume_unique=True)
        columns = []
        for name, (steps, _), k, position in zip(names, clocks, known, positions):
            columns.append(position[np.searchsorted(steps[k], set_steps)])
            dropped = len(position) - len(set_steps)
            if dropped:
                notes.append(f"{name}: {_plural(dropped, 'record')} left out, because not every replica has these "
                             "steps")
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
            hint = (" If these records were written before PHReplicaExchange assigned the replicas to the "
                    "ladder, for example during an equilibration at one pH, they cannot be sorted. Add the "
                    "reporters after you have created it.")
        raise ValueError(
            f"At step {int(set_steps[t])} the {len(logs)} replicas are at pH "
            f"{', '.join(f'{v:g}' for v in pH[t])}, " + ("where some values occur more than once." if t == 0 else
               f"which are not the values {', '.join(f'{v:g}' for v in ladder)} of step {int(set_steps[0])}.")
            + " Give the logs of all replicas of one job, and nothing else. If a later job wrote its own files, "
            "sort them separately." + hint)
    return DemuxPlan(logs, ladder, set_steps, full[0][1][records[:, 0]], records,
                     np.searchsorted(ladder, pH), numRecords, notes)


# ============================================================
# Writing one file per pH
# ============================================================

def pHLabels(ladder: Iterable[float]) -> List[str]:
    """
    Return the pH values as they appear in file names.

    They have as few decimals as are needed to give all of them exactly, but at least one
    (``["-1.0", "0.0", "2.5"]``, or ``["2.25", "2.50"]``).
    """
    values = [float(v) + 0.0 for v in ladder]                    # + 0.0 turns -0.0 into 0.0
    for decimals in range(1, 7):
        labels = [f"{v:.{decimals}f}" for v in values]
        if all(float(label) == v for label, v in zip(labels, values)):
            return labels
    return [repr(v) for v in values]


def frameLogPath(trajectory: PathOrPattern, suffix: str = FRAME_LOG_SUFFIX) -> str:
    """Return the path of the frame log of a trajectory, with ``suffix`` in place of the extension."""
    return os.path.splitext(os.fspath(trajectory))[0] + suffix


@dataclass
class _Group:
    """Files that are sorted together, with the plan for their records and the files to write in
    ladder order."""
    plan: DemuxPlan
    logs: List[str]
    trajectories: List[str] = field(default_factory=list)
    indexes: List[XTCIndex] = field(default_factory=list)               # for the trajectories that are read


def _check_outputs(outputs: Sequence[str], inputs: Sequence[str], overwrite: bool) -> None:
    """Check that no output replaces an input, another output or, without ``overwrite``, an existing
    file."""
    files = [_file_key(path) for path in outputs]
    same = sorted({path for path, file in zip(outputs, files) if files.count(file) > 1})
    if same:
        raise ValueError(f"Two of the output files are the same file: {', '.join(same)}")
    taken = {_file_key(path) for path in inputs}
    clash = [path for path, file in zip(outputs, files) if file in taken]
    if clash:
        raise ValueError(f"{', '.join(clash)} would be both read and written. Choose another "
                         f"--out-prefix, or leave the sorted files out of the input.")
    existing = [path for path in outputs if os.path.exists(path)]
    if existing and not overwrite:
        raise FileExistsError(f"{', '.join(existing)} already exist{'s' if len(existing) == 1 else ''}. Pass "
                              "overwrite=True (--overwrite) to replace them.")
    for path in existing:
        if not os.path.isfile(path):
            raise ValueError(f"{path} is not a file that can be replaced.")
        open(path, "r+b").close()                                # a write-protected file raises an error and is kept


def _shared_header(logs: Sequence[str]) -> dict:
    """Return the header for the sorted logs.

    It is taken from the logs of the replicas, which must all describe the same system."""
    headers = [readHeader(path) for path in logs]
    for path, header in zip(logs[1:], headers[1:]):
        for key, what in (("format", "is not the same kind of log as"),
                          ("residues", "does not have the same titratable residues as"),
                          ("temperature_K", "was not run at the same temperature as")):
            if not (_sameResidues(header[key], headers[0][key]) if key == "residues" else header[key] == headers[0][key]):
                raise ValueError(f"{os.path.basename(path)} {what} {os.path.basename(logs[0])}.")
    # Only newer logs contain the number of protons in each state. If one of the logs has these
    # numbers, they are valid for all of them.
    residues = {residueId: next((header["residues"][residueId] for header in headers if header["residues"][residueId].get("protonCounts") is not None), own)
                for residueId, own in headers[0]["residues"].items()}
    return {**headers[0], "residues": residues, "sortedByPH": True}


def _write_frames(group: _Group, paths: Sequence[str]) -> None:
    """Copy every matched frame into the trajectory of the pH at which it was sampled."""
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
                sink.write(frame[16:])                           # box and coordinates, unchanged


def _write_logs(plan: DemuxPlan, header: dict, paths: Sequence[str]) -> None:
    """Copy every matched record into the log of the pH at which it was sampled."""
    with ExitStack() as opened:
        writers = [opened.enter_context(CpHMDLogWriter.create(path, header, overwrite=True, sync=False))
                   for path in paths]
        # The logs of all replicas are read side by side, each of them once and from start to end.
        # The log of each pH is therefore written in the order of the steps.
        streams = [enumerate(iterRecords(path)) for path in plan.logs]
        for t in range(len(plan)):
            for r, stream in enumerate(streams):
                wanted = plan.records[t, r]
                for index, record in stream:
                    if index == wanted:
                        writers[plan.pHIndex[t, r]].appendRecord(record)
                        break


#: This suffix is added to the names of the sorted files until all of them are complete.
_UNFINISHED = ".unfinished"


def _place(path: str) -> str:
    """Return the file that is written for a path. A symbolic link is followed, and the link itself
    is kept."""
    with suppress(FileNotFoundError):
        os.stat(path)                    # raises an error if a link leads back to itself
    while os.path.islink(path):          # the path is used as written, because missing/../a.pro is not a.pro
        path = os.path.join(os.path.dirname(path), os.readlink(path))
    return path


def _sort(groups: Sequence[_Group], overwrite: bool) -> None:
    """
    Write the files of all groups.

    Each file is first written under a temporary name next to its final path. When all files are
    complete, they are moved to their final paths one after the other. If the call fails before they
    are moved, for example because of a full disk or an interrupt, the existing files are unchanged
    and no new files are left behind.

    If the call is killed, its unfinished files remain. The next call then raises an error until
    they are deleted, because they could belong to a call that is still running.
    """
    outputs = [path for group in groups for path in group.trajectories + group.logs]
    inputs = [path for group in groups for path in [index.path for index in group.indexes] + group.plan.logs]
    _check_outputs(outputs, inputs, overwrite)
    headers = [_shared_header(group.plan.logs) for group in groups]
    places = {path: _place(path) for path in outputs}
    unfinished = {path: place + _UNFINISHED for path, place in places.items()}
    made: List[str] = []
    try:
        for name in unfinished.values():                         # create all of them before the first one is filled
            try:
                open(name, "xb").close()
            except FileExistsError:
                raise FileExistsError(f"{name} already exists. Either another process is writing it, or a process "
                                      "was killed while writing it. In the second case, delete the file.") from None
            made.append(name)
        for group, header in zip(groups, headers):
            if group.trajectories:
                _write_frames(group, [unfinished[path] for path in group.trajectories])
            _write_logs(group.plan, header, [unfinished[path] for path in group.logs])
        _check_outputs(outputs, inputs, overwrite)               # check again, because a file may have been created since
        for path, name in unfinished.items():
            with suppress(OSError):
                shutil.copymode(path, name)                      # keep the permissions of an existing file
            os.replace(name, places[path])
    except BaseException:
        for name in made:
            with suppress(OSError):
                os.remove(name)
        raise


def _group_logs(logs: Sequence[PathOrPattern], outPrefix: str, suffix: str) -> _Group:
    """Return the plan and the output files for :func:`demuxLogs`."""
    plan = planDemux(logs)
    return _Group(plan, [f"{outPrefix}{label}{suffix}" for label in pHLabels(plan.ladder)])


def demuxLogs(logs: Sequence[PathOrPattern], outPrefix: str = "pH_", *, suffix: str = ".pro",
               overwrite: bool = False) -> Tuple[DemuxPlan, List[str]]:
    """
    Sort one log per replica into one log per pH.

    Parameters
    ----------
    logs : sequence of str or path-like
        The logs of all replicas of a run. They can be protonation logs or frame logs, but not a
        mixture.
    outPrefix : str, default ``"pH_"``
        The beginning of the output names, which can contain a directory. The log at pH 4 is written
        to ``<outPrefix>4.0<suffix>``.
    suffix : str, default=".pro"
        The extension of the files that are written.
    overwrite : bool, default=False
        Replace existing files instead of raising an error. They are replaced when all new files are
        complete, so there must be space for both. Until then the names of the new files end in
        ``.unfinished``. If the call is killed, these files remain and must be deleted before the
        next call.

    Returns
    -------
    plan : DemuxPlan
        How the records were matched and assigned to the ladder.
    outputs : list of str
        The files that were written, in ladder order.
    """
    group = _group_logs(logs, outPrefix, suffix)
    _sort([group], overwrite)
    return group.plan, group.logs


def _group_trajectories(paths: Sequence[PathOrPattern], outPrefix: str, frameLogSuffix: str) -> _Group:
    """Return the plan and the output files for :func:`demuxXTC`."""
    trajectories = [os.fspath(path) for path in paths]
    frame_logs = [frameLogPath(path, frameLogSuffix) for path in trajectories]
    for trajectory, log in zip(trajectories, frame_logs):
        if not os.path.isfile(log):
            raise FileNotFoundError(
                f"{trajectory} has no frame log {log}, so the pH of its frames is not known. Write "
                f"trajectories through protonica.reporters.FrameLogReporter.")
        if not isFrameLog(readHeader(log)):
            raise ValueError(f"{log} is not a frame log. It does not have one record for each frame of "
                             f"{trajectory}.")
    indexes = [indexXTC(path) for path in trajectories]
    for index in indexes[1:]:
        if len(index) and len(indexes[0]) and index.natoms != indexes[0].natoms:
            raise ValueError(f"{index.path} has {index.natoms} atoms per frame, but {indexes[0].path} has "
                             f"{indexes[0].natoms}.")

    plan = planDemux(frame_logs, limits=[len(index) for index in indexes])
    notes = []
    for index, records in zip(indexes, plan.numRecords):
        name = os.path.basename(index.path)
        if index.trailing:
            notes.append(f"{name}: incomplete frame at the end left out")
        if records != len(index):
            notes.append(f"{name}: {_plural(len(index), 'frame')} but {_plural(records, 'record')} in its frame "
                         f"log, so only the first {min(records, len(index))} are used")
    plan.notes[:0] = notes
    if int(plan.steps.max()) > _XTC_INT32_MAX:
        plan.notes.append("the steps do not fit into the 32-bit field of an XTC frame, so the frames are "
                          "numbered from 0 (the frame logs contain the steps)")
    labels = pHLabels(plan.ladder)
    return _Group(plan, [f"{outPrefix}{label}{frameLogSuffix}" for label in labels],
                  [f"{outPrefix}{label}.xtc" for label in labels], indexes)


def demuxXTC(trajectories: Sequence[PathOrPattern], outPrefix: str = "pH_", *,
              frameLogSuffix: str = FRAME_LOG_SUFFIX, overwrite: bool = False
              ) -> Tuple[DemuxPlan, List[str]]:
    """
    Sort one XTC trajectory per replica into one per pH, with the help of their frame logs.

    Every frame is copied byte by byte. Only the step and the time in its header are replaced by
    those of the simulation, which are taken from the record of the frame. OpenMM writes the frame
    count times the report interval into these fields. If a step is too large for the 32-bit field,
    the frames are numbered from 0 instead. Each new trajectory gets its own frame log, so the step,
    the time and the protonation states of its frames are kept.

    Parameters
    ----------
    trajectories : sequence of str or path-like
        The XTC files of all replicas of a run. The frame log of ``X.xtc`` is ``X<frameLogSuffix>``.
    outPrefix : str, default ``"pH_"``
        The beginning of the output names. The frames at pH 4 are written to ``<outPrefix>4.0.xtc``,
        and their frame log is written to ``<outPrefix>4.0<frameLogSuffix>``.
    frameLogSuffix : str, default=".frames.pro"
        The suffix of the frame logs, both of those that are read and of those that are written.
    overwrite : bool, default=False
        Replace existing files instead of raising an error (see :func:`demuxLogs`).

    Returns
    -------
    plan : DemuxPlan
        How the frames were matched and assigned to the ladder.
    outputs : list of str
        The trajectories that were written, in ladder order.

    Raises
    ------
    FileNotFoundError
        If a trajectory has no frame log.
    ValueError
        If a file is not an XTC file, if the trajectories have different numbers of atoms, or if the
        frames cannot be matched and assigned to the ladder (see :func:`planDemux`).
    """
    group = _group_trajectories(trajectories, outPrefix, frameLogSuffix)
    _sort([group], overwrite)
    return group.plan, group.trajectories


# ============================================================
# Command line
# ============================================================

def _report(what: str, plan: DemuxPlan, outputs: Sequence[str], also: str = "") -> None:
    """Print a summary of one group of sorted files."""
    for note in plan.notes:
        print(f"note: {note}", file=sys.stderr)
    print(f"{len(plan.logs)} replicas, pH {', '.join(pHLabels(plan.ladder))}, "
          f"{_plural(len(plan), what)} per pH")
    print(f"wrote {outputs[0]} ... {outputs[-1]}{also}" if len(outputs) > 2 else
          f"wrote {', '.join(outputs)}{also}")


def main(argv: Optional[Sequence[str]] = None, prog: str = "python -m protonica.demux") -> int:
    """Run ``protonica demux FILES... [--out-prefix P] [--frame-log-suffix S] [--overwrite]``."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Sort the files of a pH replica-exchange run, which are one per replica, into one file per "
                    "pH. XTC trajectories are sorted with the frame logs next to them "
                    "(protonica.reporters.FrameLogReporter). Logs without a trajectory are sorted by their own "
                    "records.")
    parser.add_argument("files", nargs="+",
                        help="trajectories (.xtc) or logs (.pro) of all replicas, or glob patterns (quote the "
                             "patterns)")
    parser.add_argument("--out-prefix", default="pH_",
                        help="beginning of the output names <prefix><pH>.xtc, <prefix><pH>.frames.pro and "
                             "<prefix><pH>.pro, which can contain a directory (default: pH_)")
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
                f"{', '.join(other)}: only XTC trajectories (.xtc) and protonation or frame logs (.pro) can be "
                "sorted here. For other trajectory formats, protonica.demux.planDemux returns the replica and "
                "the frame number of every frame at each pH.")
        paired = {_file_key(frameLogPath(path, args.frame_log_suffix)) for path in trajectories}
        logs = [path for path in logs if _file_key(path) not in paired]
        frame_logs = [path for path in logs if isFrameLog(readHeader(path))]
        protonation_logs = [path for path in logs if path not in frame_logs]
        if trajectories and frame_logs:
            raise ValueError(
                f"{', '.join(frame_logs)}: the trajectories of these frame logs are not among the files. Give the "
                "frame logs together with their trajectories, or only frame logs.")

        groups = []                                              # each with a name for the content of its files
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

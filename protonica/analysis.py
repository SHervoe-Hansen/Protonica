"""
analysis.py: Titration curves and pKa values from the protonation logs of Protonica.

A constant-pH run writes a protonation log with a :class:`~protonica.reporters.ProtonationReporter`,
in the format of :mod:`protonica.io`. Each record of the log contains the pH and the protonation
state of every site at one step of the run. This module turns any set of such logs into titration
curves and fitted pKa values::

    from protonica.analysis import TitrationCurves

    curves = TitrationCurves.fromLogs("results/*.pro")   # one run per pH, or pH-REMD replicas
    curves.printTable()                                  # fitted pKa and Hill n per site
    curves.writeCSV("titration.csv")
    curves.writeJSON("pka.json")
    curves.plot("titration.png")                         # needs matplotlib

The same analysis is available from the command line::

    protonica analyze "results/*.pro" --out-prefix hewl

The records of all logs are grouped by the pH that is stored in each record, and they are ordered by
MD step within each pH. For independent runs with one log per pH, each group is the content of one
file. In pH replica exchange, every replica visits many pH values. The records of one pH then form
one continuous time series, in which each record comes from the replica that had this pH at that
step. If replicates wrote their records at the same steps, their logs can be given together, and a
burn-in is then discarded from the start of each replicate.

The curves are computed from protonation logs. A frame log, which a
:class:`~protonica.reporters.FrameLogReporter` writes next to a trajectory, contains the states at
the moments when the frames were saved. If it were used together with a protonation log, these
moments would be counted twice. Frame logs among the files are therefore left out, and a message
says so. If only frame logs are given, the curves are computed from the saved frames.

For each site and pH, the protonated fraction is the fraction of time that the site spends in its
most protonated macrostate. This macrostate depends on the residue:

- AS4 and GL4: any of the syn and anti microstates
- HIP: the doubly protonated ring
- LYS, CYS and TYR: the acid

A burn-in is discarded first, and each fraction has a block-averaged standard error. The curves are
fitted to the Hill equation

    f_protonated(pH) = 1 / (1 + 10^( n (pH - pKa) ))

by weighted least squares, in pure NumPy.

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

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
import warnings
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .io import _expand, _sameResidues, isFrameLog, isVoidRecord, loadLog, readHeader

PathOrPattern = Union[str, os.PathLike]

#: Reference pKa values. A residue is given by its number, or by its chain and its number (see
#: :meth:`TitrationCurves.compare`).
_Reference = Mapping[Union[int, str, Tuple[str, Union[int, str]]], Optional[float]]

_States = Dict[str, int]                                          # one record: {residueId: state index}
_Record = Tuple[int, float, _States, float]                       # (MD step, pH, states, box offset)
_At = Tuple[int, int]                                             # (MD step, index among the records of this step)
_Kept = Tuple[_States, int, float]                                # (states, replica that wrote them, box offset)
_Piece = Tuple[int, List[Tuple[_At, _Kept]]]                      # (last step of the run, its records at one pH)


# ============================================================
# Time series
# ============================================================

#: A fraction that is based on fewer changes of state than this is not reliable.
_ENOUGH_TRANSITIONS = 30

#: With fewer changes of state than this in all logs together, the error of a pKa cannot be
#: estimated either.
_ENOUGH_CHANGES = 6


def _checkBurnin(burnin: float) -> None:
    if not 0 <= burnin < 1:
        raise ValueError("burnin is the fraction of a series that is discarded. It must be at least 0 and less "
                         f"than 1, not {burnin:g}.")


def _afterBurnin(pieces: Sequence[_Piece], burnin: float) -> List[List[_Kept]]:
    """
    Return the records of each piece of one pH that remain after the burn-in.

    ``burnin`` is the fraction that is removed from the start of the run to which a piece belongs.
    This run is everything that was recorded at this pH up to the last step that is given with the
    piece (see :func:`_readRuns`). The burn-in is over when this fraction of the records has passed,
    and also this fraction of the time between the first and the last of them. The two criteria
    differ if the interval between the records was changed during the run.
    """
    steps = sorted({at for _, records in pieces for at, _ in records})
    left = []
    for last, records in pieces:
        count = bisect_right(steps, (last, math.inf))
        time = steps[0][0] + burnin * (steps[count - 1][0] - steps[0][0])
        end = max(steps[int(burnin * count)], (steps[bisect_right(steps, (time, math.inf)) - 1][0], 0))
        left.append([kept for at, kept in records if at >= end])
    return left


def _average(parts: Sequence[Sequence[int]], blocks: int = 10) -> Dict[str, Any]:
    """Return the statistics of :func:`blockAverage` for several series that follow one another.

    A change between the end of one series and the start of the next is not counted as a transition."""
    kept = [flag for part in parts for flag in part]
    if not kept:
        return {"f": float("nan"), "sem": float("nan"), "n_kept": 0,
                "n_transitions": 0, "drift": float("nan"), "verdict": "no samples"}
    f = sum(kept) / len(kept)
    transitions = sum(1 for part in parts for a, b in zip(part, part[1:]) if a != b)
    # A single record gives a fraction, but no standard error.
    sem = float("nan")
    limit = float("inf")
    fractions: List[float] = []
    if len(kept) > 1:
        n_blocks = min(blocks, max(2, len(kept) // 2))
        size = len(kept) // n_blocks
        fractions = [sum(kept[i * size:(i + 1) * size]) / size for i in range(n_blocks)]
        # Blocks of only a few records can all have the same fraction by chance. The error is then
        # calculated from the number of transitions, as SiteCurve._countingError does for the error
        # of a pKa.
        spread = f * (1.0 - f)
        sem = (statistics.stdev(fractions) / math.sqrt(len(fractions))
               or math.sqrt(spread * max(0.0, 4.0 * spread / max(1, transitions) - 1.0 / len(kept))))
        # If a series is equilibrated, the difference between its two halves has a standard error
        # that is twice the standard error of the mean. This error is estimated from the differences
        # between neighboring blocks, because a drift hardly affects them. The spread of all blocks
        # would include the drift itself.
        neighbors = sum((a - b) ** 2 for a, b in zip(fractions, fractions[1:]))
        limit = 3 * 2 * (math.sqrt(neighbors / (2 * (n_blocks - 1) * n_blocks)) or sem)
    half = len(kept) // 2
    drift = abs(sum(kept[:half]) / max(1, half) - sum(kept[half:]) / max(1, len(kept) - half))
    if transitions < _ENOUGH_TRANSITIONS:
        verdict = f"UNDER-SAMPLED ({transitions} transitions)"
    elif drift > limit:
        verdict = "STILL DRIFTING"
    else:
        verdict = "equilibrated within error"
    return {"f": f, "sem": sem, "n_kept": len(kept), "n_transitions": transitions,
            "drift": drift, "verdict": verdict, "blocks": tuple(fractions)}


def blockAverage(sequence: Sequence[int], *, burnin: float = 0.4, blocks: int = 10) -> Dict[str, Any]:
    """
    Return the fraction of ones in a 0/1 series after a burn-in, with its block standard error.

    Parameters
    ----------
    sequence : sequence of int
        One flag per record, which is 1 if the site is protonated and 0 otherwise.
    burnin : float, default=0.4
        The fraction of the series that is discarded from the start. It must be at least 0 and below
        1.
    blocks : int, default=10
        The number of blocks for the standard error.

    Returns
    -------
    dict
        A dictionary with these entries:

        - ``f``: the fraction.
        - ``sem``: the standard error of the fraction, from the blocks.
        - ``n_kept``: the number of records after the burn-in.
        - ``n_transitions``: the number of changes between 0 and 1 after the burn-in.
        - ``drift``: the absolute difference between the fractions of the first and the second half.
        - ``blocks``: the fraction of each block.
        - ``verdict``: ``"no samples"`` if there is no record after the burn-in. If there are fewer
          than 30 transitions, it is ``"UNDER-SAMPLED (N transitions)"`` with their number.
          Otherwise it is ``"STILL DRIFTING"`` if the two halves differ by more than three times the
          error of their difference. This error is estimated from the differences between
          neighboring blocks. In all other cases the verdict is ``"equilibrated within error"``.
    """
    _checkBurnin(burnin)
    return _average([sequence[int(burnin * len(sequence)):]], blocks)


def _protonation_logs(files: List[str]) -> Tuple[List[str], str]:
    """
    Remove the frame logs from a list of logs, unless the list contains only frame logs.

    Returns the logs to use, and a sentence that says what was left out. The sentence is ``""`` if
    nothing was left out.
    """
    frame_logs = [path for path in files if isFrameLog(readHeader(path))]
    if not frame_logs or len(frame_logs) == len(files):
        return files, ""
    note = (f"{len(frame_logs)} frame log{'' if len(frame_logs) == 1 else 's'} left out "
            f"({os.path.basename(frame_logs[0])}{', ...' if len(frame_logs) > 1 else ''}), because the curves are "
            "calculated from the protonation logs.")
    return [path for path in files if path not in frame_logs], note


class _Log:
    """A protonation log whose records are divided into stretches.

    A new stretch begins wherever the step count goes back."""

    def __init__(self, path: str) -> None:
        data = loadLog(path)
        self.path, self.residues, self.empty = path, data["residues"], not data["records"]
        self.sorted = data["sortedByPH"]
        self.stretches: List[List[_Record]] = []
        for record in data["records"]:
            if isVoidRecord(record):                  # a frame about which nothing is known
                continue
            if not self.stretches or record["step"] < self.stretches[-1][-1][0]:
                self.stretches.append([])
            self.stretches[-1].append((record["step"], float(record["pH"]), record["states"],
                                       record.get("boxOffset", math.nan)))
        self.pHs = {pH for stretch in self.stretches for _, pH, _, _ in stretch}
        self.first = self.stretches[0][0][0] if self.stretches else 0           # step of the first record
        self.last = max((stretch[-1][0] for stretch in self.stretches), default=0)              # the highest step
        self.replica = 0                                                                        # set by _numberReplicas


def _numberReplicas(logs: Sequence[_Log]) -> None:
    """
    Give each log the number of the replica, or of the run, that wrote it.

    Every job of an exchange may have written one log for each replica. The logs that begin at the
    same step then belong to one job. Within a job they are ordered by their file names, so the logs
    with the same position in each job come from the same replica. A job can have more or fewer logs
    than the others, for example because it died at once or because some of its files are missing.
    Each log of such a job is counted as a separate replica.
    """
    jobs: Dict[int, List[_Log]] = {}
    for log in logs:
        jobs.setdefault(log.first, []).append(log)
    sizes = Counter(len(job) for job in jobs.values())
    usual = max(sizes, key=lambda size: size * sizes[size], default=0)                      # the job size that covers the most logs
    others = 0
    for job in jobs.values():
        for place, log in enumerate(job):
            log.replica = place if len(job) == usual else usual + others
            others += len(job) != usual


class _Part:
    """Stretches that begin at the same step and have no record in common, such as those of the
    replicas of an exchange."""

    def __init__(self, begin: int, last: int) -> None:
        self.begin, self.last = begin, last                            # the last step of the longest stretch
        self.records: Dict[float, Dict[_At, _Kept]] = {}               # the records at each pH
        self.logs: Set[_Log] = set()


def _joinStretches(logs: Sequence[_Log]) -> List[_Part]:
    """
    Combine the stretches of all logs into parts, ordered by the steps at which they begin and end.

    The step count of a log goes back if a job was continued from files that are older than the last
    record of the previous job. The last steps were then simulated again.
    """
    # The longest stretches come first. If a job died at once, one or two of its replicas may have
    # written a record. The replicas of the job that was started in its place could otherwise be put
    # into one part with such a record.
    order = sorted((stretch[0][0], -stretch[-1][0], number, which)
                   for which, log in enumerate(logs) for number, stretch in enumerate(log.stretches))
    parts: List[_Part] = []
    for begin, last, number, which in order:
        records: Dict[float, Dict[_At, _Kept]] = {}
        before, nth = None, 0
        for step, pH, states, offset in logs[which].stretches[number]:
            nth = nth + 1 if step == before else 0                     # sweeps without dynamics in between
            before = step
            records.setdefault(pH, {})[step, nth] = states, logs[which].replica, offset
        for part in parts:
            if part.begin == begin and all(part.records[pH].keys().isdisjoint(records[pH])
                                           for pH in part.records.keys() & records.keys()):
                break
        else:
            part = _Part(begin, -last)
            parts.append(part)
        for pH in records:
            part.records.setdefault(pH, {}).update(records[pH])
        part.logs.add(logs[which])
    return sorted(parts, key=lambda part: (part.begin, part.last))


def _readRuns(files: List[str]
              ) -> Tuple[Dict[str, Dict[str, Any]], Optional[List[List[_States]]], Dict[float, List[_Piece]]]:
    """
    Read protonation logs and put the records of each pH in order.

    The steps do not always show which logs belong to the same run, because every job may have
    written a separate log. The records are therefore returned with the last step of the longest run
    to which they can belong. At each pH, the logs that begin at the first step are replicates, or
    the replicas of an exchange. A log that begins later may come from a later job of any of them.
    If there are several candidates, a warning says so.

    The function returns three objects:

    - The residue table that all logs share.
    - The records of every stretch, in the order in which they follow one another in the log. This
      is None if the logs were sorted by pH, because the next record in such a log may come from
      another replica.
    - ``{pH: [(last step of the run, records), ...]}``, with the records in the order of their
      steps.
    """
    if not files:
        raise ValueError("No protonation logs were given.")
    logs: List[_Log] = []
    residues: Dict[str, Dict[str, Any]] = {}
    for log in map(_Log, files):
        if log.empty:
            continue
        if logs and not _sameResidues(log.residues, residues):
            raise ValueError(f"{os.path.basename(log.path)} does not have the same titratable residues as the "
                             "other logs.")
        # Only newer logs contain the number of protons in each state. If one of the logs has these
        # numbers, they are valid for all of them.
        for residueId, own in log.residues.items():
            if residues.setdefault(residueId, own)["protonCounts"] is None:
                residues[residueId] = own
        if logs and log.sorted != logs[0].sorted:
            one, other = (log, logs[0]) if log.sorted else (logs[0], log)
            raise ValueError(f"{os.path.basename(one.path)} was sorted by pH (protonica demux) and "
                             f"{os.path.basename(other.path)} was not. Both kinds of logs contain the same "
                             "records. Pass the logs that the replicas wrote, and not the sorted ones.")
        logs.append(log)
    _numberReplicas(logs)
    parts = _joinStretches(logs)

    series: Dict[float, List[_Piece]] = {}
    unknown: Dict[str, int] = {}                      # logs that could continue several runs, with the first step of these runs
    for pH in sorted({pH for log in logs for pH in log.pHs}):
        having = [log for log in logs if pH in log.pHs]
        start = min(log.first for log in having)
        later = [log for log in having if log.first > start]
        end = max((log.last for log in later), default=start)
        longest = max(log.last for log in having)
        series[pH] = []
        runs: List[Set[_Log]] = []
        for part in parts:
            if pH in part.records:
                own = [log for log in part.logs if pH in log.pHs]
                # A log that begins later may belong to the run of any other log.
                last = longest if any(log.first > start for log in own) else max(end, *(log.last for log in own))
                series[pH].append((last, sorted(part.records[pH].items())))
                if part.begin == start and all(run.isdisjoint(part.logs) for run in runs):       # a log belongs to one run only
                    runs.append(part.logs)
        if len(runs) > 1:
            unknown.update({log.path: start for log in later})
    if unknown:
        path, start = next(iter(unknown.items()))
        more = f" and {len(unknown) - 1} more" if len(unknown) > 1 else ""
        warnings.warn(f"Several runs begin at step {start}, and a later job may have continued any of them "
                      f"({path}{more}). The shorter ones therefore lose more than their own burn-in, and the "
                      "errors can be too small. Analyze one replicate at a time. If the first job at a pH failed "
                      "and was started again, leave out the log of the failed job.", stacklevel=3)
    along = [[states for _, _, states, _ in stretch] for log in logs for stretch in log.stretches]
    return residues, None if logs and logs[0].sorted else along, series


def seriesByPH(paths: Union[PathOrPattern, Iterable[PathOrPattern]]
                 ) -> Tuple[Dict[str, Dict[str, Any]], Dict[float, List[Dict[str, int]]]]:
    """
    Read protonation logs and group their records into one time series per pH.

    Parameters
    ----------
    paths : str or path-like, glob pattern, or iterable of them
        The logs. Independent runs have one log per pH, and a pH replica exchange has one log per
        replica. Frame logs among the protonation logs are left out, with a warning. For the logs of
        replicates, see :meth:`TitrationCurves.fromLogs`.

    Returns
    -------
    residues : dict
        The residue table that all logs share, ``{residueId: {name, chain, resSeq, insertionCode,
        possible_states, protonCounts}}``.
    series : dict of {float: list of dict}
        ``{pH: [states, ...]}``, where each ``states`` is a record ``{residueId: stateIndex}``. The
        records are in the order of the MD steps. Replicates have the same steps, so their runs are
        placed one after another. If a burn-in is then removed from the start of a series, only the
        first run loses it. :meth:`TitrationCurves.fromLogs` removes a burn-in from every run.

    Raises
    ------
    FileNotFoundError
        If one of the paths or patterns matches no file.
    ValueError
        If the logs describe different residues, or if some of them were sorted by pH and others
        were not.
    """
    files, left_out = _protonation_logs(_expand(paths))
    if left_out:
        warnings.warn(left_out, stacklevel=2)
    residues, _, series = _readRuns(files)
    return residues, {pH: [states for _, records in pieces for _, (states, _, _) in records]
                      for pH, pieces in series.items()}


def _offsets(left: Mapping[float, List[List[_Kept]]], writers: Mapping[float, np.ndarray]) -> Optional[Dict[float, float]]:
    """
    Return the box offset at each pH, which is the mean of the offsets in the records.

    The box offset is the number of pH units by which the pKa values of a run are too high because
    of its box. The result is ``None`` if the records do not contain it. ``left`` contains the
    records without the burn-in, and ``writers`` contains the number of the replica that wrote each
    of them.
    """
    said = {pH: np.array([offset for piece in pieces for _, _, offset in piece]) for pH, pieces in left.items()}
    known = [bool(np.isfinite(offsets).all()) for offsets in said.values()]
    if not any(np.isfinite(offsets).any() for offsets in said.values()):
        return None
    if not all(known):
        raise ValueError("Some of these records contain the pKa offset of their simulation box, and some do not. "
                         "Give one offset for all of them with boxOffset=, or with --box-offset of the protonica "
                         "analyze command. Use 0 for no correction, and for runs with the hybrid engine.")
    # The box of a replica is judged by the mean over all its records. In an exchange, a replica may
    # have only a few records at one pH. A single record says little, because the volume fluctuates.
    # In the box of a model compound, the offset fluctuates by about 0.16 pH units.
    replicas, offsets = np.concatenate([writers[pH] for pH in said]), np.concatenate(list(said.values()))
    counts = np.maximum(np.bincount(replicas), 1)
    means = np.bincount(replicas, offsets) / counts
    errors = np.sqrt(np.maximum(np.bincount(replicas, offsets**2) / counts - means**2, 0.0) / counts)
    here = {pH: np.unique(writers[pH]) for pH in said}
    unlike = [pH for pH, own in here.items() if np.ptp(means[own]) > _ONE_BOX + 4.0 * errors[own].max()]
    if unlike:
        worst = max(unlike, key=lambda pH: np.ptp(means[here[pH]]))
        more = f" (and at {len(unlike) - 1} more values)" if len(unlike) > 1 else ""
        warnings.warn(f"The runs at pH {worst:g}{more} used boxes with offsets from "
                      f"{means[here[worst]].min():.2f} to {means[here[worst]].max():.2f}. The pH values at which "
                      "they sample the protein differ by as much, but the runs are averaged into one point. "
                      "Analyze runs with such different boxes separately.", stacklevel=3)
    return {pH: float(np.mean(offsets)) for pH, offsets in said.items()}


#: The records of two runs can be combined into one point if their box offsets differ by no more
#: than this.
_ONE_BOX = 0.1


def protonatedFlags(forcefieldXML: Union[None, str, Sequence[str]] = None) -> Dict[str, List[int]]:
    """
    Return which states of each residue belong to its most protonated macrostate.

    The result is ``{residue name: [1 or 0 for each state index]}``, with 1 for the states of the
    most protonated macrostate. It is read from the constant-pH force field, so it matches the state
    indices that the simulation writes to its logs. The default is the shipped
    ``amber10-constph.xml``. If the states are in a file that adds to another force field, the files
    of this force field must be given before it.
    """
    from . import DATA_DIR
    from .cphforcefield import CpHForceField
    files = [forcefieldXML] if isinstance(forcefieldXML, (str, os.PathLike)) else list(forcefieldXML or [os.path.join(str(DATA_DIR), "amber10-constph.xml")])
    try:
        forcefield = CpHForceField(*files)
    except (OSError, ValueError):
        raise
    except Exception as error:                                       # OpenMM raises this for a file that it cannot read
        raise ValueError(f"{' with '.join(map(str, files))} cannot be read as a force field "
                         f"({type(error).__name__}: {error}). A file that extends another one must come after it.") from error
    return {name: _mostProtonated([state.protonCount for state in forcefield.getResidueStates(name)]) for name in forcefield.listTitratableResidues()}


def _mostProtonated(counts: Sequence[int]) -> List[int]:
    """Return 1 for each state with the highest number of protons, and 0 for the others."""
    return [1 if count == max(counts) else 0 for count in counts]


# ============================================================
# Hill fit
# ============================================================

def hill(pH, pKa: float, n: float):
    """Return the value of the Hill titration curve ``1 / (1 + 10^(n (pH - pKa)))``."""
    return 1.0 / (1.0 + 10.0 ** np.minimum(n * (np.asarray(pH, float) - pKa), 300.0))        # avoids an overflow


#: The lowest and the highest Hill coefficient that the fit allows.
_HILL_BOUNDS = (0.1, 5.0)

#: The notes of :func:`fitHill` for an extrapolated pKa. The points then do not include the pH at
#: which the curve falls.
_BARELY, _OUTSIDE = "barely titrates in range", "pKa outside sampled pH (extrapolated)"


def _enumerated(names: Sequence[str]) -> str:
    """Return the names as they are listed in a sentence, for example ``"3, 4 and 5"``."""
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _varianceOfMean(blocks: np.ndarray) -> float:
    """
    Return the variance of the mean of a series, from the averages of its consecutive blocks.

    Neighboring blocks are similar if a site changes its state slowly. The variance is then larger
    than for the same number of independent blocks. The factor is (1 + r) / (1 - r), where r is the
    correlation between neighbors. If r is estimated from a few blocks, it is too small by one over
    their number, so this amount is added. The corrected r is limited to 0.8, because ten blocks do
    not show whether a higher value comes from a correlation or from a drift.
    """
    off = blocks - blocks.mean()
    squares = float(off @ off)
    if squares == 0.0:
        return 0.0
    r = min(max(0.0, float(off[1:] @ off[:-1]) / squares + 1.0 / blocks.size), 0.8)
    return squares / (blocks.size - 1) / blocks.size * (1.0 + r) / (1.0 - r)


def fitHill(pH: Sequence[float], fraction: Sequence[float], sem: Sequence[float],
            blocks: Optional[Sequence[Sequence[float]]] = None) -> Tuple[float, float, float, str]:
    """
    Fit the Hill equation to a titration curve by weighted least squares.

    The fit starts from the best point of a grid over the pKa and *n*. A damped Gauss-Newton method
    then refines it. Each point is weighted by the inverse of its variance. Errors below 0.02 are
    raised to this value, so that a fraction of exactly 0 or 1, whose error is zero, does not
    dominate the fit. A point without a finite error is given an error of 0.05.

    For the standard error of the pKa, the errors of the points are propagated through the fit,
    without the minimum value. If the points scatter around the curve by more than their errors, the
    result is multiplied by the square root of the reduced chi-square. It is not made smaller if
    they scatter by less, because a small scatter does not prove that the points are precise. If
    only one or two of them are in the range where the curve falls, the curve passes through them
    whatever their errors are.

    In the chi-square, the minimum of 0.02 is applied to the points on a plateau. Their own errors
    come from the few times that the site left the plateau, and they are not a reliable measure. For
    the points in the range where the curve falls, the minimum is 0.002. A point whose error is 0,
    for example because it is all or nothing, is left out of the chi-square. Its distance from the
    curve is used as its error.

    One or two points in the range where the curve falls hardly determine *n*. If *n* is at its
    bound (0.1 or 5), they do not determine it at all. The points can still show between which pH
    values the pKa is. A point is clearly above or below one half if the difference is more than
    twice its error. If the points at the lowest pH values are clearly above one half and those at
    the highest pH values are clearly below it, the pKa is between these two groups. Its error is
    then at most that of a pKa that may be anywhere between them. This is the distance between the
    groups divided by the square root of 12. An extrapolated pKa has no error.

    Parameters
    ----------
    pH, fraction, sem : sequence of float
        The points of the curve, with the protonated fraction at each pH and its standard error.
    blocks : sequence of sequences of float, optional
        The fractions of each point in consecutive blocks of time that all points share. When the
        replicas of an exchange swap their pH, they take their states along. The fractions at
        neighboring pH values therefore rise and fall together, and the pKa varies by more than it
        would if they were independent. If a site changes its state slowly, the fractions also stay
        high or low for a while. The blocks show both effects. A second error of the pKa is
        calculated from them, and the larger of the two errors is returned. The blocks are not used
        if the points do not all have the same number of them.

    Returns
    -------
    pKa, pKaSD, n : float
    note : str
        ``"too few pH points"``, ``"barely titrates in range"``, ``"pKa outside sampled pH
        (extrapolated)"``, or an empty string.
    """
    pH = np.asarray(pH, float)
    f = np.asarray(fraction, float)
    ok = np.isfinite(pH) & np.isfinite(f)
    pH, f = pH[ok], f[ok]
    sem = np.asarray(sem, float)[ok]
    together = None
    if blocks is not None and len({len(own) for own in blocks}) == 1 and len(blocks[0]) > 1:
        together = np.asarray(blocks, float)[ok]
    if pH.size < 3:
        return float("nan"), float("nan"), float("nan"), "too few pH points"
    error = np.where(np.isfinite(sem), sem, 0.05)
    w = 1.0 / np.clip(error, 0.02, None) ** 2

    best, best_sse = (float(np.median(pH)), 1.0), np.inf
    for pk in np.arange(pH.min() - 3.0, pH.max() + 3.0 + 1e-9, 0.1):
        for nn in np.arange(0.3, 2.51, 0.1):
            r = hill(pH, pk, nn) - f
            sse = float(np.sum(w * r * r))
            if sse < best_sse:
                best_sse, best = sse, (pk, nn)
    pka, n = best

    ln10 = math.log(10.0)
    lam = 1e-3
    for _ in range(100):
        fm = hill(pH, pka, n)
        g = fm * (1.0 - fm) * ln10
        j_pka, j_n = g * n, -g * (pH - pka)
        r = f - fm
        jtwj = np.array([[np.sum(w * j_pka * j_pka), np.sum(w * j_pka * j_n)],
                         [np.sum(w * j_pka * j_n), np.sum(w * j_n * j_n)]])
        jtwr = np.array([np.sum(w * j_pka * r), np.sum(w * j_n * r)])
        try:
            step = np.linalg.solve(jtwj + lam * np.diag(np.diag(jtwj) + 1e-12), jtwr)
        except np.linalg.LinAlgError:
            break
        pka_new, n_new = pka + step[0], np.clip(n + step[1], *_HILL_BOUNDS)
        if np.sum(w * (hill(pH, pka_new, n_new) - f) ** 2) <= np.sum(w * r * r):
            pka, n, lam = pka_new, n_new, max(lam * 0.5, 1e-6)
            if abs(step[0]) < 1e-5 and abs(step[1]) < 1e-5:
                break
        else:
            lam = min(lam * 4.0, 1e3)

    fm = hill(pH, pka, n)
    g = fm * (1.0 - fm) * ln10
    slopes = np.stack([g * n, -g * (pH - pka)])
    known = error > 0
    scatter = ((f - fm) / np.clip(error, np.where(abs(fm - 0.5) < 0.4, 0.002, 0.02), None))[known]
    chi2_red = float(np.sum(scatter ** 2)) / max(1, scatter.size - 2)
    # A point with an error of zero is usually all or nothing. Its distance from the curve is used
    # as its error. This distance is almost zero on a plateau, and it is large if the run was stuck
    # at a pH where the curve falls.
    error = np.where(known, error, abs(f - fm))
    pka_sd = float("nan")
    if n not in _HILL_BOUNDS and known.any():
        try:
            moved = np.linalg.solve((w * slopes) @ slopes.T, w * slopes)[0]     # how much each point moves the pKa
            variance = float(np.sum((moved * error) ** 2))
            if together is not None:
                variance = max(variance, _varianceOfMean(moved @ together))
            pka_sd = math.sqrt(variance * max(1.0, chi2_red))
        except np.linalg.LinAlgError:
            pass
    before = pH[pH < min(pH[f - 2.0 * error <= 0.5], default=math.inf)]
    after = pH[pH > max(pH[f + 2.0 * error >= 0.5], default=-math.inf)]
    if before.size and after.size:
        pka_sd = float(np.fmin(pka_sd, (after.min() - before.max()) / math.sqrt(12.0)))

    note = ""
    # In a narrow scan around the pKa, the fraction can also change by less than this, but it falls
    # from above one half to below it. A flat curve can do the same, so the Hill coefficient is
    # checked as well.
    if f.max() - f.min() < 0.3 and not (before.size and after.size and n > 0.5):
        note = _BARELY
    elif not pH.min() <= pka <= pH.max():
        note = _OUTSIDE
    if note:                                                # the points do not show how far off an extrapolated pKa is
        pka_sd = float("nan")
    return float(pka), pka_sd, float(n), note


# ============================================================
# Titration curves
# ============================================================

@dataclass
class CurvePoint:
    """
    The protonated fraction of one site at one pH, with its block error and its sampling.

    ``pH`` is the pH that was set for the run. Because of its box, the run shows the protein as it
    is at :attr:`correctedPH`, which is lower by ``boxOffset``. The curve is fitted to the corrected
    pH, and a plot of the fraction should use it as well.
    """

    pH: float
    fraction: float
    sem: float
    numTransitions: int
    numSamples: int
    verdict: str
    blocks: Tuple[float, ...] = ()                                 # the fraction in each block used for ``sem``
    boxOffset: float = 0.0

    @property
    def correctedPH(self) -> float:
        """The pH to which the fraction belongs. This is the pH of the run minus the offset of its
        box."""
        return self.pH - self.boxOffset


@dataclass
class SiteCurve:
    """
    The titration curve of one site, with its Hill parameters once it is fitted.

    ``pKaSD`` is the standard error of the pKa. It is NaN if no error can be given, for example
    because the pKa is extrapolated or because no point is in the range where the curve falls.

    ``numChanges`` is the number of times that the site was protonated or deprotonated along the
    logs. In a pH replica exchange, this is not the sum of the transitions at every pH. If two
    replicas in different states swap their pH, there is a transition at both pH values, although
    neither site changed its state. ``numChanges`` is ``None`` if it is not known, which is the case
    for logs that were sorted by pH.
    """

    residueId: str
    resname: str
    resSeq: int
    chain: str
    points: List[CurvePoint] = field(default_factory=list)
    pKa: float = float("nan")
    pKaSD: float = float("nan")
    hillN: float = float("nan")
    note: str = ""
    numChanges: Optional[int] = None
    insertionCode: str = ""
    # The two pH values between which an all-or-nothing curve falls, and whether another site has
    # the same name, number and chain.
    _between: Optional[Tuple[float, float]] = field(default=None, init=False, repr=False)
    _namesake: bool = field(default=False, init=False, repr=False)
    # For each replica, the number of records in which the site was protonated, minus the number
    # that is expected from the average fractions at the same pH values.
    _beyond: Sequence[float] = field(default=(), init=False, repr=False)

    @property
    def label(self) -> str:
        """A label such as ``"AS4 52 (A)"``.

        If the residue has an insertion code, the code follows the number, as in ``"AS4 52A (H)"``.
        If another site has the same label, the index of the residue in the topology is added."""
        chain = self.chain.strip()                     # in a PDB file, a chain without a name is a blank
        return (f"{self.resname} {self._number}" + (f" ({chain})" if chain else "")
                + (f" (index {self.residueId})" if self._namesake else ""))

    @property
    def _number(self) -> Union[int, str]:
        """The name of the residue in a table of reference values. This is its number, followed by
        its insertion code if it has one."""
        return f"{self.resSeq}{self.insertionCode}" if self.insertionCode else self.resSeq

    def _reference(self, reference: Optional[_Reference]) -> Optional[float]:
        """Return the value of ``reference`` for this residue. A value for its chain and number is
        preferred to one for its number in any chain."""
        numbers = (self._number, str(self._number))
        for key in (*((self.chain.strip(), number) for number in numbers), *numbers):
            if reference is not None and key in reference:
                return reference[key]
        return None

    @property
    def _bracketed(self) -> bool:
        """True if the site has a pKa that is not extrapolated. The curve then falls within the
        sampled pH range."""
        return math.isfinite(self.pKa) and not self.note.startswith((_BARELY, _OUTSIDE))

    @property
    def _rare(self) -> bool:
        """True if the site is known to have changed its state too few times to estimate an error."""
        return self.numChanges is not None and self.numChanges < _ENOUGH_CHANGES

    def _deviation(self, reference: Optional[_Reference]) -> Optional[float]:
        """Return the pKa minus the value of ``reference``.

        The result is None if there is no reference value. It is also None if the pKa is
        extrapolated or based on too few changes of state, because it is then not known how far off
        the pKa is."""
        ref = self._reference(reference)
        return self.pKa - ref if ref is not None and self._bracketed and not self._rare else None

    @property
    def _weight(self) -> float:
        """The number of additional protonated records if the pKa is higher by 1 / ln 10."""
        return sum(p.numSamples * p.fraction * (1.0 - p.fraction) for p in self.points if p.numSamples)

    def _countingError(self, burnin: float) -> float:
        """
        Return the pKa error that follows from the number of times the site changed its state.

        If a site has no memory, each change of state is independent of how the site came to its
        present state. Its pKa then has the standard error 2 / (ln 10 sqrt(K)) after K changes at
        all pH values together. This holds for independent runs and for an exchange, whatever the pH
        values are and however fast the site changes its state. The error is larger for a site with
        a memory.

        If the records are so far apart that changes between two of them are missed, K is too small.
        The second term under the square root corrects for this. For independent records it is half
        of the first term. Many short replicates that begin in randomly drawn states contain more
        information than their number of changes shows.
        """
        changes = (1.0 - burnin) * self.numChanges
        return math.sqrt(max(0.0, 4.0 / changes - 1.0 / self._weight)) / math.log(10.0) if self._weight else 0.0

    def _spreadError(self) -> float:
        """
        Return the error of the pKa that follows from the differences between the replicas.

        If the protein has a different conformation in one replica than in the others, the site is
        protonated more or less often in this replica. This is the case at each pH that the replica
        visits. If the conformation changes slowly and the site changes its state quickly, the
        number of changes does not show this. The blocks of time do not show it either, because they
        are averaged over all replicas. The replicas are independent, so the uncertainty of their
        sum follows from how much they differ.

        If there is only one run at each pH, this run is the average, and no difference is found.
        The scatter of the points around the curve then shows how much the runs differ.
        """
        number = len(self._beyond)
        if number < 2 or not self._weight:
            return 0.0
        return math.sqrt(number / (number - 1) * sum(more * more for more in self._beyond)) / (math.log(10.0) * self._weight)

    def _judge(self, burnin: float) -> None:
        """
        Check how well the points support the fitted pKa, and describe the result in :attr:`note`.

        Only the points that determine the pKa are considered. These are the points in the pH range
        where the curve falls. The range begins with the first point that is less than 80 %
        protonated, and it ends with the last one that is more than 20 % protonated. A point outside
        this range has few transitions even in a good run. If every point is all or nothing, no
        error and no Hill coefficient can be fitted, and both are set to NaN. If the site never
        changed its state, the fractions are those with which the runs began, and the pKa is set to
        NaN as well.

        The error of the pKa is at least the error that follows from the number of changes
        (:meth:`_countingError`). If a site changes its state slowly, its few blocks are similar and
        do not show how little it was sampled. If there are only a handful of changes, no error is
        given at all. The error is also at least the one that follows from the differences between
        the replicas (:meth:`_spreadError`). Both errors are calculated for a Hill coefficient of 1.
        If sites take up their protons together, the curve is steeper and its pKa varies less. The
        calculated error is then too large, by a factor of up to *n*.
        """
        notes = [self.note] if self.note else []
        if self.numChanges == 0:
            self.pKa = self.pKaSD = self.hillN = float("nan")
            self.note = ", ".join([*notes, "no change of state in any log"])
            return
        points = sorted(self.points, key=lambda p: p.pH)
        first = min((p.pH for p in points if p.fraction < 0.8), default=points[-1].pH)
        last = max((p.pH for p in points if p.fraction > 0.2), default=points[0].pH)
        deciding = [p for p in points if min(first, last) <= p.pH <= max(first, last)]
        before, after = [p.correctedPH for p in points if p.pH < first], [p.correctedPH for p in points if p.pH > last]
        if before and after and all(min(p.fraction, 1 - p.fraction) <= 0.02 for p in points):
            notes.append(f"all or nothing at every pH, so the pKa is between {round(before[-1], 2):g} and "
                         f"{round(after[0], 2):g}")
            self.pKaSD = self.hillN = float("nan")
            self._between = before[-1], after[0]
        elif self.hillN in _HILL_BOUNDS:
            notes.append("Hill n at its bound")
        few, drifting = ([f"{p.pH:g}" for p in deciding if p.verdict.startswith(verdict)]
                         for verdict in ("UNDER-SAMPLED", "STILL DRIFTING"))
        if self._rare and self._bracketed:
            self.pKaSD = float("nan")
            notes.append(f"{self.numChanges} change{'s' * (self.numChanges > 1)} of state in all logs, too few for "
                         f"an error")
        elif few:
            notes.append(f"under-sampled at pH {_enumerated(few)}")
        elif self.numChanges is not None and self.numChanges < _ENOUGH_TRANSITIONS:
            notes.append(f"under-sampled, only {self.numChanges} change{'s' * (self.numChanges > 1)} of state in all logs")
        if drifting:
            notes.append(f"still drifting at pH {_enumerated(drifting)}")
        self.note = ", ".join(notes)
        if self.numChanges is not None and math.isfinite(self.pKaSD):
            self.pKaSD = max(self.pKaSD, self._countingError(burnin), self._spreadError())


class TitrationCurves:
    """
    The titration curves and Hill-fit pKa values of all sites, from a set of protonation logs.

    Use :meth:`fromLogs` to create an object from the logs. The curves are fitted when the object is
    created.

    Attributes
    ----------
    sites : list of SiteCurve
        One curve per titratable site, ordered by chain and residue number.
    pHValues : list of float
        The sampled pH values, as they were set for the runs.
    numLogs : int
        The number of logs that were read.
    burnin : float
        The fraction that was discarded from the start of each run as a burn-in.
    boxOffset : float or None
        The number of pH units by which the pKa values of the runs are too high, because their boxes
        contain less water than those of the calibration. If the boxes differ, this is the mean. The
        pKa values are corrected for it. ``None`` means that the offset is not known and that the
        values are not corrected.
    """

    def __init__(self, sites: List[SiteCurve], pHValues: List[float], numLogs: int,
                 burnin: float, boxOffset: Optional[float] = 0.0) -> None:
        self.sites = sites
        self.pHValues = pHValues
        self.numLogs = numLogs
        self.burnin = burnin
        self.boxOffset = boxOffset
        labels = Counter(site.label for site in sites)
        for site in [site for site in sites if labels[site.label] > 1]:
            site._namesake = True
        for site in self.sites:
            site.pKa, site.pKaSD, site.hillN, site.note = fitHill(
                [p.correctedPH for p in site.points], [p.fraction for p in site.points],
                [p.sem for p in site.points], [p.blocks for p in site.points])
            if math.isfinite(site.pKa):
                site._judge(burnin)

    @classmethod
    def fromLogs(cls, paths: Union[PathOrPattern, Iterable[PathOrPattern]], *,
                  burnin: float = 0.4, forcefieldXML: Union[None, str, Sequence[str]] = None,
                  boxOffset: Optional[float] = None) -> "TitrationCurves":
        """
        Read protonation logs and fit the titration curve of every site.

        The logs can come from independent runs with one log per pH, from the replicas of a pH
        replica exchange, or from replicates of either.

        Parameters
        ----------
        paths : str or path-like, glob pattern, or iterable of them
            The logs. An error is raised if a path or pattern matches no file. The logs of several
            replicates can be given together under two conditions. The replicates must have written
            their records at the same steps, from the first one on. Each of them must also have kept
            a single log, or one for each replica of its exchange. If every job of a replicate wrote
            a separate log, read one replicate at a time. The steps do not show which replicate a
            job continued, and a warning says so. If the first job at a pH failed and was started
            again, leave out the logs of the failed job. They look like those of a replicate, and a
            part of the burn-in would be included in the average.
        burnin : float, default=0.4
            The fraction of the run that is discarded as equilibration. It must be at least 0 and
            below 1. The burn-in at a pH is over when this fraction of the records at that pH has
            passed. The same fraction of the MD steps from the first of them to the last must have
            passed as well. A log that begins later than another one is treated as the log of a
            later job. If replicates wrote their records at the same steps, with one log each, a
            burn-in is removed from each of them.
        forcefieldXML : str or sequence of str, optional
            The constant-pH force field of the run. It is needed for logs from before the first
            release, which do not contain the number of protons in each state. The default is the
            shipped amber10 file. A residue for which it has no states, such as the ff19SB termini
            NALA and CALA4, is left out with a warning.
        boxOffset : float, optional
            The number of pH units by which the pKa values of the runs are too high, because their
            boxes contain less water than those of the calibration
            (:func:`protonica.calibration.boxOffset`). The pKa values are corrected for it, and 0
            means no correction. By default the offset is read from the logs. Logs that do not
            contain it are not corrected. This applies to older logs and to those of a membrane.
        """
        _checkBurnin(burnin)
        if boxOffset is not None:
            if not math.isfinite(boxOffset):
                raise ValueError(f"boxOffset must be a number in pH units, not {boxOffset}.")
            boxOffset = float(boxOffset)                             # a plain float, which writeJSON() can write
        files, left_out = _protonation_logs(_expand(paths))
        if left_out:
            warnings.warn(left_out, stacklevel=2)
        residues, stretches, series = _readRuns(files)
        if stretches is None:
            warnings.warn("These logs were sorted by pH (protonica demux). In sorted logs, a swap of two "
                          "replicas looks like a change of state, so even a site that never changed its state "
                          "gets a pKa. Pass the logs that the replicas wrote instead.", stacklevel=2)
        left = {pH: _afterBurnin(pieces, burnin) for pH, pieces in series.items()}
        writers = {pH: np.array([replica for piece in pieces for _, replica, _ in piece], dtype=int)
                   for pH, pieces in left.items()}
        offsets = {pH: boxOffset for pH in left} if boxOffset is not None else _offsets(left, writers)
        heard = sorted({int(replica) for own in writers.values() for replica in np.unique(own)})
        silent = [meta for meta in residues.values() if meta.get("protonCounts") is None]
        flags = protonatedFlags(forcefieldXML) if silent else {}
        unknown = sorted({meta["name"] for meta in silent if meta["name"] not in flags})
        if unknown:
            warnings.warn(
                f"The force field {forcefieldXML or 'shipped with Protonica'} has no protonation states for the "
                f"logged residues {unknown}, so they are left out. Pass the force field of the run "
                "(forcefieldXML=, or --forcefield of the protonica analyze command).", stacklevel=2)
        sites: List[SiteCurve] = []
        for residueId, meta in residues.items():
            protonated = flags.get(meta["name"]) if meta.get("protonCounts") is None else _mostProtonated(meta["protonCounts"])
            if protonated is None:
                continue
            if any(s >= len(protonated) for s in meta["possible_states"]):
                raise ValueError(
                    f"{meta['name']} ({residueId}) has the states {list(meta['possible_states'])} in the log, but "
                    f"the force field {forcefieldXML or 'shipped with Protonica'} defines {len(protonated)}. Pass "
                    "the force field of the run.")
            site = SiteCurve(residueId, meta["name"], int(meta["resSeq"]), meta["chain"],
                             insertionCode=meta["insertionCode"])
            if stretches is not None:
                along = [[protonated[states[residueId]] for states in stretch] for stretch in stretches]
                site.numChanges = sum(1 for flagged in along for a, b in zip(flagged, flagged[1:]) if a != b)
            beyond = np.zeros(len(files))
            for pH, pieces in left.items():
                flagged = [[protonated[states[residueId]] for states, _, _ in piece] for piece in pieces]
                stats = _average(flagged)
                site.points.append(CurvePoint(pH, stats["f"], stats["sem"], stats["n_transitions"],
                                              stats["n_kept"], stats["verdict"], stats["blocks"],
                                              0.0 if offsets is None else offsets[pH]))
                beyond += np.bincount(writers[pH], np.concatenate([*flagged, []]) - stats["f"], len(files))
            site._beyond = [float(more) for more in beyond[heard]]
            sites.append(site)
        ordered = sorted(sites, key=lambda s: (s.chain, s.resSeq, s.insertionCode))
        return cls(ordered, sorted(series), len(files), burnin,
                   float(np.mean(list(offsets.values()))) if offsets else None)

    # ------------------------------------------------------------------ results

    def pka(self) -> Dict[str, float]:
        """Return the fitted pKa values as ``{label: fitted pKa}``."""
        return {site.label: site.pKa for site in self.sites}

    def compare(self, reference: _Reference) -> Dict[str, Any]:
        """
        Compare the fitted pKa values with reference values, for example ``{52: 3.7}``.

        A residue can be given by its number, which stands for the residue with this number in every
        chain. It can also be given by its chain and its number, as in ``{("A", 52): 3.7}``. If both
        are present, the value for the chain is used. The number can be a string, and it must be one
        if it has an insertion code (``"52A"``). A site is not compared if the reference has no
        value for it, or if the value is ``None``.

        If the curve of a site does not fall within the sampled pH values, its pKa is extrapolated
        or missing. Such a site is left out of the averages and listed separately. The same applies
        to a site that changed its state too few times for an error. Its pKa may be far off, and it
        is not known by how much.

        Returns
        -------
        dict
            ``{"n": sites compared, "mae": ..., "rmse": ..., "leftOut": [label, ...]}``, with the
            errors in pKa units.
        """
        deltas = {site.label: site._deviation(reference) for site in self.sites
                  if site._reference(reference) is not None}
        known = [delta for delta in deltas.values() if delta is not None]
        return {"n": len(known), "mae": float(np.mean(np.abs(known))) if known else float("nan"),
                "rmse": float(math.sqrt(np.mean(np.square(known)))) if known else float("nan"),
                "leftOut": [label for label, delta in deltas.items() if delta is None]}

    # ------------------------------------------------------------------ output

    def printTable(self, reference: Optional[_Reference] = None, title: str = "pKa", file=None) -> None:
        """Print a table of the fitted pKa values.

        If a ``reference`` is given, in the same form as for :meth:`compare`, the table also
        contains the deviation from it."""
        file = file or sys.stdout
        print(f"\n━━━ {title} ━━━", file=file)
        ref_head = f"{'pKa (ref)':>11}{'Δ':>8}" if reference is not None else ""
        print(f"  {'residue':<14}{'pKa (fit)':>14}{ref_head}{'Hill n':>8}   note", file=file)
        for site in self.sites:
            pka = f"{site.pKa:.2f}" if math.isfinite(site.pKa) else "--"
            sd = f"±{site.pKaSD:.2f}" if math.isfinite(site.pKaSD) else ""
            row = f"  {site.label:<14}{(pka + ' ' + sd).strip():>14}"
            if reference is not None:
                ref, delta = site._reference(reference), site._deviation(reference)
                row += f"{ref:>11.2f}" if ref is not None else f"{'--':>11}"
                row += f"{delta:>+8.2f}" if delta is not None else f"{'':>8}"
            hillN = f"{site.hillN:.2f}" if math.isfinite(site.hillN) else "--"
            print(f"{row}{hillN:>8}   {site.note}", file=file)
        if reference is not None:
            stats = self.compare(reference)
            if stats["n"]:
                print(f"\n  compared with the reference for {stats['n']} sites:  MAE {stats['mae']:.2f}, "
                      f"RMSE {stats['rmse']:.2f} pKa units", file=file)
            if stats["leftOut"]:
                print(f"\n  not compared, because their error is not known:  {', '.join(stats['leftOut'])}",
                      file=file)
        self._printBox(file)

    @property
    def _shifted(self) -> bool:
        """True if any fraction belongs to a pH other than that of its run."""
        return any(abs(p.boxOffset) >= 0.005 for site in self.sites for p in site.points)

    def _printBox(self, file: Any, ofRuns: bool = False) -> None:
        """Print how the box affects these results, unless it has no effect.

        ``ofRuns`` is True below a table of fractions, which gives the pH of the runs. It is False
        below a table of pKa values."""
        offsets = sorted((round(p.boxOffset, 2) for site in self.sites for p in site.points), reverse=True)
        if not offsets:
            return
        shown = " to ".join(f"x {'-' if offset >= 0.0 else '+'} {abs(offset):.2f}" for offset in dict.fromkeys((offsets[0], offsets[-1])))
        if self.boxOffset is None:
            print("\n  Not corrected for the simulation box, because these logs do not contain its offset. With NCMC switches, the box\n"
                  "  makes every pKa of a protein too high (see \"Net-charge treatment\" in the guide). Give the offset with boxOffset=\n"
                  "  or --box-offset. It is 0 for the hybrid engine.", file=file)
        elif self._shifted and ofRuns:
            print(f"\n  The table contains the pH of the runs. The fractions belong to the corrected pH, because in its box a run at pH x\n"
                  f"  samples the protein at {shown}.", file=file)
        elif self._shifted:
            print(f"\n  Corrected for the simulation box, in which a run at pH x samples the protein at {shown}. The errors do not\n"
                  f"  include the error of the correction, which is about 0.1 to 0.5.", file=file)

    def printFractions(self, file=None) -> None:
        """Print the protonated fraction of every site at every pH.

        Each fraction is printed with its block error, its number of transitions and the verdict on
        its sampling. This table is useful as long as there are too few pH values to fit a pKa."""
        file = file or sys.stdout
        print("\n━━━ protonated fraction ━━━", file=file)
        shifted = self._shifted
        print(f"  {'residue':<14}{'pH':>7}{'corrected' if shifted else '':>{11 * shifted}}{'fraction':>17}{'transitions':>13}   sampling", file=file)
        for site in self.sites:
            for p in site.points:
                error = f"±{p.sem:.3f}" if math.isfinite(p.sem) else ""
                corrected = f"{p.correctedPH:>11.2f}" if shifted else ""
                print(f"  {site.label:<14}{p.pH:>7g}{corrected}{(f'{p.fraction:.3f} ' + error).strip():>17}"
                      f"{p.numTransitions:>13}   {p.verdict}", file=file)
        self._printBox(file, ofRuns=True)

    def writeCSV(self, path: str) -> None:
        """Write the fractions to a CSV file, with one row for each site and pH.

        A row contains the fraction, its block error, the number of transitions and samples after
        the burn-in, and the verdict. ``pH`` is the pH of the run, and ``pH_corrected`` is the pH to
        which the fraction belongs (:attr:`CurvePoint.correctedPH`)."""
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["residue", "resname", "resSeq", "insertionCode", "chain", "pH", "pH_corrected",
                             "protonated_fraction", "block_sem", "n_transitions", "n_samples", "verdict"])
            for site in self.sites:
                for p in site.points:
                    writer.writerow([site.label, site.resname, site.resSeq, site.insertionCode, site.chain,
                                     f"{p.pH:g}", f"{round(p.correctedPH, 3):g}", f"{p.fraction:.4f}",
                                     "" if not math.isfinite(p.sem) else f"{p.sem:.4f}",
                                     p.numTransitions, p.numSamples, p.verdict])

    def writeJSON(self, path: str, reference: Optional[_Reference] = None, **metadata: Any) -> None:
        """Write the fitted pKa, the Hill coefficient and the curve of every site to a JSON file.
        Any ``metadata`` that is given is added to the file."""
        def clean(value, digits=4):
            return round(value, digits) if isinstance(value, float) and math.isfinite(value) else (
                None if isinstance(value, float) else value)
        sites = []
        for site in self.sites:
            sites.append({
                "residue": site.label, "resname": site.resname, "resSeq": site.resSeq,
                "insertionCode": site.insertionCode, "chain": site.chain, "pka_fit": clean(site.pKa, 2),
                "pka_sd": clean(site.pKaSD, 2),
                "hill_n": clean(site.hillN, 2), "pka_ref": site._reference(reference),
                "delta": clean(site._deviation(reference), 2),
                "note": site.note, "n_changes": site.numChanges,
                "curve": [{"pH": p.pH, "pH_corrected": clean(p.correctedPH, 3), "f": clean(p.fraction), "sem": clean(p.sem),
                           "n_transitions": p.numTransitions, "verdict": p.verdict} for p in site.points],
            })
        payload = {"model": "Hill fit  f_prot(pH) = 1 / (1 + 10^(n (pH - pKa)))",
                   "pH_values": self.pHValues, "box_offset": clean(self.boxOffset), "n_logs": self.numLogs,
                   "analysis_burnin": self.burnin, **metadata, "sites": sites}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")

    def plot(self, path: str, reference: Optional[_Reference] = None,
             title: str = "Titration curves", columns: int = 4) -> bool:
        """
        Draw the titration curves into a file, with one panel per site.

        A panel shows the protonated fraction at each pH with its error, the Hill fit over the
        sampled pH range, and the fitted pKa. If a ``reference`` is given, in the same form as for
        :meth:`compare`, its pKa is shown as well. All panels have the same axes. An error that is
        not known is shown as a question mark. If the curve of a site does not fall within the
        sampled pH range, the panel gives the reason instead of a pKa. If a site is all or nothing
        at every pH, the panel gives the two pH values between which its pKa lies.

        Returns
        -------
        bool
            ``False`` if matplotlib is not installed. In this case there is a warning, and no file
            is written.
        """
        try:
            figure = self._figure(reference, title, columns)
        except ImportError:
            warnings.warn("matplotlib is not installed, so the titration curves are not drawn "
                          "(pip install matplotlib).", UserWarning, stacklevel=2)
            return False
        figure.savefig(path, dpi=150)
        return True

    def _figure(self, reference: Optional[_Reference], title: str, columns: int) -> Any:
        """Return the figure for :meth:`plot`.

        It is created without ``pyplot``, because the backend and the open figures of ``pyplot``
        belong to the session of the user, for example a notebook."""
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        blue, ink, gray, faint = "#257de0", "#191919", "#666666", "#dcdcdc"
        dashed = {"color": gray, "linestyle": (0, (4, 2.5)), "linewidth": 1.1}
        dot = {"color": blue, "marker": "o", "markersize": 5.5, "markeredgecolor": "white", "markeredgewidth": 0.8}
        pKaName = r"p$K_\mathrm{a}$"

        number = len(self.sites)
        columns = max(1, min(columns, number))
        rows = max(1, math.ceil(number / columns))
        width, height = (2.9, 2.0) if number > 1 else (4.6, 3.0)
        figure = Figure(figsize=(width * columns + 0.4, height * rows + 0.9), layout="constrained")
        figure.get_layout_engine().set(w_pad=0.1, h_pad=0.06)               # in inches, so nothing touches the edge
        panels = figure.subplots(rows, columns, sharex=True, sharey=True, squeeze=False)
        sampled = [p.correctedPH for site in self.sites for p in site.points] or [0.0, 14.0]
        lowest, highest = min(sampled) - 0.5, max(sampled) + 0.5
        panels[0][0].set(xlim=(lowest, highest), ylim=(-0.08, 1.08), yticks=(0.0, 0.5, 1.0))

        def found(site: SiteCurve) -> str:
            if site._between is not None:
                return f"{pKaName} {round(site._between[0], 2):g} to {round(site._between[1], 2):g}"
            if site._bracketed:
                return f"{pKaName} {site.pKa:.2f} ± " + (f"{site.pKaSD:.2f}" if math.isfinite(site.pKaSD) else "?")
            return site.note.split(",")[0].split(" (")[0]
        # The result is written next to the name of the site. If this is too long for one of the
        # sites, the result is written below the name in every panel.
        below = any(len(site.label) + len(found(site)) > (38 if number > 1 else 60) for site in self.sites)
        for k, panel in enumerate(panels.flat):
            if k >= number:
                panel.set_axis_off()
                continue
            site, points = self.sites[k], sorted(self.sites[k].points, key=lambda p: p.correctedPH)
            if math.isfinite(site.hillN):
                grid = np.linspace(points[0].correctedPH, points[-1].correctedPH, 400)
                panel.plot(grid, hill(grid, site.pKa, site.hillN), color=blue, linewidth=1.5, zorder=2)
            panel.errorbar([p.correctedPH for p in points], [p.fraction for p in points],
                           yerr=[p.sem if math.isfinite(p.sem) else 0.0 for p in points],
                           linestyle="", elinewidth=1.2, zorder=3, **dot)
            ref = site._reference(reference)
            if ref is not None and lowest <= ref <= highest:
                panel.axvline(ref, zorder=1, **dashed)
            if site._bracketed and site._between is None:
                panel.vlines(site.pKa, -0.08, 0.5, color=blue, linewidth=1.1, zorder=1)
            panel.set_title(site.label + ("\n" if below else ""), loc="left", fontsize=9, fontweight="bold", color=ink)
            panel.set_title(found(site), loc="right", fontsize=8, color=gray)
            panel.grid(axis="y", color=faint, linewidth=0.8)
            panel.set_axisbelow(True)
            panel.spines[["top", "right"]].set_visible(False)
            panel.spines[["left", "bottom"]].set_color(gray)
            last = k + columns >= number                                # the last panel of its column
            panel.tick_params(labelsize=8, length=3, color=gray, labelcolor=ink, labelbottom=last)
            if last:
                panel.set_xlabel("pH, corrected for the box" if self._shifted else "pH",
                                 fontsize=8, color=ink)
            if k % columns == 0:
                panel.set_ylabel("protonated fraction", fontsize=8, color=ink)
        keys = [Line2D([], [], linestyle="", label="sampled, ± standard error", **dot),
                Line2D([], [], color=blue, linewidth=1.5, label="Hill fit"),
                Line2D([], [], color=blue, linestyle="", marker="|", markersize=9, markeredgewidth=1.1,
                       label=f"fitted {pKaName}")]
        if reference is not None:
            keys.append(Line2D([], [], label=f"reference {pKaName}", **dashed))
        figure.legend(handles=keys, loc="outside upper left", ncols=len(keys), frameon=False,
                      fontsize=8, labelcolor=ink, title=title, title_fontproperties={"size": 11, "weight": "bold"},
                      alignment="left", columnspacing=1.6, handlelength=1.8)
        return figure


# ============================================================
# Command line
# ============================================================

def _read_reference(path: str) -> _Reference:
    """Read reference pKa values from a JSON file.

    The keys are the residues, for example ``"52"``, ``"52A"`` or, with a chain, ``"H:52A"``."""
    def residue(key: str) -> Union[int, str, Tuple[str, Union[int, str]]]:
        chain, colon, number = key.rpartition(":")
        found = re.fullmatch(r"\s*(-?\d+)([^\W\d_]?)\s*", number)
        if found is None:
            raise ValueError(f"{key!r} is not a residue number")
        name = number.strip() if found[2] else int(found[1])
        return (chain.strip(), name) if colon else name
    with open(path, encoding="utf-8") as handle:
        try:
            return {residue(key): None if pKa is None else float(pKa) for key, pKa in json.load(handle).items()}
        except (ValueError, TypeError, AttributeError) as error:
            raise ValueError(f"{path} must contain a JSON object with pKa values by residue number, such as "
                             f'{{"35": 6.2, "A:52": 3.7}} ({error}).') from None


def main(argv: Optional[Sequence[str]] = None, prog: str = "python -m protonica.analysis") -> int:
    """Run ``protonica analyze LOGS... [--out-prefix P] [--burnin B] [--reference JSON]
    [--forcefield XML] [--box-offset D]``."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=("Calculate titration curves and pKa values (Hill fit) from the protonation logs of "
                     "Protonica. The logs can be one per pH, or one per replica of a pH replica exchange."))
    parser.add_argument("logs", nargs="+", help="log files or glob patterns (quote the patterns)")
    parser.add_argument("--burnin", type=float, default=0.4,
                        help="fraction discarded from the start of every run at each pH (default: 0.4)")
    parser.add_argument("--out-prefix", default=None,
                        help="write <prefix>_titration.csv, <prefix>_pka.json and, with "
                             "matplotlib, <prefix>_titration_curves.png")
    parser.add_argument("--reference", default=None,
                        help=("JSON file with reference pKa values to compare with, as {residue: pKa}, where a "
                              'residue is given by its number ("52", "52A") or by its chain and number ("H:52")'))
    parser.add_argument("--forcefield", default=None, metavar="XML", action="append",
                        help=("constant-pH force field of the run, which is a file or the name of a bundled one "
                              "(repeat this option for each file that extends it). It is only needed for logs "
                              "from before the first release, which do not contain the number of protons of each "
                              "state (default: amber10-constph.xml)"))
    parser.add_argument("--box-offset", type=float, default=None, metavar="D",
                        help=("number of pH units by which every pKa is too high because of the simulation box, "
                              "which contains less water than the boxes of the calibration. Use 0 for no "
                              "correction (default: the values in the logs)"))
    args = parser.parse_args(argv)

    try:
        reference = _read_reference(args.reference) if args.reference else None
        # A pattern such as "replica_*.pro" also matches the frame logs next to the trajectories.
        logs, left_out = _protonation_logs(_expand(args.logs))
        if left_out:
            print(left_out)
        curves = TitrationCurves.fromLogs(logs, burnin=args.burnin, forcefieldXML=args.forcefield,
                                          boxOffset=args.box_offset)
        if not curves.pHValues:
            raise ValueError(f"no records in {', '.join(logs)}")
        print(f"{curves.numLogs} logs, pH {', '.join(f'{v:g}' for v in curves.pHValues)}, "
              f"{len(curves.sites)} sites")
        if len(curves.pHValues) < 3:
            curves.printFractions()
            print("\n  A pKa needs the fractions at three or more pH values.")
        else:
            curves.printTable(reference)
        if args.out_prefix:
            curves.writeCSV(f"{args.out_prefix}_titration.csv")
            curves.writeJSON(f"{args.out_prefix}_pka.json", reference)
            wrote = ["_titration.csv", "_pka.json"]
            if curves.plot(f"{args.out_prefix}_titration_curves.png", reference):
                wrote.append("_titration_curves.png")
            print("\nwrote " + ", ".join(args.out_prefix + w for w in wrote))
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

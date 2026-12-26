"""
analysis.py: Titration curves and pKa values from Protonica protonation logs.

A constant-pH run writes a protonation log (a :class:`~protonica.reporters.ProtonationReporter`, in
the format of :mod:`protonica.io`), every record of which holds the protonation state of every site
and the pH at one step of the run. This module turns any set of such logs into titration curves and
fitted pKa values::

    from protonica.analysis import TitrationCurves

    curves = TitrationCurves.fromLogs("results/*.pro")      # one run per pH, or pH-REMD replicas
    curves.printTable()                                      # fitted pKa and Hill n per site
    curves.writeCSV("titration.csv")
    curves.writeJSON("pka.json")
    curves.plot("titration.png")                              # needs matplotlib

or, from the command line::

    protonica analyze "results/*.pro" --out-prefix hewl

Records are grouped by the pH stored in each record, across all logs, and ordered by MD step within
a pH. For independent runs (one log per pH) that is simply each file; for pH replica exchange, whose
replicas each visit many pH values, it reassembles one continuous time series per pH from whichever
replica held that pH at each record's step. The logs of replicates that wrote their records at the same
steps may be given together: the burn-in is discarded from the start of each.

The curves are computed from protonation logs. A frame log (written beside a trajectory by
:class:`~protonica.reporters.FrameLogReporter`) holds the states at the moments frames were saved,
which would count those moments twice, so frame logs among the files are left out, and said to be.
Given frame logs alone, the curves are those of the saved frames.

For each site and pH the protonated fraction is the time fraction spent in the site's most
protonated macrostate (AS4/GL4: any of the syn/anti microstates; HIP: the doubly protonated ring;
LYS, CYS, TYR: the acid), after discarding a burn-in, with a block-averaged standard error. The
curves are fitted to the Hill equation

    f_protonated(pH) = 1 / (1 + 10^( n (pH - pKa) ))

by weighted least squares (pure NumPy).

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
import statistics
import sys
import warnings
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .io import _expand, isFrameLog, isVoidRecord, loadLog, readHeader

PathOrPattern = Union[str, os.PathLike]

_States = Dict[str, int]                                          # one record: {residueId: state index}
_Record = Tuple[int, float, _States]                              # (MD step, pH, states)
_At = Tuple[int, int]                                             # (MD step, which of the records of that step)
_Piece = Tuple[int, List[Tuple[_At, _States]]]                    # of a run at one pH: (its last step, records)


# ============================================================
# Time series
# ============================================================

#: Fewer changes of state than this say little of a fraction.
_ENOUGH_TRANSITIONS = 30


def _checkBurnin(burnin: float) -> None:
    if not 0 <= burnin < 1:
        raise ValueError(f"burnin is the fraction of a series that is discarded, from 0 to below 1, not {burnin:g}.")


def _afterBurnin(pieces: Sequence[_Piece], burnin: float) -> List[List[_States]]:
    """
    What is left of each piece of one pH without the first ``burnin`` of the run that it is from.

    The run is what was recorded at this pH up to the last step that the piece names (see :func:`_readRuns`).
    Its burn-in ends where the fraction has passed both of the records and of the time from the first of them
    to the last. (These differ if the interval between the records was changed on the way.)
    """
    steps = sorted({at for _, records in pieces for at, _ in records})
    left = []
    for last, records in pieces:
        count = bisect_right(steps, (last, math.inf))
        time = steps[0][0] + burnin * (steps[count - 1][0] - steps[0][0])
        end = max(steps[int(burnin * count)], (steps[bisect_right(steps, (time, math.inf)) - 1][0], 0))
        left.append([states for at, states in records if at >= end])
    return left


def _average(parts: Sequence[Sequence[int]], blocks: int = 10) -> Dict[str, Any]:
    """The statistics of :func:`blockAverage` for series that follow one another. From one to the next no
    transition is counted."""
    kept = [flag for part in parts for flag in part]
    if not kept:
        return {"f": float("nan"), "sem": float("nan"), "n_kept": 0,
                "n_transitions": 0, "drift": float("nan"), "verdict": "no samples"}
    f = sum(kept) / len(kept)
    # One record is a fraction without an error bar.
    sem = float("nan")
    limit = float("inf")
    if len(kept) > 1:
        n_blocks = min(blocks, max(2, len(kept) // 2))
        size = len(kept) // n_blocks
        fractions = [sum(kept[i * size:(i + 1) * size]) / size for i in range(n_blocks)]
        sem = statistics.stdev(fractions) / math.sqrt(len(fractions))
        # The two halves of an equilibrated series differ by twice the error of its mean. A drift is
        # itself in the spread of all blocks; in the differences of neighbouring blocks it hardly is.
        neighbours = sum((a - b) ** 2 for a, b in zip(fractions, fractions[1:]))
        limit = 3 * 2 * math.sqrt(neighbours / (2 * (n_blocks - 1) * n_blocks))
    half = len(kept) // 2
    drift = abs(sum(kept[:half]) / max(1, half) - sum(kept[half:]) / max(1, len(kept) - half))
    transitions = sum(1 for part in parts for a, b in zip(part, part[1:]) if a != b)
    if transitions < _ENOUGH_TRANSITIONS:
        verdict = f"UNDER-SAMPLED ({transitions} transitions)"
    elif drift > limit:
        verdict = "STILL DRIFTING"
    else:
        verdict = "equilibrated within error"
    return {"f": f, "sem": sem, "n_kept": len(kept), "n_transitions": transitions,
            "drift": drift, "verdict": verdict}


def blockAverage(sequence: Sequence[int], *, burnin: float = 0.4, blocks: int = 10) -> Dict[str, Any]:
    """
    Fraction of a 0/1 series that is 1, after a burn-in, with a block-averaged standard error.

    Parameters
    ----------
    sequence : sequence of int
        One 0/1 flag per record (1 = protonated).
    burnin : float, default=0.4
        Fraction of the series discarded from the start, from 0 to below 1.
    blocks : int, default=10
        Number of blocks for the standard error.

    Returns
    -------
    dict
        ``f`` (fraction), ``sem`` (block standard error), ``n_kept``, ``n_transitions`` (0/1
        changes after burn-in), ``drift`` (the absolute difference between the fractions of the
        first and second halves) and ``verdict``: ``"UNDER-SAMPLED"`` below 30 transitions,
        ``"STILL DRIFTING"`` when the two halves differ by more than three times the error of their
        difference (which is estimated from the differences of neighbouring blocks), else
        ``"equilibrated within error"``.
    """
    _checkBurnin(burnin)
    return _average([sequence[int(burnin * len(sequence)):]], blocks)


def _protonation_logs(files: List[str]) -> Tuple[List[str], str]:
    """
    Leave the frame logs out of a list of logs, unless it holds nothing else.

    Returns the logs to use and, if any were left out, a sentence that says so (otherwise ``""``).
    """
    frame_logs = [path for path in files if isFrameLog(readHeader(path))]
    if not frame_logs or len(frame_logs) == len(files):
        return files, ""
    note = (f"{len(frame_logs)} frame log{'' if len(frame_logs) == 1 else 's'} left out "
            f"({os.path.basename(frame_logs[0])}{', ...' if len(frame_logs) > 1 else ''}): the curves "
            f"are computed from the protonation logs.")
    return [path for path in files if path not in frame_logs], note


class _Log:
    """A protonation log, its records in stretches. A new one begins where the steps go back."""

    def __init__(self, path: str) -> None:
        data = loadLog(path)
        self.path, self.residues, self.empty = path, data["residues"], not data["records"]
        self.stretches: List[List[_Record]] = []
        for record in data["records"]:
            if isVoidRecord(record):                  # a frame nothing is known about
                continue
            if not self.stretches or record["step"] < self.stretches[-1][-1][0]:
                self.stretches.append([])
            self.stretches[-1].append((record["step"], float(record["pH"]), record["states"]))
        self.pHs = {pH for stretch in self.stretches for _, pH, _ in stretch}
        self.first = self.stretches[0][0][0] if self.stretches else 0           # the step at which it was begun
        self.last = max((stretch[-1][0] for stretch in self.stretches), default=0)              # the highest


class _Part:
    """Stretches that begin at one step and share no record, as those of the replicas of an exchange do."""

    def __init__(self, begin: int, last: int) -> None:
        self.begin, self.last = begin, last                            # (the last step of the longest)
        self.records: Dict[float, Dict[_At, _States]] = {}             # of each pH
        self.logs: Set[_Log] = set()


def _joinStretches(logs: Sequence[_Log]) -> List[_Part]:
    """
    Put the stretches of all logs into parts, which follow one another by the steps at which they begin and end.

    A log goes back where a job was continued from files older than the last record of the one before, and made
    the last steps again.
    """
    # (The longest first. Of a job that died at once, a replica or two may have written a record, which the
    # replicas of the job that was started in its place could share a part with.)
    order = sorted((stretch[0][0], -stretch[-1][0], number, which)
                   for which, log in enumerate(logs) for number, stretch in enumerate(log.stretches))
    parts: List[_Part] = []
    for begin, last, number, which in order:
        records: Dict[float, Dict[_At, _States]] = {}
        before, nth = None, 0
        for step, pH, states in logs[which].stretches[number]:
            nth = nth + 1 if step == before else 0                     # (sweeps without dynamics between them)
            before = step
            records.setdefault(pH, {})[step, nth] = states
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
              ) -> Tuple[Dict[str, Dict[str, Any]], List[List[_States]], Dict[float, List[_Piece]]]:
    """
    Read protonation logs, and put the records of each pH in order.

    Which logs are from one run their steps do not always tell, for every job may have written a log of its
    own. So each record is given with the last step of the longest run that it can be from. At each pH, the
    logs that begin at the first step are replicates, or the replicas of an exchange. A log that begins later
    may be from a later job of any of them. If there are several, a warning says so.

    Returns the logs' shared residue header; the records of every stretch, as they follow one another in the
    log; and ``{pH: [(last step of the run, records), ...]}``, the records in the order of their steps.
    """
    if not files:
        raise ValueError("No protonation logs were given.")
    logs: List[_Log] = []
    for log in map(_Log, files):
        if log.empty:
            continue
        if logs and log.residues != logs[0].residues:
            raise ValueError(f"{os.path.basename(log.path)} titrates other residues than the other logs.")
        logs.append(log)
    parts = _joinStretches(logs)

    series: Dict[float, List[_Piece]] = {}
    unknown: Dict[str, int] = {}                      # logs that could go on with several runs: where these begin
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
                # (A log that was begun later may be from the run of any other.)
                last = longest if any(log.first > start for log in own) else max(end, *(log.last for log in own))
                series[pH].append((last, sorted(part.records[pH].items())))
                if part.begin == start and all(run.isdisjoint(part.logs) for run in runs):       # (a log is of one run)
                    runs.append(part.logs)
        if len(runs) > 1:
            unknown.update({log.path: start for log in later})
    if unknown:
        path, start = next(iter(unknown.items()))
        more = f" and {len(unknown) - 1} more" if len(unknown) > 1 else ""
        warnings.warn(f"Several runs begin at step {start}, and a later job may have gone on with any of them ({path}"
                      f"{more}). The shorter ones lose more than their own burn-in, and the errors can come out too "
                      f"small. Analyse one replicate at a time. If the first job at a pH failed and was started "
                      f"again, leave out what the failed one logged.", stacklevel=3)
    return (logs[0].residues if logs else {},
            [[states for _, _, states in stretch] for log in logs for stretch in log.stretches], series)


def seriesByPH(paths: Union[PathOrPattern, Iterable[PathOrPattern]]
                 ) -> Tuple[Dict[str, Dict[str, Any]], Dict[float, List[Dict[str, int]]]]:
    """
    Read protonation logs and regroup their records into one time series per pH.

    Parameters
    ----------
    paths : str or path-like, glob pattern, or iterable of them
        The logs: one per pH for independent runs, one per replica for pH replica exchange. Frame
        logs among protonation logs are left out, with a warning. (On replicates: see
        :meth:`TitrationCurves.fromLogs`.)

    Returns
    -------
    residues : dict
        The logs' shared residue header, ``{residueId: {name, chain, resSeq, possible_states}}``.
    series : dict of {float: list of dict}
        ``{pH: [states, ...]}``, each ``states`` a ``{residueId: stateIndex}`` record, in the order of the
        MD steps. The runs of replicates, which count the same steps, follow one another. (A burn-in
        that is then cut from the start of a series is that of the first run only.
        :meth:`TitrationCurves.fromLogs` cuts one from every run.)

    Raises
    ------
    FileNotFoundError
        If one of them matches no file.
    ValueError
        If the logs describe different residues.
    """
    files, left_out = _protonation_logs(_expand(paths))
    if left_out:
        warnings.warn(left_out, stacklevel=2)
    residues, _, series = _readRuns(files)
    return residues, {pH: [states for _, records in pieces for _, states in records] for pH, pieces in series.items()}


def protonatedFlags(forcefieldXML: Optional[str] = None) -> Dict[str, List[int]]:
    """
    ``{residue name: [1 if state is the most protonated macrostate else 0, per state index]}``.

    Read from the constant-pH force field (the shipped ``amber10-constph.xml`` by default), so it
    matches the state indices the simulation logs.
    """
    from . import DATA_DIR
    from .cphforcefield import CpHForceField
    forcefield = CpHForceField(forcefieldXML or os.path.join(str(DATA_DIR), "amber10-constph.xml"))
    flags = {}
    for name in forcefield.listTitratableResidues():
        counts = [state.protonCount for state in forcefield.getResidueStates(name)]
        top = max(counts)
        flags[name] = [1 if c == top else 0 for c in counts]
    return flags


# ============================================================
# Hill fit
# ============================================================

def hill(pH, pKa: float, n: float):
    """The Hill titration curve ``1 / (1 + 10^(n (pH - pKa)))``."""
    return 1.0 / (1.0 + 10.0 ** (n * (np.asarray(pH, float) - pKa)))


#: Between which values the Hill coefficient is fitted.
_HILL_BOUNDS = (0.1, 5.0)

#: What :func:`fitHill` says of a pKa that is extrapolated: the points do not have the pH at which the curve falls.
_BARELY, _OUTSIDE = "barely titrates in range", "pKa outside sampled pH (extrapolated)"


def fitHill(pH: Sequence[float], fraction: Sequence[float],
             sem: Sequence[float]) -> Tuple[float, float, float, str]:
    """
    Weighted least-squares fit of the Hill equation.

    A grid seed over (pKa, n) followed by a damped Gauss-Newton refine. Each point is weighted by its
    inverse variance, floored so an exact 0 or 1 (zero error) does not dominate. The pKa standard
    error is what the errors of the points, without that floor, make of it through the fit, and larger by the
    square root of the reduced chi-square where the points scatter more than their errors say. It is not made
    smaller where they scatter less: one or two points in the range in which the curve falls lie on it whatever
    their errors are. So few points hardly tell *n*, and not at all where it is at its bound (0.1 or 5). But where
    the first fractions are above one half by twice their errors, and the last ones below it, the pKa is between
    those points, and its error is at most that of a pKa which may be anywhere between them: their distance over
    the square root of 12. A pKa that is extrapolated has none.

    Returns
    -------
    pKa, pKaSD, n : float
    note : str
        ``"too few pH points"``, ``"barely titrates in range"``, ``"pKa outside sampled pH
        (extrapolated)"``, or empty.
    """
    pH = np.asarray(pH, float)
    f = np.asarray(fraction, float)
    ok = np.isfinite(pH) & np.isfinite(f)
    pH, f = pH[ok], f[ok]
    sem = np.asarray(sem, float)[ok]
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
    chi2_red = float(np.sum(w * (f - fm) ** 2)) / max(1, pH.size - 2)
    pka_sd = float("nan")
    if n not in _HILL_BOUNDS:
        try:
            moved = np.linalg.solve((w * slopes) @ slopes.T, w * slopes)[0]     # how far each point moves the pKa
            carried = float(math.sqrt(np.sum((moved * error) ** 2) * max(1.0, chi2_red)))
            pka_sd = carried or float("nan")                # (0 where no point has an error)
        except np.linalg.LinAlgError:
            pass
    before = pH[pH < min(pH[f - 2.0 * error <= 0.5], default=math.inf)]
    after = pH[pH > max(pH[f + 2.0 * error >= 0.5], default=-math.inf)]
    if before.size and after.size:
        pka_sd = float(np.fmin(pka_sd, (after.min() - before.max()) / math.sqrt(12.0)))

    note = ""
    if f.max() - f.min() < 0.3:
        note = _BARELY
    elif not pH.min() <= pka <= pH.max():
        note = _OUTSIDE
    if note:                                                # how far off an extrapolation is, the points do not tell
        pka_sd = float("nan")
    return float(pka), pka_sd, float(n), note


# ============================================================
# Titration curves
# ============================================================

@dataclass
class CurvePoint:
    """One site at one pH: protonated fraction, its block error, and the sampling behind it."""

    pH: float
    fraction: float
    sem: float
    numTransitions: int
    numSamples: int
    verdict: str


@dataclass
class SiteCurve:
    """
    The titration curve of one site and, once fitted, its Hill parameters.

    ``pKaSD`` is the standard error of the pKa, and NaN where there is none to give: the pKa is extrapolated, or no
    point lies where the curve falls.
    ``numChanges`` is how often the site was protonated or deprotonated along the logs. In a pH replica
    exchange that is not the sum of the transitions at every pH: two replicas in different states that swap
    their pH make a transition at both without a change of state. ``None`` where it is not known.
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

    @property
    def label(self) -> str:
        """``"AS4 52 (A)"`` style label."""
        chain = self.chain.strip()                     # a PDB file writes a chain without a name as a blank
        return f"{self.resname} {self.resSeq}" + (f" ({chain})" if chain else "")

    @property
    def _bracketed(self) -> bool:
        """Whether there is a pKa and it is not extrapolated: the curve falls within the pH that was sampled."""
        return math.isfinite(self.pKa) and not self.note.startswith((_BARELY, _OUTSIDE))

    def _deviation(self, reference: Optional[Mapping[int, Optional[float]]]) -> Optional[float]:
        """The pKa less the one of ``reference``. None if that has none, or if the pKa is not :attr:`_bracketed`."""
        ref = reference.get(self.resSeq) if reference is not None else None
        return self.pKa - ref if ref is not None and self._bracketed else None

    def _judge(self) -> None:
        """
        Say in :attr:`note` what the points tell of the fitted pKa and the fit does not.

        Of the points only those that decide the pKa are asked: the ones in the range of pH in which the
        curve falls, between the first that is less than 80 % protonated and the last that is more than 20 %.
        A point outside has few transitions in a good run as well. Where every point is all or nothing, no
        error and no Hill coefficient can be fitted, and they are taken back. Where the site never changed its
        state, the fractions are those the runs began with, and the pKa is taken back too.
        """
        notes = [self.note] if self.note else []
        if self.numChanges == 0:
            self.pKa = self.pKaSD = self.hillN = float("nan")
            self.note = "; ".join([*notes, "no change of state in any log"])
            return
        points = sorted(self.points, key=lambda p: p.pH)
        first = min((p.pH for p in points if p.fraction < 0.8), default=points[-1].pH)
        last = max((p.pH for p in points if p.fraction > 0.2), default=points[0].pH)
        deciding = [p for p in points if min(first, last) <= p.pH <= max(first, last)]
        before, after = [p.pH for p in points if p.pH < first], [p.pH for p in points if p.pH > last]
        if before and after and all(min(p.fraction, 1 - p.fraction) <= 0.02 for p in points):
            notes.append(f"all or nothing at every pH: the pKa is between {before[-1]:g} and {after[0]:g}")
            self.pKaSD = self.hillN = float("nan")
        elif self.hillN in _HILL_BOUNDS:
            notes.append("Hill n at its bound")
        few, drifting = ([f"{p.pH:g}" for p in deciding if p.verdict.startswith(verdict)]
                         for verdict in ("UNDER-SAMPLED", "STILL DRIFTING"))
        if few:
            notes.append(f"under-sampled at pH {', '.join(few)}")
        elif self.numChanges is not None and self.numChanges < _ENOUGH_TRANSITIONS:
            notes.append(f"under-sampled: {self.numChanges} changes of state in all logs")
        if drifting:
            notes.append(f"still drifting at pH {', '.join(drifting)}")
        self.note = "; ".join(notes)


class TitrationCurves:
    """
    Titration curves and Hill-fit pKa of every site, from a set of protonation logs.

    Build with :meth:`fromLogs`; the curves are fitted on construction.

    Attributes
    ----------
    sites : list of SiteCurve
        One per titratable site, ordered by residue number.
    pHValues : list of float
        The pH values sampled.
    numLogs : int
        Number of logs read.
    burnin : float
        Burn-in fraction discarded from the start of each run.
    """

    def __init__(self, sites: List[SiteCurve], pHValues: List[float], numLogs: int,
                 burnin: float) -> None:
        self.sites = sites
        self.pHValues = pHValues
        self.numLogs = numLogs
        self.burnin = burnin
        for site in self.sites:
            site.pKa, site.pKaSD, site.hillN, site.note = fitHill(
                [p.pH for p in site.points], [p.fraction for p in site.points],
                [p.sem for p in site.points])
            if math.isfinite(site.pKa):
                site._judge()

    @classmethod
    def fromLogs(cls, paths: Union[PathOrPattern, Iterable[PathOrPattern]], *,
                  burnin: float = 0.4, forcefieldXML: Optional[str] = None) -> "TitrationCurves":
        """
        Read protonation logs (one per pH, pH-REMD replicas, or replicates of either) and fit every site.

        Parameters
        ----------
        paths : str or path-like, glob pattern, or iterable of them
            The logs. One that matches no file is an error. Those of replicates may be given together if
            the replicates wrote their records at the same steps, from the first one on, and each kept one log
            (or one for each replica of its exchange). Where every job of a replicate wrote a log of its own,
            read one replicate at a time: the steps do not tell which replicate a job continued, and a warning
            says so. If the first job at a pH failed and was started again, leave out what the failed one
            logged. It looks like a replicate, and part of its burn-in would be averaged.
        burnin : float, default=0.4
            Fraction of the run discarded as equilibration, from 0 to below 1: of its records at that pH,
            and of the MD steps from the first of them to the last. A log that begins later than another is
            taken for one of a later job. Of replicates that wrote their records at the same steps, with one
            log each, each loses its own burn-in.
        forcefieldXML : str, optional
            Constant-pH force field defining the states (the shipped one by default). A logged
            residue it has no states for (an ff19SB terminus, NALA or CALA4, read with the shipped
            amber10 file) is left out, with a warning.
        """
        _checkBurnin(burnin)
        files, left_out = _protonation_logs(_expand(paths))
        if left_out:
            warnings.warn(left_out, stacklevel=2)
        residues, stretches, series = _readRuns(files)
        left = {pH: _afterBurnin(pieces, burnin) for pH, pieces in series.items()}
        flags = protonatedFlags(forcefieldXML)
        unknown = sorted({meta["name"] for meta in residues.values() if meta["name"] not in flags})
        if unknown:
            warnings.warn(
                f"The force field {forcefieldXML or 'shipped with Protonica'} has no protonation states for "
                f"the logged residues {unknown}; they are left out. Pass the force field the run used "
                f"(forcefieldXML=, or --forcefield of the protonica analyze command).", stacklevel=2)
        sites: List[SiteCurve] = []
        for residueId, meta in residues.items():
            protonated = flags.get(meta["name"])
            if protonated is None:
                continue
            if any(s >= len(protonated) for s in meta["possible_states"]):
                raise ValueError(
                    f"{meta['name']} ({residueId}) logs states {list(meta['possible_states'])} "
                    f"but the force field {forcefieldXML or 'shipped with Protonica'} defines "
                    f"{len(protonated)}; pass the force field the run used.")
            site = SiteCurve(residueId, meta["name"], int(meta["resSeq"]), meta.get("chain", ""))
            along = [[protonated[states[residueId]] for states in stretch] for stretch in stretches]
            site.numChanges = sum(1 for flagged in along for a, b in zip(flagged, flagged[1:]) if a != b)
            for pH, pieces in series.items():
                stats = _average([[protonated[states[residueId]] for states in piece] for piece in left[pH]])
                site.points.append(CurvePoint(pH, stats["f"], stats["sem"], stats["n_transitions"],
                                              sum(len(records) for _, records in pieces), stats["verdict"]))
            sites.append(site)
        ordered = sorted(sites, key=lambda s: (s.chain, s.resSeq))
        return cls(ordered, sorted(series), len(files), burnin)

    # ------------------------------------------------------------------ results

    def pka(self) -> Dict[str, float]:
        """``{label: fitted pKa}``."""
        return {site.label: site.pKa for site in self.sites}

    def compare(self, reference: Mapping[int, Optional[float]]) -> Dict[str, Any]:
        """
        Compare the fitted pKa with reference values keyed by residue number.

        A site whose curve does not fall within the pH values that were sampled has an extrapolated pKa, or none. It
        is left out of the averages and named beside them: the pKa may be far off, and by how much is not known.

        Returns
        -------
        dict
            ``{"n": sites compared, "mae": ..., "rmse": ..., "leftOut": [label, ...]}``, the errors in pKa units.
        """
        deltas = {site.label: site._deviation(reference) for site in self.sites
                  if reference.get(site.resSeq) is not None}
        known = [delta for delta in deltas.values() if delta is not None]
        return {"n": len(known), "mae": float(np.mean(np.abs(known))) if known else float("nan"),
                "rmse": float(math.sqrt(np.mean(np.square(known)))) if known else float("nan"),
                "leftOut": [label for label, delta in deltas.items() if delta is None]}

    # ------------------------------------------------------------------ output

    def printTable(self, reference: Optional[Mapping[int, Optional[float]]] = None,
                    title: str = "pKa", file=None) -> None:
        """Print the fitted pKa (and, given ``reference``, the deviation from it)."""
        file = file or sys.stdout
        print(f"\n━━━ {title} ━━━", file=file)
        ref_head = f"{'pKa (ref)':>11}{'Δ':>8}" if reference is not None else ""
        print(f"  {'residue':<14}{'pKa (fit)':>14}{ref_head}{'Hill n':>8}   note", file=file)
        for site in self.sites:
            pka = f"{site.pKa:.2f}" if math.isfinite(site.pKa) else "--"
            sd = f"±{site.pKaSD:.2f}" if math.isfinite(site.pKaSD) else ""
            row = f"  {site.label:<14}{(pka + ' ' + sd).strip():>14}"
            if reference is not None:
                ref, delta = reference.get(site.resSeq), site._deviation(reference)
                row += f"{ref:>11.2f}" if ref is not None else f"{'--':>11}"
                row += f"{delta:>+8.2f}" if delta is not None else f"{'':>8}"
            hillN = f"{site.hillN:.2f}" if math.isfinite(site.hillN) else "--"
            print(f"{row}{hillN:>8}   {site.note}", file=file)
        if reference is not None:
            stats = self.compare(reference)
            if stats["n"]:
                print(f"\n  vs reference over {stats['n']} sites:  MAE {stats['mae']:.2f}  ·  "
                      f"RMSE {stats['rmse']:.2f} pKa units", file=file)
            if stats["leftOut"]:
                print(f"\n  not compared, for want of a pKa within the sampled pH:  {', '.join(stats['leftOut'])}",
                      file=file)

    def printFractions(self, file=None) -> None:
        """Print the protonated fraction of every site at every pH, with its block error, its transitions
        and the verdict on its sampling: what there is to see before a pKa can be fitted."""
        file = file or sys.stdout
        print("\n━━━ protonated fraction ━━━", file=file)
        print(f"  {'residue':<14}{'pH':>7}{'fraction':>17}{'transitions':>13}   sampling", file=file)
        for site in self.sites:
            for p in site.points:
                error = f"±{p.sem:.3f}" if math.isfinite(p.sem) else ""
                print(f"  {site.label:<14}{p.pH:>7g}{(f'{p.fraction:.3f} ' + error).strip():>17}"
                      f"{p.numTransitions:>13}   {p.verdict}", file=file)

    def writeCSV(self, path: str) -> None:
        """One row per site and pH: fraction, block error, transitions, samples, verdict."""
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["residue", "resname", "resSeq", "chain", "pH", "protonated_fraction",
                             "block_sem", "n_transitions", "n_samples", "verdict"])
            for site in self.sites:
                for p in site.points:
                    writer.writerow([site.label, site.resname, site.resSeq, site.chain, f"{p.pH:g}",
                                     f"{p.fraction:.4f}",
                                     "" if not math.isfinite(p.sem) else f"{p.sem:.4f}",
                                     p.numTransitions, p.numSamples, p.verdict])

    def writeJSON(self, path: str, reference: Optional[Mapping[int, Optional[float]]] = None,
                   **metadata: Any) -> None:
        """Fitted pKa, Hill n and the curve of every site (plus any ``metadata`` given)."""
        def clean(value, digits=4):
            return round(value, digits) if isinstance(value, float) and math.isfinite(value) else (
                None if isinstance(value, float) else value)
        sites = []
        for site in self.sites:
            ref = reference.get(site.resSeq) if reference is not None else None
            sites.append({
                "residue": site.label, "resname": site.resname, "resSeq": site.resSeq,
                "chain": site.chain, "pka_fit": clean(site.pKa, 2),
                "pka_sd": clean(site.pKaSD, 2),
                "hill_n": clean(site.hillN, 2), "pka_ref": ref,
                "delta": clean(site._deviation(reference), 2),
                "note": site.note, "n_changes": site.numChanges,
                "curve": [{"pH": p.pH, "f": clean(p.fraction), "sem": clean(p.sem),
                           "n_transitions": p.numTransitions, "verdict": p.verdict} for p in site.points],
            })
        payload = {"model": "Hill fit  f_prot(pH) = 1 / (1 + 10^(n (pH - pKa)))",
                   "pH_values": self.pHValues, "n_logs": self.numLogs,
                   "analysis_burnin": self.burnin, **metadata, "sites": sites}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")

    def plot(self, path: str, reference: Optional[Mapping[int, Optional[float]]] = None,
             title: str = "Titration curves", columns: int = 4) -> bool:
        """
        Draw the curves into a file, one panel per site.

        A panel shows the protonated fraction at each pH with its error, the Hill fit, and the fitted pKa,
        beside the one of ``reference`` if that is given. All panels have the same axes, those of the pH that
        was sampled. A site whose curve does not fall within that range has the reason in place of the pKa.

        Returns
        -------
        bool
            False, with a warning and without a file, if matplotlib is not installed.
        """
        try:
            figure = self._figure(reference, title, columns)
        except ImportError:
            warnings.warn("matplotlib is not installed, so the titration curves are not drawn "
                          "(pip install matplotlib).", UserWarning, stacklevel=2)
            return False
        figure.savefig(path, dpi=150)
        return True

    def _figure(self, reference: Optional[Mapping[int, Optional[float]]], title: str, columns: int) -> Any:
        """The figure of :meth:`plot`. It is made without ``pyplot``, whose backend and open figures are the
        session's (a notebook's, say)."""
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        blue, ink, grey, faint = "#257de0", "#191919", "#666666", "#dcdcdc"
        dashed = {"color": grey, "linestyle": (0, (4, 2.5)), "linewidth": 1.1}
        dot = {"color": blue, "marker": "o", "markersize": 5.5, "markeredgecolor": "white", "markeredgewidth": 0.8}
        pKaName = r"p$K_\mathrm{a}$"

        number = len(self.sites)
        columns = max(1, min(columns, number))
        rows = max(1, math.ceil(number / columns))
        width, height = (2.9, 2.0) if number > 1 else (4.6, 3.0)
        figure = Figure(figsize=(width * columns + 0.4, height * rows + 0.9), layout="constrained")
        figure.get_layout_engine().set(w_pad=0.1, h_pad=0.06)               # (inches; nothing touches the edge of the file)
        panels = figure.subplots(rows, columns, sharex=True, sharey=True, squeeze=False)
        sampled = [p.pH for site in self.sites for p in site.points] or [0.0, 14.0]
        grid = np.linspace(min(sampled) - 0.5, max(sampled) + 0.5, 400)
        panels[0][0].set(xlim=(grid[0], grid[-1]), ylim=(-0.08, 1.08), yticks=(0.0, 0.5, 1.0))
        for k, panel in enumerate(panels.flat):
            if k >= number:
                panel.set_axis_off()
                continue
            site, points = self.sites[k], sorted(self.sites[k].points, key=lambda p: p.pH)
            if math.isfinite(site.hillN):
                panel.plot(grid, hill(grid, site.pKa, site.hillN), color=blue, linewidth=1.5, zorder=2)
            panel.errorbar([p.pH for p in points], [p.fraction for p in points],
                           yerr=[p.sem if math.isfinite(p.sem) else 0.0 for p in points],
                           linestyle="", elinewidth=1.2, zorder=3, **dot)
            ref = reference.get(site.resSeq) if reference is not None else None
            if ref is not None and grid[0] <= ref <= grid[-1]:
                panel.axvline(ref, zorder=1, **dashed)
            if site._bracketed:
                panel.vlines(site.pKa, -0.08, 0.5, color=blue, linewidth=1.1, zorder=1)
                found = f"{pKaName} {site.pKa:.2f}" + (f" ± {site.pKaSD:.2f}" if math.isfinite(site.pKaSD) else "")
            else:
                found = site.note.split(";")[0].split(" (")[0]
            panel.set_title(site.label, loc="left", fontsize=9, fontweight="bold", color=ink)
            panel.set_title(found, loc="right", fontsize=8, color=grey)
            panel.grid(axis="y", color=faint, linewidth=0.8)
            panel.set_axisbelow(True)
            panel.spines[["top", "right"]].set_visible(False)
            panel.spines[["left", "bottom"]].set_color(grey)
            lowest = k + columns >= number                              # the last one of its column
            panel.tick_params(labelsize=8, length=3, color=grey, labelcolor=ink, labelbottom=lowest)
            if lowest:
                panel.set_xlabel("pH", fontsize=8, color=ink)
            if k % columns == 0:
                panel.set_ylabel("protonated fraction", fontsize=8, color=ink)
        keys = [Line2D([], [], linestyle="", label="sampled, ± standard error", **dot),
                Line2D([], [], color=blue, linewidth=1.5, label="Hill fit"),
                Line2D([], [], color=blue, linestyle="", marker="|", markersize=9, markeredgewidth=1.1,
                       label=f"fitted {pKaName}")]
        if reference is not None:
            keys.append(Line2D([], [], label=f"reference {pKaName}", **dashed))
        figure.legend(handles=keys, loc="outside upper left", ncols=len(keys) if columns > 2 else 2, frameon=False,
                      fontsize=8, labelcolor=ink, title=title, title_fontproperties={"size": 11, "weight": "bold"},
                      alignment="left", columnspacing=1.6, handlelength=1.8)
        return figure


# ============================================================
# Command line
# ============================================================

def _read_reference(path: str) -> Dict[int, Optional[float]]:
    """The reference pKa values of a JSON file, by residue number."""
    with open(path, encoding="utf-8") as handle:
        try:
            return {int(number): None if pKa is None else float(pKa) for number, pKa in json.load(handle).items()}
        except (ValueError, TypeError, AttributeError) as error:
            raise ValueError(f"{path}: not a JSON object of pKa values by residue number, as "
                             f'{{"35": 6.2, "52": 3.7}} ({error}).') from None


def main(argv: Optional[Sequence[str]] = None, prog: str = "python -m protonica.analysis") -> int:
    """``protonica analyze LOGS... [--out-prefix P] [--burnin B] [--reference JSON] [--forcefield XML]``."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Titration curves and Hill-fit pKa from Protonica protonation logs "
                    "(one log per pH, or pH replica-exchange replicas).")
    parser.add_argument("logs", nargs="+", help="log files or glob patterns (quote the patterns)")
    parser.add_argument("--burnin", type=float, default=0.4,
                        help="fraction discarded from the start of every run at each pH (default: 0.4)")
    parser.add_argument("--out-prefix", default=None,
                        help="write <prefix>_titration.csv, <prefix>_pka.json and, with "
                             "matplotlib, <prefix>_titration_curves.png")
    parser.add_argument("--reference", default=None,
                        help="JSON {residue number: reference pKa} to compare against")
    parser.add_argument("--forcefield", default=None, metavar="XML",
                        help="the constant-pH force field of the run, a file or the name of a bundled "
                             "one (default: amber10-constph.xml)")
    args = parser.parse_args(argv)

    try:
        reference = _read_reference(args.reference) if args.reference else None
        # A pattern such as "replica_*.pro" also matches the frame logs beside the trajectories.
        logs, left_out = _protonation_logs(_expand(args.logs))
        if left_out:
            print(left_out)
        curves = TitrationCurves.fromLogs(logs, burnin=args.burnin, forcefieldXML=args.forcefield)
        if not curves.pHValues:
            raise ValueError(f"no record in {', '.join(logs)}")
        print(f"{curves.numLogs} logs · pH {', '.join(f'{v:g}' for v in curves.pHValues)} · "
              f"{len(curves.sites)} sites")
        if len(curves.pHValues) < 3:
            curves.printFractions()
            print("\n  A pKa needs the fractions at three pH values or more.")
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

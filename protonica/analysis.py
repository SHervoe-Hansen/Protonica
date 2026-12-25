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
replica held that pH at each record's step. Replicates, runs that count the same steps at the same pH, are
taken one after the other, and the burn-in is discarded from the start of each.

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
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .io import _expand, isFrameLog, isVoidRecord, loadLog, readHeader

PathOrPattern = Union[str, os.PathLike]

_States = Dict[str, int]                                          # one record: {residueId: state index}
_Part = Dict[float, Dict[Tuple[int, int], _States]]               # {pH: {(step, which of that step): states}}


# ============================================================
# Time series
# ============================================================

#: Fewer changes of state than this say little of a fraction.
_ENOUGH_TRANSITIONS = 30


def _runsAverage(runs: Sequence[Sequence[Sequence[int]]], burnin: float, blocks: int = 10) -> Dict[str, Any]:
    """
    :func:`blockAverage` of several runs, each given by its parts. The first ``burnin`` of every run is
    discarded, and what is left of them is taken one after the other. From one part to the next, and from one
    run to the next, no transition is counted.
    """
    if not 0 <= burnin < 1:
        raise ValueError(f"burnin is the fraction of a series that is discarded, from 0 to below 1, not {burnin:g}.")
    records: List[Tuple[Tuple[int, int], int]] = []
    for number, run in enumerate(runs):
        series = [((number, place), flag) for place, part in enumerate(run) for flag in part]
        records += series[int(burnin * len(series)):]
    kept = [flag for _, flag in records]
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
        sem = statistics.pstdev(fractions) / math.sqrt(len(fractions))
        # The two halves of an equilibrated series differ by twice the error of its mean. A drift is
        # itself in the spread of all blocks; in the differences of neighbouring blocks it hardly is.
        neighbours = sum((a - b) ** 2 for a, b in zip(fractions, fractions[1:]))
        limit = 3 * 2 * math.sqrt(neighbours / (2 * (n_blocks - 1) * n_blocks))
    half = len(kept) // 2
    drift = abs(sum(kept[:half]) / max(1, half) - sum(kept[half:]) / max(1, len(kept) - half))
    transitions = sum(1 for (here, a), (there, b) in zip(records, records[1:]) if here == there and a != b)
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
    return _runsAverage([[sequence]], burnin, blocks)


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


class _Run:
    """The records of one run. It has one of a pH at a step in each of its parts."""

    def __init__(self) -> None:
        self.parts: List[_Part] = [{}]
        self._steps: Dict[float, List[List[int]]] = {}                # of every stretch in it, by the pH

    def numRepeated(self, stretch: _Part) -> int:
        """How many records of a stretch are there already, in the newest part that has any of its pH values."""
        newest = next((part for part in reversed(self.parts) if not part.keys().isdisjoint(stretch)), {})
        return sum(len(newest[pH].keys() & records.keys()) for pH, records in stretch.items() if pH in newest)

    def before(self, step: int, pHValues: Iterable[float]) -> Tuple[float, int]:
        """Which share of the records at some pH values is from before a step, and the last step of those."""
        found = [(bisect_left(steps, step), steps) for pH in pHValues for steps in self._steps.get(pH, ())]
        return (sum(count for count, _ in found) / max(1, sum(len(steps) for _, steps in found)),
                max((steps[count - 1] for count, steps in found if count), default=-1))

    def append(self, stretch: _Part) -> None:
        """Take a stretch into the newest part, or into a new one if that has some of its records already."""
        newest = self.parts[-1]
        if any(not newest[pH].keys().isdisjoint(records) for pH, records in stretch.items() if pH in newest):
            self.parts.append({})
        for pH, records in stretch.items():
            self.parts[-1].setdefault(pH, {}).update(records)
            self._steps.setdefault(pH, []).append([step for step, _ in records])


def _readRuns(files: List[str]
              ) -> Tuple[Dict[str, Dict[str, Any]], List[List[_States]], Dict[float, List[List[List[_States]]]]]:
    """
    Read protonation logs, and put the records of each pH together into the runs they are from.

    A log is taken apart where its steps go back, into stretches: a job that is continued from files older
    than the last record of the one before makes the last steps again. The stretches are put together in the
    order of their first steps. Those that begin at one step are taken as they follow one another in their
    logs, and the logs as they are given:

    - What a log holds is one run, unless its steps begin anew.
    - The log of another replica of a pH replica exchange, or of the next job, goes on in the run that it
      repeats no record of, or no more than the end. Several runs may be such. It is then put to the one that
      stands closest before its first step, and among equals to the one of which it repeats the least: a
      guess, which a warning speaks of.
    - Any other begins a run. It is a replicate.

    Returns the logs' shared residue header; the records of every stretch, as they follow one another in the
    log; and ``{pH: [run, ...]}``, a run being its parts and a part the records in the order of their steps.
    """
    if not files:
        raise ValueError("No protonation logs were given.")
    residues: Optional[Dict[str, Any]] = None
    stretches: List[Tuple[str, int, List[Dict[str, Any]]]] = []          # (log, which of it, records)
    for path in files:
        data = loadLog(path)
        if not data["records"]:
            continue
        if residues is not None and data["residues"] != residues:
            raise ValueError(f"{os.path.basename(path)} titrates other residues than the other logs.")
        residues = data["residues"]
        last, number = None, -1
        for record in data["records"]:
            if isVoidRecord(record):                  # a frame nothing is known about
                continue
            if last is None or record["step"] < last:
                number += 1
                stretches.append((path, number, []))
            last = record["step"]
            stretches[-1][2].append(record)

    runs: List[_Run] = []
    runOf: Dict[str, _Run] = {}                                        # what each log was last found to hold
    guessed: List[str] = []
    for path, _, stretch in sorted(stretches, key=lambda found: (found[2][0]["step"], found[1])):
        part: _Part = {}
        last, nth = None, 0
        for record in stretch:
            nth = nth + 1 if record["step"] == last else 0             # (sweeps without dynamics between them)
            last = record["step"]
            part.setdefault(float(record["pH"]), {})[last, nth] = record["states"]
        begin = stretch[0]["step"]
        if path not in runOf or not runOf[path].before(begin, part)[0]:
            fit = []                              # (the last step before it, how little it repeats, the run)
            for run in runs:
                (share, step), repeated = run.before(begin, part), run.numRepeated(part)
                if not repeated or share > 0.5:
                    fit.append((step, -repeated, run))
            if fit:
                closest, _, runOf[path] = max(fit, key=lambda found: found[:2])
                if closest >= 0 and sum(step == closest for step, _, _ in fit) > 1:
                    guessed.append(path)
            else:
                runOf[path] = _Run()
                runs.append(runOf[path])
        runOf[path].append(part)
    if guessed:
        more = f" and {len(guessed) - 1} more" if len(guessed) > 1 else ""
        warnings.warn(f"The steps in {guessed[0]}{more} do not tell which of several replicates the job continued. "
                      f"This was guessed, and the burn-in of a replicate can come out too short. Analyse one replicate "
                      f"at a time.", stacklevel=3)

    byPH: Dict[float, List[List[List[_States]]]] = {}
    for run in runs:
        for pH in {pH for part in run.parts for pH in part}:
            byPH.setdefault(pH, []).append(
                [[part[pH][at] for at in sorted(part[pH])] for part in run.parts if pH in part])
    return (residues or {}, [[record["states"] for record in stretch] for _, _, stretch in stretches],
            dict(sorted(byPH.items())))


def seriesByPH(paths: Union[PathOrPattern, Iterable[PathOrPattern]]
                 ) -> Tuple[Dict[str, Dict[str, Any]], Dict[float, List[Dict[str, int]]]]:
    """
    Read protonation logs and regroup their records into one time series per pH.

    Parameters
    ----------
    paths : str or path-like, glob pattern, or iterable of them
        The logs: one per pH for independent runs, one per replica for pH replica exchange. Frame
        logs among protonation logs are left out, with a warning. (Of replicates whose jobs wrote a log
        each: see :meth:`TitrationCurves.fromLogs`.)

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
    residues, _, runs = _readRuns(files)
    return residues, {pH: [states for run in series for part in run for states in part] for pH, series in runs.items()}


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


def fitHill(pH: Sequence[float], fraction: Sequence[float],
             sem: Sequence[float]) -> Tuple[float, float, float, str]:
    """
    Weighted least-squares fit of the Hill equation.

    A grid seed over (pKa, n) followed by a damped Gauss-Newton refine. Each point is weighted by its
    inverse variance, floored so an exact 0 or 1 (zero error) does not dominate. The pKa standard
    error is the weighted-least-squares one scaled by the reduced chi-square.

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
    w = 1.0 / np.clip(np.where(np.isfinite(sem), sem, 0.05), 0.02, None) ** 2
    span = f.max() - f.min()
    crosses = f.min() < 0.5 < f.max()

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
    j_pka, j_n = g * n, -g * (pH - pka)
    jtwj = np.array([[np.sum(w * j_pka * j_pka), np.sum(w * j_pka * j_n)],
                     [np.sum(w * j_pka * j_n), np.sum(w * j_n * j_n)]])
    chi2_red = float(np.sum(w * (f - fm) ** 2)) / max(1, pH.size - 2)
    try:
        pka_sd = float(math.sqrt(abs((np.linalg.inv(jtwj) * chi2_red)[0, 0])))
    except np.linalg.LinAlgError:
        pka_sd = float("nan")

    note = ""
    if span < 0.3:
        note = "barely titrates in range"
    elif not crosses:
        note = "pKa outside sampled pH (extrapolated)"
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
        Burn-in fraction discarded at each pH.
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
            The logs. One that matches no file is an error. Replicates whose jobs wrote a log each are best
            read one at a time: their steps do not always tell which replicate a job continued, and where that
            is guessed there is a warning.
        burnin : float, default=0.4
            Fraction of each pH's time series discarded as equilibration, from 0 to below 1; where there
            are replicates, of the series of each.
        forcefieldXML : str, optional
            Constant-pH force field defining the states (the shipped one by default). A logged
            residue it has no states for (an ff19SB terminus, NALA or CALA4, read with the shipped
            amber10 file) is left out, with a warning.
        """
        files, left_out = _protonation_logs(_expand(paths))
        if left_out:
            warnings.warn(left_out, stacklevel=2)
        residues, stretches, runs = _readRuns(files)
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
            for pH, series in runs.items():
                flagged = [[[protonated[states[residueId]] for states in part] for part in run] for run in series]
                stats = _runsAverage(flagged, burnin)
                site.points.append(CurvePoint(pH, stats["f"], stats["sem"], stats["n_transitions"],
                                              sum(len(part) for run in series for part in run), stats["verdict"]))
            sites.append(site)
        ordered = sorted(sites, key=lambda s: (s.chain, s.resSeq))
        return cls(ordered, sorted(runs), len(files), burnin)

    # ------------------------------------------------------------------ results

    def pka(self) -> Dict[str, float]:
        """``{label: fitted pKa}``."""
        return {site.label: site.pKa for site in self.sites}

    def compare(self, reference: Mapping[int, Optional[float]]) -> Dict[str, float]:
        """
        Compare the fitted pKa with reference values keyed by residue number.

        Returns
        -------
        dict
            ``{"n": sites compared, "mae": ..., "rmse": ...}`` in pKa units.
        """
        deltas = [site.pKa - reference[site.resSeq] for site in self.sites
                  if reference.get(site.resSeq) is not None and math.isfinite(site.pKa)]
        if not deltas:
            return {"n": 0, "mae": float("nan"), "rmse": float("nan")}
        return {"n": len(deltas), "mae": float(np.mean(np.abs(deltas))),
                "rmse": float(math.sqrt(np.mean(np.square(deltas))))}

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
            sd = f"±{site.pKaSD:.2f}" if math.isfinite(site.pKaSD) and site.pKaSD < 10 else ""
            row = f"  {site.label:<14}{(pka + ' ' + sd).strip():>14}"
            if reference is not None:
                ref = reference.get(site.resSeq)
                row += f"{ref:>11.2f}" if ref is not None else f"{'--':>11}"
                row += (f"{site.pKa - ref:>+8.2f}" if ref is not None and math.isfinite(site.pKa)
                        else f"{'':>8}")
            hillN = f"{site.hillN:.2f}" if math.isfinite(site.hillN) else "--"
            print(f"{row}{hillN:>8}   {site.note}", file=file)
        if reference is not None:
            stats = self.compare(reference)
            if stats["n"]:
                print(f"\n  vs reference over {stats['n']} sites:  MAE {stats['mae']:.2f}  ·  "
                      f"RMSE {stats['rmse']:.2f} pKa units", file=file)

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
                "pka_sd": clean(site.pKaSD, 2) if site.pKaSD < 10 else None,
                "hill_n": clean(site.hillN, 2), "pka_ref": ref,
                "delta": (round(site.pKa - ref, 2) if ref is not None and math.isfinite(site.pKa)
                          else None),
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
        One panel per site: the data with error bars, the Hill fit, and the fitted (and reference)
        pKa. Returns False, writing nothing, if matplotlib is not installed.
        """
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return False
        rows = math.ceil(len(self.sites) / columns)
        fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 2.5 * rows), squeeze=False)
        all_pH = [p.pH for s in self.sites for p in s.points]
        grid = np.linspace(min(all_pH) - 0.5, max(all_pH) + 0.5, 200)
        for i, site in enumerate(self.sites):
            ax = axes[i // columns][i % columns]
            ax.errorbar([p.pH for p in site.points], [p.fraction for p in site.points],
                        yerr=[p.sem if math.isfinite(p.sem) else 0.0 for p in site.points],
                        fmt="o", ms=4, color="#1f77b4", capsize=2, zorder=3)
            if math.isfinite(site.hillN):
                ax.plot(grid, hill(grid, site.pKa, site.hillN), "-", color="#1f77b4", lw=1.5)
            if math.isfinite(site.pKa):
                ax.axvline(site.pKa, color="#1f77b4", ls="--", lw=0.8, alpha=0.7)
            ref = reference.get(site.resSeq) if reference is not None else None
            if ref is not None:
                ax.axvline(ref, color="#d62728", ls=":", lw=1.0, alpha=0.8)
            ax.set_title(site.label + (f"  pKa {site.pKa:.1f}" if math.isfinite(site.pKa) else ""),
                         fontsize=9)
            ax.set_ylim(-0.05, 1.05)
            ax.axhline(0.5, color="0.7", lw=0.6, zorder=0)
            ax.tick_params(labelsize=7)
            if i % columns == 0:
                ax.set_ylabel("prot. frac.", fontsize=8)
            if i // columns == rows - 1:
                ax.set_xlabel("pH", fontsize=8)
        for i in range(len(self.sites), rows * columns):
            axes[i // columns][i % columns].axis("off")
        fig.suptitle(title + "  (blue = fit, dashed = fitted pKa"
                     + (", red dotted = reference pKa)" if reference is not None else ")"),
                     fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return True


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

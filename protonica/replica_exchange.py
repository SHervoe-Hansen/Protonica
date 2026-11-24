"""
replica_exchange.py: pH replica exchange (pH-REMD) for constant-pH MD, after Itoh, Damjanovic and
Brooks (Proteins 2011) and Swails, York and Roitberg (J. Chem. Theory Comput. 2014).

Each replica is an ordinary :class:`~protonica.cphsimulation.CpHSimulation`, one per process, at one
pH of a ladder. Periodically, replicas at adjacent pH values attempt to swap their pH: the
configurations, velocities and protonation states stay where they are and only the solution pH moves,
so a conformation that titrates at one pH can carry its sampling to the neighbouring ones. Because the
replicas share every term of the Hamiltonian but the pH, the swap is accepted with

    P_acc = min{ 1, exp[ ln10 (N_i - N_j) (pH_i - pH_j) ] },

where ``N`` is a replica's total number of titratable protons; the reference energies and pKa terms are
the same on both sides and cancel. Neighbour pairs alternate between (0,1)(2,3)... and (1,2)(3,4)...
on successive attempts.

The replicas communicate through a communicator with ``rank``, ``size``, ``allgather`` and ``bcast``
(an ``mpi4py`` ``COMM_WORLD`` by default, imported only when needed). Every rank gathers every
replica's (pH index, proton count), and all ranks draw the same random numbers from a seed rank 0
broadcasts, so each one reaches the same decisions without further messages. Each replica's
protonation log records the pH of every sweep, so :mod:`protonica.analysis` reassembles the per-pH
time series from the replica logs afterwards, and :mod:`protonica.demux` sorts the trajectories the
replicas wrote (through a :class:`~protonica.reporters.FrameLogReporter`) into one per pH.

Given ``exchange_log=``, rank 0 also writes the *exchange log*: a small text file with one line per
round of swaps, holding the round, the MD step and time it took place at, and the ladder position of
every replica after it. It is the record of the run as a whole rather than of one replica, and serves
three purposes. A continued run restores from it which replica was at which pH, where the alternation
of the pairs stood and the acceptance counts (``resume=True``). :func:`load_exchange_log` reads it
back as an :class:`ExchangeLog`, which gives the swap acceptance per pair and the round trips of every
replica between the ends of the ladder, the measure of whether the replicas mix. And
:meth:`ExchangeLog.index_at` tells the pH of every replica at any step, independently of the replicas'
own logs. ``python -m protonica.replica_exchange exchange.log`` prints the summary.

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
import math
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, TextIO, Tuple, Union

import numpy as np

LN10 = math.log(10.0)

_LOG_MAGIC = "# Protonica pH replica exchange log"


def exchange_log_probability(protons_i: int, protons_j: int, pH_i: float, pH_j: float) -> float:
    """
    Log acceptance ratio of swapping the pH of two replicas.

    Parameters
    ----------
    protons_i, protons_j : int
        Total titratable protons of the replicas currently at ``pH_i`` and ``pH_j``.
    pH_i, pH_j : float
        Their current pH.

    Returns
    -------
    float
        ``ln10 (N_i - N_j)(pH_i - pH_j)``; the swap is accepted with probability
        ``min(1, exp(value))``. It is negative when the swap would leave more protons at the higher
        pH, which equilibrium disfavours.
    """
    return LN10 * (protons_i - protons_j) * (pH_i - pH_j)


def attempt_exchanges(ph_index: Sequence[int], protons: Sequence[int], ladder: Sequence[float],
                      parity: int, rng: np.random.Generator) -> Tuple[List[int], List[Tuple[int, bool]]]:
    """
    One round of neighbour swaps on the pH ladder.

    Parameters
    ----------
    ph_index : sequence of int
        ``ph_index[r]``: the ladder position replica ``r`` is at. A permutation of ``range(n)``.
    protons : sequence of int
        ``protons[r]``: replica ``r``'s total titratable protons.
    ladder : sequence of float
        The pH values, ascending.
    parity : int
        0 pairs ladder positions (0,1), (2,3), ...; 1 pairs (1,2), (3,4), ...
    rng : numpy.random.Generator
        One uniform draw is taken per pair whose log acceptance is negative, in ladder order, so
        replicas sharing a seed and the same inputs stay in step.

    Returns
    -------
    new_index : list of int
        The ladder position of each replica after the round.
    outcomes : list of (int, bool)
        ``(k, accepted)`` for each pair attempted, ``k`` being the lower ladder position.
    """
    n = len(ladder)
    new_index = list(int(k) for k in ph_index)
    at = {k: r for r, k in enumerate(new_index)}               # ladder position -> replica
    if sorted(at) != list(range(n)) or len(new_index) != n:
        raise ValueError("ph_index must assign each replica a distinct ladder position.")
    outcomes = []
    for k in range(parity % 2, n - 1, 2):
        a, b = at[k], at[k + 1]
        log_p = exchange_log_probability(protons[a], protons[b], ladder[k], ladder[k + 1])
        accepted = log_p >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_p
        if accepted:
            new_index[a], new_index[b] = k + 1, k
            at[k], at[k + 1] = b, a
        outcomes.append((k, accepted))
    return new_index, outcomes


class PHReplicaExchange:
    """
    Drive one replica of a pH replica-exchange run.

    Parameters
    ----------
    simulation : CpHSimulation
        This process's replica, built and equilibrated as for an ordinary constant-pH run.
    ladder : sequence of float
        The pH values, one per replica (sorted ascending here). Replica ``r`` starts at the
        ``r``-th one.
    comm : communicator, optional
        Anything with ``rank``, ``size``, ``allgather`` and ``bcast``; ``mpi4py.MPI.COMM_WORLD`` by
        default. ``size`` must equal the ladder length.
    seed : int, optional
        Seed of the shared exchange random stream; rank 0's (or a fresh one) is broadcast.
    exchange_log : str or path-like, optional
        Where rank 0 writes the exchange log: one line per round of swaps with the ladder position
        of every replica after it (see :func:`load_exchange_log`). ``None`` writes none.
    resume : bool, default=False
        Continue the run ``exchange_log`` records: every replica takes the ladder position of the
        log's last round rather than the ``r``-th, the rounds are numbered on from it (which keeps
        the alternation of the pairs), and the acceptance counts carry over. The log is appended
        to. This restores which replica is at which pH and nothing else: each replica's
        coordinates, velocities and protonation states must be restored on ``simulation`` by the
        caller, from where that replica stopped. A simulation that is at an earlier MD step than
        the log's last round (restored from an older point of the run, or without its step
        counter) is continued all the same, with a warning.
    overwrite : bool, default=False
        Replace an existing ``exchange_log`` instead of refusing to start.

    Attributes
    ----------
    ph_index : int
        This replica's current ladder position.
    n_attempted, n_accepted : numpy.ndarray
        Per neighbour pair ``(k, k+1)``: swaps attempted and accepted, identical on every rank.
    exchange_log : str or None
        Path of the exchange log.

    Raises
    ------
    FileExistsError
        If ``exchange_log`` exists and neither ``resume`` nor ``overwrite`` is set.
    FileNotFoundError
        If ``resume`` is set and ``exchange_log`` does not exist.
    ValueError
        If the ladder does not match the number of replicas or, on ``resume``, the log's.

    Notes
    -----
    The exchange log is opened by rank 0. If that fails, the error is raised on every rank, so a
    run that cannot start stops instead of waiting on a rank that is gone.
    """

    def __init__(self, simulation: Any, ladder: Sequence[float], comm: Optional[Any] = None,
                 seed: Optional[int] = None, *,
                 exchange_log: Optional[Union[str, "os.PathLike[str]"]] = None,
                 resume: bool = False, overwrite: bool = False) -> None:
        if comm is None:
            from mpi4py import MPI          # only here: importing mpi4py initializes MPI
            comm = MPI.COMM_WORLD
        self.comm = comm
        self.ladder = sorted(float(p) for p in ladder)
        if len(self.ladder) != comm.size:
            raise ValueError(f"{len(self.ladder)} pH values for {comm.size} replicas; give one each.")
        if len(set(self.ladder)) != len(self.ladder):
            raise ValueError("The pH ladder has repeated values.")
        if resume and exchange_log is None:
            raise ValueError("resume=True needs the exchange_log of the run to continue.")
        if resume and overwrite:
            raise ValueError("resume=True appends to the exchange log and overwrite=True replaces "
                             "it; set one of them.")
        self.simulation = simulation
        self.exchange_log = None if exchange_log is None else os.fspath(exchange_log)
        self._log: Optional[TextIO] = None
        seed = comm.bcast(seed if seed is not None else int(np.random.SeedSequence().entropy % 2**63),
                          root=0)

        # Rank 0 opens the log and, on resume, reads from it where the run stood; every rank is told.
        outcome = None
        if comm.rank == 0:
            try:
                outcome = (True, self._open_log(resume, overwrite, seed))
            except Exception as error:
                outcome = (False, error)
        opened, start = comm.bcast(outcome, root=0)
        if not opened:
            raise start
        assignment, self._round, attempted, accepted = start
        self.ph_index = int(assignment[comm.rank])
        # A continued run must not replay the random numbers the first part drew.
        self._rng = np.random.default_rng(seed if self._round == 0 else [seed, self._round])
        self.n_attempted = np.array(attempted, dtype=int)
        self.n_accepted = np.array(accepted, dtype=int)
        simulation.setpH(self.ladder[self.ph_index])

    @property
    def pH(self) -> float:
        """This replica's current pH."""
        return self.ladder[self.ph_index]

    @property
    def acceptance(self) -> np.ndarray:
        """Swap acceptance per neighbour pair (``nan`` where none was attempted)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.n_accepted / self.n_attempted

    def exchange(self) -> bool:
        """
        Attempt one round of neighbour swaps; returns whether this replica's pH changed.

        Collective: every replica must call it at the same point.
        """
        gathered = self.comm.allgather((self.ph_index, self.simulation.protonation.getTotalProtons()))
        ph_index = [g[0] for g in gathered]
        protons = [g[1] for g in gathered]
        new_index, outcomes = attempt_exchanges(ph_index, protons, self.ladder, self._round % 2,
                                                self._rng)
        self._round += 1
        for k, accepted in outcomes:
            self.n_attempted[k] += 1
            self.n_accepted[k] += int(accepted)
        if self._log is not None:
            self._write_round(new_index)
        moved = new_index[self.comm.rank] != self.ph_index
        self.ph_index = new_index[self.comm.rank]
        if moved:
            self.simulation.setpH(self.pH)
        return moved

    def run(self, cycles: int, md_steps_per_cycle: int, *, exchange_every: int = 1,
            record: bool = True) -> None:
        """
        Constant-pH MD with pH swaps: each cycle is ``md_steps_per_cycle`` of MD and a titration
        sweep (:meth:`~protonica.cphsimulation.CpHSimulation.runCpHMD`), recorded at the pH it ran
        at, followed every ``exchange_every`` cycles by a round of swaps. Collective.
        """
        if exchange_every < 1:
            raise ValueError(f"exchange_every must be >= 1, got {exchange_every}.")
        for cycle in range(int(cycles)):
            self.simulation.runCpHMD(1, md_steps_per_cycle, record=record)
            if (cycle + 1) % exchange_every == 0:
                self.exchange()

    def close(self) -> None:
        """Close the exchange log. Its lines are on disk as they are written; this frees the file."""
        if self._log is not None:
            self._log.close()
            self._log = None

    # ---- the exchange log (rank 0) ----

    def _clock(self) -> Tuple[int, float]:
        """This replica's MD step and time (ps)."""
        from openmm import unit
        time = self.simulation.context.getState().getTime()
        return int(self.simulation.currentStep), float(time.value_in_unit(unit.picosecond))

    def _write_round(self, assignment: Sequence[int]) -> None:
        """One line: the round, when it took place, and every replica's ladder position after it."""
        step, time = self._clock()
        self._log.write(f"{self._round} {step} {time:.4f} {' '.join(str(int(k)) for k in assignment)}\n")
        self._log.flush()

    def _open_log(self, resume: bool, overwrite: bool, seed: int
                  ) -> Tuple[List[int], int, List[int], List[int]]:
        """
        Open the exchange log, new or to be continued, and return where the run starts: every
        replica's ladder position, the round, and the swaps attempted and accepted per pair.
        """
        n = len(self.ladder)
        fresh = (list(range(n)), 0, [0] * (n - 1), [0] * (n - 1))
        path = self.exchange_log
        if path is None:
            return fresh
        if not resume:
            if os.path.exists(path) and not overwrite:
                raise FileExistsError(
                    f"{path} exists. Pass resume=True to continue the run it records, or "
                    f"overwrite=True to replace it.")
            self._log = open(path, "w", encoding="utf-8")
            self._log.write(f"{_LOG_MAGIC}, version 1\n"
                            f"# ladder: {' '.join(repr(pH) for pH in self.ladder)}\n"
                            f"# seed: {seed}\n"
                            f"# round, MD step, time (ps), then the ladder position of each replica "
                            f"(0 to {n - 1}) after the round; round 0 is the start\n")
            self._round = 0
            self._write_round(fresh[0])
            return fresh

        log, valid_end = _read_exchange_log(path)
        if not np.array_equal(log.ladder, self.ladder):
            raise ValueError(f"{path} records a run on the pH ladder "
                             f"{', '.join(f'{pH:g}' for pH in log.ladder)}, not on "
                             f"{', '.join(f'{pH:g}' for pH in self.ladder)}.")
        if len(log) == 0:
            raise ValueError(f"{path} holds no round to continue from.")
        attempted, accepted = log.attempts()
        with open(path, "r+b") as handle:           # drop a line the last run was killed in
            handle.truncate(valid_end)
        step, time = self._clock()
        if step < int(log.steps[-1]):
            warnings.warn(
                f"{path} ends with round {int(log.rounds[-1])} at MD step {int(log.steps[-1])}, and "
                f"this run starts at step {step}, before it. The replicas continue at the pH that "
                f"round left them at, but the steps from {step} on are numbered a second time: files "
                f"that are appended to will hold them twice, and a step no longer identifies a "
                f"round. To continue with one clock, restore every replica from where it stopped "
                f"(an OpenMM state or checkpoint holds the step counter).", stacklevel=3)
        self._log = open(path, "a", encoding="utf-8")
        self._log.write(f"# resumed after round {int(log.rounds[-1])} at MD step {step}, time "
                        f"{time:.4f} ps; seed: {seed}\n")
        self._log.flush()
        return (log.ph_index[-1].tolist(), int(log.rounds[-1]), attempted.tolist(), accepted.tolist())


# ============================================================
# Reading the exchange log
# ============================================================

@dataclass
class ExchangeLog:
    """
    The exchange log of a pH replica-exchange run: which replica was at which pH, round by round.

    With ``m`` lines (the start and one per round of swaps) and ``n`` replicas:

    Attributes
    ----------
    ladder : numpy.ndarray
        The ``n`` pH values, ascending.
    rounds : numpy.ndarray
        Shape ``(m,)``: the round each line records; 0 is the start of the run.
    steps, times : numpy.ndarray
        Shape ``(m,)``: the MD step and time (ps) at which the round took place.
    ph_index : numpy.ndarray
        Shape ``(m, n)``: ``ph_index[i, r]`` is the ladder position of replica ``r`` after that
        round, which it holds until the next one.
    """
    ladder: np.ndarray
    rounds: np.ndarray
    steps: np.ndarray
    times: np.ndarray
    ph_index: np.ndarray

    def __len__(self) -> int:
        return len(self.rounds)

    @property
    def pH(self) -> np.ndarray:
        """Shape ``(m, n)``: the pH of every replica after each round."""
        return self.ladder[self.ph_index]

    @property
    def replica_at(self) -> np.ndarray:
        """Shape ``(m, n)``: ``replica_at[i, k]`` is the replica at ladder position ``k``."""
        return np.argsort(self.ph_index, axis=1)

    def attempts(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Swaps attempted and accepted per neighbour pair ``(k, k+1)`` of the ladder.

        Round ``R`` tries the pairs with ``k`` even if ``R`` is odd and those with ``k`` odd if
        ``R`` is even; a swap was accepted if the replica at position ``k`` is another one after
        the round. Rounds whose predecessor is not in the log are not counted.

        Returns
        -------
        attempted, accepted : numpy.ndarray
            Shape ``(n - 1,)`` each.
        """
        pairs = max(len(self.ladder) - 1, 0)
        attempted = np.zeros(pairs, dtype=int)
        accepted = np.zeros(pairs, dtype=int)
        if len(self) > 1:
            at = self.replica_at
            follows = np.diff(self.rounds) == 1
            parity = (self.rounds[1:] - 1) % 2
            for k in range(pairs):
                tried = follows & (parity == k % 2)
                attempted[k] = np.count_nonzero(tried)
                accepted[k] = np.count_nonzero(tried & (at[1:, k] != at[:-1, k]))
        return attempted, accepted

    @property
    def acceptance(self) -> np.ndarray:
        """Swap acceptance per neighbour pair (``nan`` where none was attempted)."""
        attempted, accepted = self.attempts()
        with np.errstate(invalid="ignore", divide="ignore"):
            return accepted / attempted

    def round_trips(self) -> np.ndarray:
        """
        How often each replica crossed the whole ladder and came back.

        A replica that diffuses freely over the ladder carries conformations from one end of the pH
        range to the other; one that stays within a few rungs does not, however high the swap
        acceptance. A round trip is counted each time a replica has gone from one end of the ladder
        to the other and back to the end it started from.

        Returns
        -------
        numpy.ndarray
            Shape ``(n,)``: round trips completed by each replica.
        """
        top = len(self.ladder) - 1
        trips = np.zeros(len(self.ladder), dtype=int)
        if top < 1:
            return trips
        for r in range(len(self.ladder)):
            position = self.ph_index[:, r]
            ends = position[(position == 0) | (position == top)]
            trips[r] = np.count_nonzero(np.diff(ends)) // 2
        return trips

    def index_at(self, step: Any) -> np.ndarray:
        """
        The ladder position of every replica while the run reached a given MD step.

        The pH changes after the MD of a cycle, so the configuration at the very step a round took
        place at was still sampled at the pH from before it: the answer is that of the last round
        at an earlier step.

        Parameters
        ----------
        step : int or array of int
            MD steps, after the start of the run.

        Returns
        -------
        numpy.ndarray
            Shape ``(n,)``, or ``(len(step), n)`` for an array: the ladder position of each replica.

        Raises
        ------
        ValueError
            If the log holds no round, if a step is not after the start of the log, or if the log's
            steps do not increase throughout (a continued run that restarted its step counter),
            which leaves a step without a single meaning.
        """
        if len(self) == 0:
            raise ValueError("This exchange log holds no round, so no step has a pH in it.")
        if np.any(np.diff(self.steps) < 0):
            raise ValueError("The steps of this exchange log do not increase throughout, so a step "
                             "does not identify a round.")
        steps = np.asarray(step, dtype=np.int64)
        if np.any(steps <= self.steps[0]):
            raise ValueError(f"The run this log records starts at step {int(self.steps[0])}; only "
                             f"later steps have a pH in it.")
        return self.ph_index[np.searchsorted(self.steps, steps, side="left") - 1]


def _read_exchange_log(path: Union[str, "os.PathLike[str]"]) -> Tuple[ExchangeLog, int]:
    """Parse an exchange log; also return the byte at which its last whole line ends."""
    path = os.fspath(path)
    with open(path, "rb") as handle:
        data = handle.read()
    valid_end = data.rfind(b"\n") + 1                   # what follows is a line cut short
    lines = data[:valid_end].decode("utf-8", errors="replace").splitlines()
    if not lines or not lines[0].startswith(_LOG_MAGIC):
        raise ValueError(f"{path} is not a Protonica exchange log.")
    ladder: Optional[List[float]] = None
    rows: List[List[int]] = []
    times: List[float] = []
    for number, line in enumerate(lines, start=1):
        if line.startswith("# ladder:"):
            ladder = [float(value) for value in line.split(":", 1)[1].split()]
        if line.startswith("#") or not line.strip():
            continue
        fields = line.split()
        try:
            if ladder is None or len(fields) != 3 + len(ladder):
                raise ValueError
            rows.append([int(fields[0]), int(fields[1])] + [int(value) for value in fields[3:]])
            times.append(float(fields[2]))
        except ValueError:
            raise ValueError(f"{path}, line {number}: not a round of "
                             f"{'an unknown number of' if ladder is None else len(ladder)} replicas: "
                             f"{line!r}") from None
    if ladder is None:
        raise ValueError(f"{path} does not name its pH ladder.")
    table = np.array(rows, dtype=np.int64).reshape(len(rows), 2 + len(ladder))
    ph_index = table[:, 2:]
    if np.any(np.sort(ph_index, axis=1) != np.arange(len(ladder))):
        bad = int(np.flatnonzero(np.any(np.sort(ph_index, axis=1) != np.arange(len(ladder)), axis=1))[0])
        raise ValueError(f"{path}: in round {int(table[bad, 0])} the replicas are not at each ladder "
                         f"position once.")
    return ExchangeLog(np.array(ladder, dtype=float), table[:, 0], table[:, 1],
                       np.array(times, dtype=float), ph_index), valid_end


def load_exchange_log(path: Union[str, "os.PathLike[str]"]) -> ExchangeLog:
    """
    Read the exchange log a :class:`PHReplicaExchange` wrote (its ``exchange_log=``).

    Parameters
    ----------
    path : str or path-like
        The log.

    Returns
    -------
    ExchangeLog
        The rounds recorded. A last line cut short (the run was killed while writing it) is left
        out.

    Raises
    ------
    ValueError
        If the file is not an exchange log, or a line within it is damaged.
    """
    return _read_exchange_log(path)[0]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m protonica.replica_exchange EXCHANGE_LOG``: swap acceptance and round trips."""
    parser = argparse.ArgumentParser(
        prog="python -m protonica.replica_exchange",
        description="Summarize the exchange log of a pH replica-exchange run: the swap acceptance "
                    "of every neighbour pair and how often each replica crossed the ladder.")
    parser.add_argument("log", help="the exchange log (PHReplicaExchange's exchange_log=)")
    args = parser.parse_args(argv)
    try:
        log = load_exchange_log(args.log)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    rounds = max(len(log) - 1, 0)
    print(f"{len(log.ladder)} replicas · pH {', '.join(f'{pH:g}' for pH in log.ladder)} · "
          f"{rounds} round{'' if rounds == 1 else 's'} of swaps"
          + (f" · steps {int(log.steps[0])} to {int(log.steps[-1])}" if len(log) else ""))
    attempted, accepted = log.attempts()
    print("\nswap acceptance by neighbour pair")
    for k, rate in enumerate(log.acceptance):
        pair = f"{log.ladder[k]:g} / {log.ladder[k + 1]:g}"
        print(f"  pH {pair:<16}{rate:6.3f}   ({accepted[k]} of {attempted[k]})")
    trips = log.round_trips()
    print("\nround trips over the whole ladder, by replica")
    for r, count in enumerate(trips):
        print(f"  replica {r:<4d}{count:6d}")
    print(f"  in all      {int(trips.sum()):6d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

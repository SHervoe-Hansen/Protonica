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
protonation log records the pH of every sweep, so the per-pH time series are reassembled from the
replica logs afterwards (see ``examples/anniversary_hewl/analyze_hewl.py``).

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
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

LN10 = math.log(10.0)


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

    Attributes
    ----------
    ph_index : int
        This replica's current ladder position.
    n_attempted, n_accepted : numpy.ndarray
        Per neighbour pair ``(k, k+1)``: swaps attempted and accepted, identical on every rank.
    """

    def __init__(self, simulation: Any, ladder: Sequence[float], comm: Optional[Any] = None,
                 seed: Optional[int] = None) -> None:
        if comm is None:
            from mpi4py import MPI          # only here: importing mpi4py initializes MPI
            comm = MPI.COMM_WORLD
        self.comm = comm
        self.ladder = sorted(float(p) for p in ladder)
        if len(self.ladder) != comm.size:
            raise ValueError(f"{len(self.ladder)} pH values for {comm.size} replicas; give one each.")
        if len(set(self.ladder)) != len(self.ladder):
            raise ValueError("The pH ladder has repeated values.")
        self.simulation = simulation
        self.ph_index = comm.rank
        seed = comm.bcast(seed if seed is not None else int(np.random.SeedSequence().entropy % 2**63),
                          root=0)
        self._rng = np.random.default_rng(seed)
        self._round = 0
        self.n_attempted = np.zeros(len(self.ladder) - 1, dtype=int)
        self.n_accepted = np.zeros(len(self.ladder) - 1, dtype=int)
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

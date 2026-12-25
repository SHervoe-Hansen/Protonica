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
protonation log (a :class:`~protonica.reporters.ProtonationReporter`) holds the pH with every record,
so :mod:`protonica.analysis` reassembles the per-pH time series from the replica logs afterwards, and
:mod:`protonica.demux` sorts the trajectories the replicas wrote (through a
:class:`~protonica.reporters.FrameLogReporter`) into one per pH.

Given ``exchangeLog=``, rank 0 also writes the *exchange log*: a small text file with one line per
round of swaps, holding the round, the MD step and time it took place at, and the ladder position of
every replica after it. It is the record of the run as a whole rather than of one replica, and serves
three purposes. A continued run restores from it which replica was at which pH, where the alternation
of the pairs stood and the acceptance counts (``resume=True``). :func:`loadExchangeLog` reads it
back as an :class:`ExchangeLog`, which gives the swap acceptance per pair and the round trips of every
replica between the ends of the ladder, the measure of whether the replicas mix. And
:meth:`ExchangeLog.indexAt` tells the pH of every replica at any step, independently of the replicas'
own logs. ``protonica exchanges exchange.log`` prints the summary.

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
import socket
import sys
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, TextIO, Tuple, Union

import numpy as np

from ._quantities import checkedCount, checkedPH

LN10 = math.log(10.0)

_LOG_MAGIC = "# Protonica pH replica exchange log"


def exchangeLogProbability(protons_i: int, protons_j: int, pH_i: float, pH_j: float) -> float:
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


def attemptExchanges(pHIndex: Sequence[int], protons: Sequence[int], ladder: Sequence[float],
                      parity: int, rng: np.random.Generator) -> Tuple[List[int], List[Tuple[int, bool]]]:
    """
    One round of neighbour swaps on the pH ladder.

    Parameters
    ----------
    pHIndex : sequence of int
        ``pHIndex[r]``: the ladder position replica ``r`` is at. A permutation of ``range(n)``.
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
    new_index = list(int(k) for k in pHIndex)
    at = {k: r for r, k in enumerate(new_index)}               # ladder position -> replica
    if sorted(at) != list(range(n)) or len(new_index) != n:
        raise ValueError("pHIndex must assign each replica a distinct ladder position.")
    outcomes = []
    for k in range(parity % 2, n - 1, 2):
        a, b = at[k], at[k + 1]
        log_p = exchangeLogProbability(protons[a], protons[b], ladder[k], ladder[k + 1])
        accepted = log_p >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_p
        if accepted:
            new_index[a], new_index[b] = k + 1, k
            at[k], at[k + 1] = b, a
        outcomes.append((k, accepted))
    return new_index, outcomes


# ============================================================
# A GPU for every replica
# ============================================================

# A device is the properties that pick it: {"DeviceIndex": "0"}. The devices of a platform are a list of
# them, or None where OpenMM does not say how many there are.
_Devices = Optional[List[Dict[str, str]]]

# What a launcher sets to show a rank some of the GPUs of its node.
_VISIBLE = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


def _gpuPlatforms(precision: str) -> List[Tuple[str, _Devices]]:
    """The platforms of this process that run on a GPU, the fastest first, each with its devices."""
    from openmm import Platform
    found = []
    for index in range(Platform.getNumPlatforms()):
        platform = Platform.getPlatform(index)
        if "DeviceIndex" not in platform.getPropertyNames():
            continue
        devices: _Devices
        if hasattr(platform, "getDevices"):
            devices = [{name: value for name, value in dict(device).items() if name.endswith("Index")}
                       for device in platform.getDevices({"Precision": precision})]
        else:                                   # an older OpenMM: all there is to go by is what the launcher set
            visible = os.environ.get(_VISIBLE[0])
            devices = None if visible is None else [
                {"DeviceIndex": str(place)} for place, name in enumerate(visible.split(",")) if name.strip()]
        if devices is None or devices:
            found.append((platform.getSpeed(), platform.getName(), devices))
    return [(name, devices) for _speed, name, devices in sorted(found, key=lambda entry: -entry[0])]


def _assignDevices(everyone: Sequence[Tuple[str, str, Union[str, List[Tuple[str, _Devices]]]]]
                   ) -> Tuple[str, List[Dict[str, str]], str]:
    """
    Which platform the replicas run on, the device of each, and what there is to warn of.

    ``everyone`` holds for each replica the name of its node, what its launcher set to show it some of the
    node's GPUs (empty where it set nothing), and :func:`_gpuPlatforms` of it, or the error it met. Every
    replica works this out from the same list, so all of them come to the same answer or raise the same error.
    """
    for rank, (node, _visible, platforms) in enumerate(everyone):
        if isinstance(platforms, str):
            raise RuntimeError(f"Replica {rank}, on node {node}, cannot ask OpenMM for its GPUs: {platforms}")
    fastest = [platforms[0][0] if platforms else None for _node, _visible, platforms in everyone]
    for rank, name in enumerate(fastest):
        if name != fastest[0]:
            raise RuntimeError(
                f"The replicas would not all run on the same platform: replica 0, on node {everyone[0][0]}, on "
                f"{fastest[0] or 'the CPU'}, and replica {rank}, on node {everyone[rank][0]}, on {name or 'the CPU'}. "
                f"(OpenMM lists what it could not load, and why, in Platform.getPluginLoadFailures().)")
    if fastest[0] is None:
        return "CPU", [{} for _ in everyone], ""
    shown = [(node, visible) for node, visible, _platforms in everyone]
    assigned, shared = [], ""
    for rank, (node, visible, platforms) in enumerate(everyone):
        # Those that are shown the same GPUs take them in turn; one that is shown its own takes the first.
        beside, place = shown.count(shown[rank]), shown[:rank].count(shown[rank])
        devices = platforms[0][1]
        if devices is None:
            assigned.append({"DeviceIndex": str(place)})
        elif len(devices) == 1:                 # each its own under one name, or one for all of them
            assigned.append(devices[0])
            if beside > 1 and not visible and not shared:
                shared = f"The {beside} replicas on node {node} share its one GPU"
        elif len(devices) >= beside:
            assigned.append(devices[place])
        else:
            raise RuntimeError(
                f"{beside} replicas were started on node {node}, which shows them {len(devices)} GPUs. Start one for "
                f"each GPU (mpirun has an option for the number of processes per node), or give every simulation "
                f"its platform yourself.")
    return fastest[0], assigned, shared


def replicaPlatform(comm: Optional[Any] = None, precision: str = "mixed") -> Tuple[Any, Dict[str, str]]:
    """
    A GPU for this replica: the platform and the platform properties for its simulation.

    A simulation that is given none takes the first GPU of its node, and then all the replicas on a node share
    that one. Here the replicas on a node take its GPUs in turn::

        platform, properties = replicaPlatform()
        simulation = CpHSimulation(..., platform=platform, platformProperties=properties)

    Collective: every replica calls it at the same point.

    Parameters
    ----------
    comm : communicator, optional
        As for :class:`PHReplicaExchange`; ``mpi4py.MPI.COMM_WORLD`` by default.
    precision : str, default="mixed"
        ``"mixed"`` or ``"double"``. (OpenMM has ``"single"`` as well, in which the work of a switch is
        mostly round-off.)

    Returns
    -------
    platform : openmm.Platform
        The fastest platform that runs on a GPU, or the CPU platform where no replica has a GPU.
    properties : dict
        The device and the precision, for ``platformProperties=``; empty on the CPU.

    Raises
    ------
    RuntimeError
        On every replica alike: if a node has more than one GPU and fewer than replicas, or if some replicas
        have a GPU, or another platform, and others have not.
    ValueError
        If ``precision`` is none of OpenMM's.

    Warns
    -----
    UserWarning
        On replica 0: if there is no GPU, or if several replicas share the one GPU of a node.

    Notes
    -----
    Where the launcher shows each process GPUs of its own (as Slurm does with ``--gpus-per-task``, through
    ``CUDA_VISIBLE_DEVICES``), it has chosen already, and a replica takes the first that it sees.
    """
    from openmm import Platform
    if precision not in ("single", "mixed", "double"):
        raise ValueError(f"precision is 'single', 'mixed' or 'double', not {precision!r}.")
    if comm is None:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    try:                                        # said to every replica, not raised on this one alone
        platforms: Union[str, List[Tuple[str, _Devices]]] = _gpuPlatforms(precision)
    except Exception as error:
        platforms = f"{type(error).__name__}: {error}"
    visible = " ".join(f"{name}={os.environ[name]}" for name in _VISIBLE if name in os.environ)
    everyone = comm.allgather((socket.gethostname(), visible, platforms))
    name, assigned, remark = _assignDevices(everyone)
    if name == "CPU":
        if comm.rank == 0:
            failures = Platform.getPluginLoadFailures()
            warnings.warn("OpenMM finds no GPU, so the replicas run on the CPU, which is right and far too slow for "
                          "a protein." + (f" ({failures[0]})" if failures else ""), stacklevel=2)
        return Platform.getPlatformByName("CPU"), {}
    if remark and comm.rank == 0:
        warnings.warn(f"{remark}, and each of them runs at a fraction of its speed. If that is not what was meant, "
                      f"start one replica per GPU.", stacklevel=2)
    return Platform.getPlatformByName(name), {"Precision": precision, **assigned[comm.rank]}


# ============================================================
# The replica exchange
# ============================================================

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
        Seed of the shared exchange random stream; rank 0's (or a fresh one) is broadcast. It decides
        the swaps only: each replica's own random numbers come from its simulation's seed
        (``CpHSimulation(..., seed=)``), which has to differ from replica to replica.
    exchangeInterval : int, optional
        The number of MD steps between two rounds of swaps in :meth:`run`
        (:attr:`exchangeInterval`): a multiple of the simulation's ``titrationInterval``. Left
        out, it is that interval itself, a round of swaps after every sweep.
    exchangeLog : str or path-like, optional
        Where rank 0 writes the exchange log: one line per round of swaps with the ladder position
        of every replica after it (see :func:`loadExchangeLog`). ``None`` writes none.
    resume : bool, default=False
        Continue the run ``exchangeLog`` records: every replica takes the ladder position of the
        log's last round rather than the ``r``-th, the rounds are numbered on from it (which keeps
        the alternation of the pairs), and the acceptance counts carry over. The log is appended
        to. This restores which replica is at which pH and nothing else: each replica's
        coordinates, velocities and protonation states must be restored on ``simulation`` by the
        caller, from where that replica stopped. A simulation that is at an earlier MD step than
        the log's last round (restored from an older point of the run, or without its step
        counter) is continued all the same, with a warning, as long as every replica stands at
        that step: :meth:`run` refuses replicas whose step counts differ.
    overwrite : bool, default=False
        Replace an existing ``exchangeLog`` instead of refusing to start.

    Attributes
    ----------
    pHIndex : int
        This replica's current ladder position.
    numAttempted, numAccepted : numpy.ndarray
        Per neighbour pair ``(k, k+1)``: swaps attempted and accepted, identical on every rank.
    exchangeLog : str or None
        Path of the exchange log.

    Raises
    ------
    FileExistsError
        If ``exchangeLog`` exists and neither ``resume`` nor ``overwrite`` is set.
    FileNotFoundError
        If ``resume`` is set and ``exchangeLog`` does not exist.
    TypeError
        If a value of the ladder is no number, or ``exchangeInterval`` no whole number.
    ValueError
        If the ladder does not match the number of replicas or, on ``resume``, the log's, if
        ``exchangeInterval`` is below one, if two replicas were built with the same seed or run
        their dynamics from the same one, or if two replicas do not sample the same ensemble.

    Warns
    -----
    UserWarning
        On replica 0, if the replicas do not have the same number of particles: the exchange is right, but
        the frames of one pH then come from different systems and cannot be put into one trajectory.

    Notes
    -----
    What is known of a pH is put together from every replica that held it, so the replicas have to
    share everything but the pH: the titration sites, the temperature, and the reference energies and
    pKa values their moves are decided with. They are compared here, and every replica refuses the run
    where two of them differ. (A structure that each replica solvates by itself gets its ions, and perhaps
    its number of waters, at random. Let one of them build it and hand it to the others:
    ``modeller = comm.bcast(modeller, root=0)``.)

    The exchange log is opened by rank 0. If that fails, the error is raised on every rank, so a
    run that cannot start stops instead of waiting on a rank that is gone.

    Two replicas built with one seed would be driven by the same thermostat noise and decide their
    moves on the same random numbers, which ties together what the method takes to be independent.
    That is refused here, on every rank, for the seed a simulation was built with and for a seed
    set on its integrator. A simulation built without either draws its own, so the usual script
    needs nothing; one that seeds its replicas gives each its own (``seed=base + comm.rank``).
    The simulations' seeds are written into the exchange log.
    """

    def __init__(self, simulation: Any, ladder: Sequence[float], comm: Optional[Any] = None,
                 seed: Optional[int] = None, *,
                 exchangeInterval: Optional[int] = None,
                 exchangeLog: Optional[Union[str, "os.PathLike[str]"]] = None,
                 resume: bool = False, overwrite: bool = False) -> None:
        if comm is None:
            from mpi4py import MPI          # only here: importing mpi4py initializes MPI
            comm = MPI.COMM_WORLD
        self.comm = comm
        # Checked here as a simulation checks its pH, and before the first collective call: a value
        # that is no number would otherwise stop the one rank it is assigned on and leave the rest.
        ladder = list(ladder)               # read once: a generator or a map() is a ladder too
        if any(p is None for p in ladder):
            raise TypeError("The pH ladder holds None; give a number for every replica.")
        self.ladder = sorted(checkedPH(p) for p in ladder)
        if len(self.ladder) != comm.size:
            raise ValueError(f"{len(self.ladder)} pH values for {comm.size} replicas; give one each.")
        if len(set(self.ladder)) != len(self.ladder):
            raise ValueError("The pH ladder has repeated values.")
        if resume and exchangeLog is None:
            raise ValueError("resume=True needs the exchangeLog of the run to continue.")
        if resume and overwrite:
            raise ValueError("resume=True appends to the exchange log and overwrite=True replaces "
                             "it; set one of them.")
        self.simulation = simulation
        # Like the ladder, checked where every rank sees the same thing and refuses it together.
        # (Whether it is a multiple of the simulations' titrationInterval is for run() to ask of
        # all the replicas at once.)
        self.exchangeInterval = exchangeInterval
        self.exchangeLog = None if exchangeLog is None else os.fspath(exchangeLog)
        self._log: Optional[TextIO] = None
        # Every rank sees every replica's seeds, so every rank refuses the same thing.
        gathered = comm.allgather(self._seedsOf(simulation))
        self._simulationSeeds = [own for own, _dynamics in gathered]
        for rank, own in enumerate(self._simulationSeeds):
            if own is not None and own in self._simulationSeeds[:rank]:
                raise ValueError(
                    f"Replicas {self._simulationSeeds.index(own)} and {rank} were built with the same "
                    f"seed ({own}), so they would draw the same random numbers: the same thermostat "
                    f"noise, and the same Monte Carlo decisions. Give each replica its own "
                    f"(seed=base + comm.rank, say), or none, and each draws one.")
        # The same for a seed set on the integrators themselves, which the simulations' own seeds
        # do not show (and two of those may, rarely, lead to one seed for the dynamics).
        dynamics = [theirs for _own, theirs in gathered]
        for rank, theirs in enumerate(dynamics):
            if theirs is not None and theirs in dynamics[:rank]:
                raise ValueError(
                    f"Replicas {dynamics.index(theirs)} and {rank} run their dynamics from the same "
                    f"random number seed ({theirs}), so their thermostats would add the same noise. "
                    f"Leave the integrators unseeded, and each simulation derives a seed from its "
                    f"own, or give each replica's integrator another one.")
        self._compare(comm.allgather(self._describe(simulation)))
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
        self.pHIndex = int(assignment[comm.rank])
        # A continued run must not replay the random numbers the first part drew.
        self._rng = np.random.default_rng(seed if self._round == 0 else [seed, self._round])
        self.numAttempted = np.array(attempted, dtype=int)
        self.numAccepted = np.array(accepted, dtype=int)
        simulation.pH = self.ladder[self.pHIndex]

    @property
    def pH(self) -> float:
        """This replica's current pH."""
        return self.ladder[self.pHIndex]

    @property
    def exchangeInterval(self) -> int:
        """
        The number of MD steps between two rounds of swaps in :meth:`run`.

        A round is attempted whenever the step count reaches a multiple of it, after the sweep of
        that step, so it has to be a multiple of the simulation's ``titrationInterval``. Given to
        the constructor and assignable between runs, on every replica alike. ``None`` (the default)
        stands for the simulation's ``titrationInterval`` itself, a round of swaps after every
        sweep, and is what reading it returns then.

        Raises
        ------
        TypeError
            On assigning something that is neither a whole number nor ``None``.
        ValueError
            On assigning a number below one.
        """
        if self._exchangeInterval is None:
            return self.simulation.titrationInterval
        return self._exchangeInterval

    @exchangeInterval.setter
    def exchangeInterval(self, value: Optional[int]) -> None:
        self._exchangeInterval = None if value is None else checkedCount(
            value, "exchangeInterval", least=1, of=" of MD steps")

    @staticmethod
    def _checkIntervals(exchangeInterval: int, titrationInterval: int) -> None:
        """Refuse a round of swaps that would fall between two sweeps."""
        if exchangeInterval % titrationInterval:
            raise ValueError(
                f"exchangeInterval ({exchangeInterval}) has to be a multiple of the simulation's "
                f"titrationInterval ({titrationInterval}): a round of swaps follows a sweep.")

    @property
    def acceptance(self) -> np.ndarray:
        """Swap acceptance per neighbour pair (``nan`` where none was attempted)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.numAccepted / self.numAttempted

    def exchange(self) -> bool:
        """
        Attempt one round of neighbour swaps; returns whether this replica's pH changed.

        Collective: every replica must call it at the same point.
        """
        gathered = self.comm.allgather((self.pHIndex, self.simulation.protonation.getTotalProtons()))
        pHIndex = [g[0] for g in gathered]
        protons = [g[1] for g in gathered]
        new_index, outcomes = attemptExchanges(pHIndex, protons, self.ladder, self._round % 2,
                                                self._rng)
        self._round += 1
        for k, accepted in outcomes:
            self.numAttempted[k] += 1
            self.numAccepted[k] += int(accepted)
        if self._log is not None:
            self._write_round(new_index)
        moved = new_index[self.comm.rank] != self.pHIndex
        self.pHIndex = new_index[self.comm.rank]
        if moved:
            self.simulation.pH = self.pH
        return moved

    def run(self, steps: int) -> None:
        """
        Run constant-pH dynamics with pH swaps: ``steps`` MD steps, with a round of swaps whenever
        the step count reaches a multiple of :attr:`exchangeInterval`.

        Between two rounds the replica runs as its simulation does
        (:meth:`~protonica.cphsimulation.CpHSimulation.run`): dynamics, with a titration sweep at
        every multiple of the simulation's ``titrationInterval``. At a step where all three fall
        together the reporters write first, the sweep follows, and the swaps come last, so a
        record holds the pH its dynamics ran at. No round is attempted at the start of a call:
        calls in a row, and a run continued from a checkpoint, keep one cadence.

        Collective: every replica calls it at the same point, with the same ``steps``. Because a
        round falls on a multiple of a replica's own step count, replicas that stood at different
        steps, or ran with different intervals, would come to different numbers of rounds, and the
        ones with more would wait for ever. So the replicas compare first, and every one of them
        refuses the run unless they agree.

        Parameters
        ----------
        steps : int
            The number of MD steps to run.

        Raises
        ------
        ValueError
            On every replica alike: if ``steps``, the simulations' step counts, their
            ``titrationInterval`` or the ``exchangeInterval`` differ between the replicas, if one
            of them is no such number, if ``exchangeInterval`` is no multiple of
            ``titrationInterval``, or if a reporter of one replica raises when it is asked for
            its next report, as Protonica's do when they cannot open their log (the message names
            the replica and its error). Nothing has run then.

        Notes
        -----
        What is found before the run is refused on every replica. An error that one replica
        meets later, in its dynamics, is raised on that replica alone, and under MPI the others
        then wait for it until the job is stopped. Launching the script through ``mpi4py``
        (``mpirun -n N python -m mpi4py script.py``) ends all of them instead.
        """
        simulation = self.simulation
        mine: Tuple[Any, ...]
        try:                                    # said to every replica, not raised on this one alone
            count = checkedCount(steps, "steps", of=" of MD steps")
            titration = checkedCount(simulation.titrationInterval, "titrationInterval", least=1)
            exchange = checkedCount(self.exchangeInterval, "exchangeInterval", least=1)
            self._checkIntervals(exchange, titration)
            # Protonica's reporters open their logs when they are first asked for their next
            # report, and one that cannot (a directory that is not there, a log of another system
            # to continue) raises. Asked here, its refusal reaches every replica. In the run it
            # would stop this one alone, and the others would wait for it at the next round. (A
            # reporter that opens its file only when it writes is not found out by the question.)
            for reporter in getattr(simulation, "reporters", ()):
                reporter.describeNextReport(simulation)
            mine = (None, int(simulation.currentStep), titration, exchange, count)
        except (TypeError, ValueError) as error:
            mine = (str(error), None, None, None, None)
        except Exception as error:              # a file that cannot be opened, a pH not set
            mine = (f"{type(error).__name__}: {error}", None, None, None, None)
        standing = self.comm.allgather(mine)
        refused = [(rank, said[0]) for rank, said in enumerate(standing) if said[0] is not None]
        if refused:
            raise ValueError("The replicas cannot run: "
                             + "; ".join(f"replica {rank}: {reason}" for rank, reason in refused))
        if len(set(standing)) != 1:
            names = ("step counts", "titrationInterval", "exchangeInterval", "steps to run")
            differing = [f"{name} {[said[index + 1] for said in standing]}"
                         for index, name in enumerate(names)
                         if len({said[index + 1] for said in standing}) != 1]
            raise ValueError(
                f"The replicas do not agree on the run (by replica: {'; '.join(differing)}). The "
                f"rounds of swaps fall on multiples of exchangeInterval in each replica's own step "
                f"count, so replicas that differ would come to different numbers of rounds. Restore "
                f"every replica from the same point of the run, and give all of them the same "
                f"intervals and steps.")
        end = simulation.currentStep + count
        while simulation.currentStep < end:
            boundary = (simulation.currentStep // exchange + 1) * exchange
            simulation.run(min(boundary, end) - simulation.currentStep)
            if simulation.currentStep % exchange == 0:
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

    @staticmethod
    def _seedsOf(simulation: Any) -> Tuple[Optional[int], Optional[int]]:
        """The seed a replica's simulation was built with and the random number seed its dynamics
        run from, each ``None`` where there is none to compare: a stand-in without a seed, an
        integrator without one, or OpenMM's 0, a seed drawn afresh for every Context."""
        dynamics = None
        try:
            dynamics = int(simulation.compoundIntegrator.getIntegrator(0).getRandomNumberSeed()) or None
        except Exception:                                # no such integrator, or one that has no seed
            pass
        return getattr(simulation, "seed", None), dynamics

    @staticmethod
    def _describe(simulation: Any) -> Dict[str, Dict[str, Any]]:
        """What a replica samples apart from its pH, each quantity under the name it has in an error. What
        a stand-in does not have is left out, and not compared."""
        described: Dict[str, Dict[str, Any]] = {}
        sites = getattr(simulation, "titrationSites", None)
        if sites is not None:
            from .titration_data import _toggling_names
            of_sites: Dict[str, Any] = {f"site {place}": f"{site.residueName} of residue index {site.residueIndex}"
                                        for place, site in enumerate(sites)}
            # The number that tells a checkpoint of other sites apart: it knows the atoms and the states too.
            of_sites["the atoms and the states of the sites, as a number"] = int(simulation._lambdas.identity())
            described["titration sites"] = of_sites
            for name, ask in (("reference energies (kJ/mol)", simulation.getReferenceEnergy),
                              ("pKa values", simulation.getReferencePKa)):
                values = described[name] = {}
                for site in sites:
                    for proton in sorted(_toggling_names(site)):
                        try:
                            values[f"{site.referenceKey} {proton}"] = ask(site.referenceKey, proton)
                        except KeyError:        # a residue of the user's own that has none yet
                            pass
        if getattr(simulation, "temperature", None) is not None:
            from openmm import unit
            described["temperature"] = {"in K": round(simulation.temperature.value_in_unit(unit.kelvin), 6)}
        if getattr(simulation, "system", None) is not None:
            described["number of particles"] = {"in all": simulation.system.getNumParticles()}
        return described

    def _compare(self, everyone: Sequence[Dict[str, Dict[str, Any]]]) -> None:
        """Refuse replicas that do not sample the same ensemble, on every rank alike."""
        for name in ("titration sites", "temperature", "reference energies (kJ/mol)", "pKa values",
                     "number of particles"):
            having = [(rank, said[name]) for rank, said in enumerate(everyone) if name in said]
            for rank, theirs in having[1:]:
                first, ours = having[0]
                if theirs == ours:
                    continue
                where = next(key for key in [*ours, *theirs] if ours.get(key) != theirs.get(key))
                differ = f"{name}, {where}: {ours.get(where, 'none')} and {theirs.get(where, 'none')}"
                if name != "number of particles":
                    raise ValueError(
                        f"Replicas {first} and {rank} do not sample the same ensemble ({differ}). What is known of a "
                        f"pH is put together from every replica that held it, so they have to share everything but "
                        f"the pH.")
                if self.comm.rank == 0:
                    warnings.warn(
                        f"Replicas {first} and {rank} are not the same system ({differ}). The exchange is right all "
                        f"the same, but the frames of one pH cannot be put into one trajectory. Build the structure "
                        f"on one replica and hand it to the others (comm.bcast).", stacklevel=3)
                break

    def _seedsLine(self) -> str:
        """The comment line of the exchange log that holds each replica's own seed, in the order
        of the replicas, so that a run can be repeated; empty where no replica has one (stand-ins)."""
        if all(own is None for own in self._simulationSeeds):
            return ""
        return ("# seeds of the replicas: "
                + " ".join("-" if own is None else str(own) for own in self._simulationSeeds) + "\n")

    def _open_log(self, resume: bool, overwrite: bool, seed: int
                  ) -> Tuple[List[int], int, List[int], List[int]]:
        """
        Open the exchange log, new or to be continued, and return where the run starts: every
        replica's ladder position, the round, and the swaps attempted and accepted per pair.
        """
        n = len(self.ladder)
        fresh = (list(range(n)), 0, [0] * (n - 1), [0] * (n - 1))
        path = self.exchangeLog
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
                            f"{self._seedsLine()}"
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
                        f"{time:.4f} ps; seed: {seed}\n{self._seedsLine()}")
        self._log.flush()
        return (log.pHIndex[-1].tolist(), int(log.rounds[-1]), attempted.tolist(), accepted.tolist())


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
    pHIndex : numpy.ndarray
        Shape ``(m, n)``: ``pHIndex[i, r]`` is the ladder position of replica ``r`` after that
        round, which it holds until the next one.
    """
    ladder: np.ndarray
    rounds: np.ndarray
    steps: np.ndarray
    times: np.ndarray
    pHIndex: np.ndarray

    def __len__(self) -> int:
        return len(self.rounds)

    @property
    def pH(self) -> np.ndarray:
        """Shape ``(m, n)``: the pH of every replica after each round."""
        return self.ladder[self.pHIndex]

    @property
    def replicaAt(self) -> np.ndarray:
        """Shape ``(m, n)``: ``replicaAt[i, k]`` is the replica at ladder position ``k``."""
        return np.argsort(self.pHIndex, axis=1)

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
            at = self.replicaAt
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

    def roundTrips(self) -> np.ndarray:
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
            position = self.pHIndex[:, r]
            ends = position[(position == 0) | (position == top)]
            trips[r] = np.count_nonzero(np.diff(ends)) // 2
        return trips

    def indexAt(self, step: Any) -> np.ndarray:
        """
        The ladder position of every replica while the run reached a given MD step.

        A round of swaps follows the dynamics that reached its step, so the configuration at the
        very step a round took place at was still sampled at the pH from before it: the answer is
        that of the last round at an earlier step.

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
        return self.pHIndex[np.searchsorted(self.steps, steps, side="left") - 1]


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
    pHIndex = table[:, 2:]
    if np.any(np.sort(pHIndex, axis=1) != np.arange(len(ladder))):
        bad = int(np.flatnonzero(np.any(np.sort(pHIndex, axis=1) != np.arange(len(ladder)), axis=1))[0])
        raise ValueError(f"{path}: in round {int(table[bad, 0])} the replicas are not at each ladder "
                         f"position once.")
    return ExchangeLog(np.array(ladder, dtype=float), table[:, 0], table[:, 1],
                       np.array(times, dtype=float), pHIndex), valid_end


def loadExchangeLog(path: Union[str, "os.PathLike[str]"]) -> ExchangeLog:
    """
    Read the exchange log a :class:`PHReplicaExchange` wrote (its ``exchangeLog=``).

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


def main(argv: Optional[Sequence[str]] = None, prog: str = "python -m protonica.replica_exchange") -> int:
    """``protonica exchanges EXCHANGE_LOG``: swap acceptance and round trips."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Summarize the exchange log of a pH replica-exchange run: the swap acceptance "
                    "of every neighbour pair and how often each replica crossed the ladder.")
    parser.add_argument("log", help="the exchange log (PHReplicaExchange's exchangeLog=)")
    args = parser.parse_args(argv)
    try:
        log = loadExchangeLog(args.log)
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
    trips = log.roundTrips()
    print("\nround trips over the whole ladder, by replica")
    for r, count in enumerate(trips):
        print(f"  replica {r:<4d}{count:6d}")
    print(f"  in all      {int(trips.sum()):6d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
replica_exchange.py: pH replica exchange (pH-REMD) for constant-pH MD.

The method follows Itoh, Damjanovic and Brooks (Proteins 2011) and Swails, York and Roitberg (J.
Chem. Theory Comput. 2014).

Each replica is an ordinary :class:`~protonica.cphsimulation.CpHSimulation` in its own process, at
one pH of a ladder. At regular intervals, the replicas at adjacent pH values try to swap their pH.
The configurations, velocities and protonation states stay with their replica, and only the solution
pH moves. A conformation that titrates at one pH therefore also contributes to the sampling at the
neighboring pH values. The replicas share every term of the Hamiltonian except the pH, so a swap is
accepted with the probability

    P_acc = min{ 1, exp[ ln10 (N_i - N_j) (pH_i - pH_j) ] },

where ``N`` is the total number of titratable protons of a replica. The reference energies and the
pKa terms are the same on both sides and cancel. The neighbor pairs alternate between (0,1)(2,3)...
and (1,2)(3,4)... from one attempt to the next.

The replicas exchange data through a communicator with ``rank``, ``size``, ``allgather`` and
``bcast``. The default is the ``COMM_WORLD`` of ``mpi4py``, which is imported only when it is
needed. In every round, each rank collects the pH index and the proton count of all replicas. All
ranks draw the same random numbers from a seed that rank 0 broadcasts. They therefore reach the same
decisions without further messages.

The protonation log of a replica is written by a :class:`~protonica.reporters.ProtonationReporter`
and contains the pH in every record. After the run, :mod:`protonica.analysis` puts the time series
of each pH together from these logs. If the replicas wrote their trajectories through a
:class:`~protonica.reporters.FrameLogReporter`, :mod:`protonica.demux` sorts them into one
trajectory per pH.

With ``exchangeLog=``, rank 0 also writes the *exchange log*. This is a small text file with one
line per round of swaps. Each line contains the round, the MD step and the time at which it took
place, and the ladder position of every replica after it. The exchange log is the record of the
whole run and not of a single replica. It serves three purposes:

- A continued run (``resume=True``) reads from it which replica was at which pH, which pairs are
  tried next, and the acceptance counts.
- :func:`loadExchangeLog` returns it as an :class:`ExchangeLog`. This object contains the swap
  acceptance of each pair. It also gives the round trips of every replica between the ends of the
  ladder, which show whether the replicas mix.
- :meth:`ExchangeLog.indexAt` returns the ladder position of every replica at any step, and
  therefore its pH. This does not depend on the logs of the replicas.

The command ``protonica exchanges exchange.log`` prints a summary.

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
from time import monotonic as _monotonic
from typing import Any, Callable, Dict, List, Optional, Sequence, TextIO, Tuple, Union

import numpy as np

from ._quantities import checkedCount, checkedPH

LN10 = math.log(10.0)

_LOG_MAGIC = "# Protonica pH replica exchange log"


def exchangeLogProbability(protons_i: int, protons_j: int, pH_i: float, pH_j: float) -> float:
    """
    Return the logarithm of the acceptance ratio for swapping the pH of two replicas.

    Parameters
    ----------
    protons_i, protons_j : int
        The total number of titratable protons of the replicas that are now at ``pH_i`` and
        ``pH_j``.
    pH_i, pH_j : float
        The current pH of the two replicas.

    Returns
    -------
    float
        ``ln10 (N_i - N_j)(pH_i - pH_j)``. The acceptance probability is ``min(1, exp(value))``. The
        value is negative if the swap would leave more protons at the higher pH, which is
        unfavorable in equilibrium.
    """
    return LN10 * (protons_i - protons_j) * (pH_i - pH_j)


def attemptExchanges(pHIndex: Sequence[int], protons: Sequence[int], ladder: Sequence[float],
                      parity: int, rng: np.random.Generator) -> Tuple[List[int], List[Tuple[int, bool]]]:
    """
    Attempt one round of swaps between neighbors on the pH ladder.

    Parameters
    ----------
    pHIndex : sequence of int
        ``pHIndex[r]`` is the ladder position of replica ``r``. The sequence is a permutation of
        ``range(n)``.
    protons : sequence of int
        ``protons[r]`` is the total number of titratable protons of replica ``r``.
    ladder : sequence of float
        The pH values in ascending order.
    parity : int
        With 0, the pairs of ladder positions are (0,1), (2,3) and so on. With 1, they are (1,2),
        (3,4) and so on.
    rng : numpy.random.Generator
        One uniform random number is drawn for each pair whose log acceptance is negative, in ladder
        order. Replicas with the same seed and the same inputs therefore stay in step.

    Returns
    -------
    new_index : list of int
        The ladder position of each replica after the round.
    outcomes : list of (int, bool)
        ``(k, accepted)`` for each pair that was tried, where ``k`` is the lower ladder position.
    """
    n = len(ladder)
    new_index = list(int(k) for k in pHIndex)
    at = {k: r for r, k in enumerate(new_index)}               # the replica at each ladder position
    if sorted(at) != list(range(n)) or len(new_index) != n:
        raise ValueError("pHIndex must assign a different ladder position to each replica.")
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

# A device is given by the platform properties that select it, for example {"DeviceIndex": "0"}. The
# devices of a platform are a list of these. The list is replaced by None if OpenMM does not report
# how many devices there are.
_Devices = Optional[List[Dict[str, str]]]

# A launcher sets these variables to make only some of the GPUs of a node visible to a rank.
_VISIBLE = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


def _gpuPlatforms(precision: str) -> List[Tuple[str, _Devices]]:
    """Return the platforms of this process that run on a GPU, each with its devices. The fastest
    comes first."""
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
        else:                                   # an older OpenMM, where only the setting of the launcher is known
            visible = os.environ.get(_VISIBLE[0])
            devices = None if visible is None else [
                {"DeviceIndex": str(place)} for place, name in enumerate(visible.split(",")) if name.strip()]
        if devices is None or devices:
            found.append((platform.getSpeed(), platform.getName(), devices))
    return [(name, devices) for _speed, name, devices in sorted(found, key=lambda entry: -entry[0])]


def _assignDevices(everyone: Sequence[Tuple[str, str, Union[str, List[Tuple[str, _Devices]]]]]
                   ) -> Tuple[str, List[Dict[str, str]], str]:
    """
    Return the platform of all replicas, the device of each replica, and a text for a warning.

    ``everyone`` contains three values for each replica. The first is the name of its node. The
    second contains the variables with which its launcher made only some of the GPUs visible, and it
    is empty if there are none. The third is the result of :func:`_gpuPlatforms`, or the error that
    occurred. Every replica calculates the result from the same list, so all of them get the same
    answer or raise the same error.
    """
    for rank, (node, _visible, platforms) in enumerate(everyone):
        if isinstance(platforms, str):
            raise RuntimeError(f"Replica {rank} on node {node} could not get the list of GPUs from OpenMM: "
                               f"{platforms}")
    fastest = [platforms[0][0] if platforms else None for _node, _visible, platforms in everyone]
    for rank, name in enumerate(fastest):
        if name != fastest[0]:
            raise RuntimeError(
                f"The replicas would run on different platforms. Replica 0 on node {everyone[0][0]} would use "
                f"{fastest[0] or 'the CPU'}, and replica {rank} on node {everyone[rank][0]} would use "
                f"{name or 'the CPU'}. Platform.getPluginLoadFailures() of OpenMM returns the plugins that could "
                "not be loaded, with the reasons.")
    if fastest[0] is None:
        return "CPU", [{} for _ in everyone], ""
    shown = [(node, visible) for node, visible, _platforms in everyone]
    assigned, shared = [], ""
    for rank, (node, visible, platforms) in enumerate(everyone):
        # Replicas that see the same GPUs take them in turn. A replica that sees only its own GPUs
        # takes the first one.
        beside, place = shown.count(shown[rank]), shown[:rank].count(shown[rank])
        devices = platforms[0][1]
        if devices is None:
            assigned.append({"DeviceIndex": str(place)})
        elif len(devices) == 1:                 # every replica sees its own GPU under the same name, or all share one
            assigned.append(devices[0])
            if beside > 1 and not visible and not shared:
                shared = f"The {beside} replicas on node {node} share a single GPU"
        elif len(devices) >= beside:
            assigned.append(devices[place])
        else:
            raise RuntimeError(
                f"{beside} replicas were started on node {node}, where they have {len(devices)} GPUs. Start one "
                "replica for each GPU (mpirun has an option for the number of processes per node), or choose the "
                "platform of every simulation yourself.")
    return fastest[0], assigned, shared


def replicaPlatform(comm: Optional[Any] = None, precision: str = "mixed") -> Tuple[Any, Dict[str, str]]:
    """
    Return the platform and the platform properties that give this replica a GPU.

    A simulation without a platform uses the first GPU of its node, so all replicas on a node would
    share this GPU. With this function, the replicas on a node take its GPUs in turn::

        platform, properties = replicaPlatform()
        simulation = CpHSimulation(..., platform=platform, platformProperties=properties)

    The call is collective, so every replica has to make it at the same point.

    Parameters
    ----------
    comm : communicator, optional
        The communicator, as for :class:`PHReplicaExchange`. The default is
        ``mpi4py.MPI.COMM_WORLD``.
    precision : str, default="mixed"
        ``"mixed"`` or ``"double"``. OpenMM also has ``"single"``, but the work of a switch is then
        mostly round-off.

    Returns
    -------
    platform : openmm.Platform
        The fastest platform that runs on a GPU, or the CPU platform if no replica has a GPU.
    properties : dict
        The device and the precision, for ``platformProperties=``. The dictionary is empty on the
        CPU.

    Raises
    ------
    RuntimeError
        If a node has more than one GPU but fewer GPUs than replicas. The error is also raised if
        some replicas have a GPU, or another platform, and others do not. Every replica raises the
        same error.
    ValueError
        If ``precision`` is not a precision of OpenMM.

    Warns
    -----
    UserWarning
        On replica 0, if there is no GPU or if several replicas share the only GPU of a node.

    Notes
    -----
    Some launchers already give each process its own GPUs. Slurm does this with ``--gpus-per-task``,
    through ``CUDA_VISIBLE_DEVICES``. A replica then takes the first GPU that it sees.
    """
    from openmm import Platform
    if precision not in ("single", "mixed", "double"):
        raise ValueError(f"precision must be 'single', 'mixed' or 'double', not {precision!r}.")
    if comm is None:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    try:                                        # an error is sent to every replica and not raised on this one alone
        platforms: Union[str, List[Tuple[str, _Devices]]] = _gpuPlatforms(precision)
    except Exception as error:
        platforms = f"{type(error).__name__}: {error}"
    visible = " ".join(f"{name}={os.environ[name]}" for name in _VISIBLE if name in os.environ)
    everyone = comm.allgather((socket.gethostname(), visible, platforms))
    name, assigned, remark = _assignDevices(everyone)
    if name == "CPU":
        if comm.rank == 0:
            failures = Platform.getPluginLoadFailures()
            warnings.warn("OpenMM finds no GPU, so the replicas run on the CPU. The results are correct, but the "
                          "CPU is far too slow for a protein." + (f" ({failures[0]})" if failures else ""), stacklevel=2)
        return Platform.getPlatformByName("CPU"), {}
    if remark and comm.rank == 0:
        warnings.warn(f"{remark}, so each of them only runs at a fraction of its speed. If this is not intended, "
                      "start one replica per GPU.", stacklevel=2)
    return Platform.getPlatformByName(name), {"Precision": precision, **assigned[comm.rank]}


# ============================================================
# The replica exchange
# ============================================================

class PHReplicaExchange:
    """
    Run one replica of a pH replica exchange.

    Parameters
    ----------
    simulation : CpHSimulation
        The replica of this process. It is built and equilibrated in the same way as for an ordinary
        constant-pH run.
    ladder : sequence of float
        The pH values, one per replica. They are sorted in ascending order, and replica ``r`` starts
        at the ``r``-th value.
    comm : communicator, optional
        An object with ``rank``, ``size``, ``allgather`` and ``bcast``. The default is
        ``mpi4py.MPI.COMM_WORLD``. ``size`` must be equal to the length of the ladder.
    seed : int, optional
        The seed of the random numbers for the swaps, which all replicas share. The seed of rank 0
        is broadcast, or a new one if none is given. It affects only the swaps. The other random
        numbers of a replica come from the seed of its own simulation, ``CpHSimulation(...,
        seed=)``. This seed must be different for every replica.
    exchangeInterval : int, optional
        The number of MD steps between two rounds of swaps in :meth:`run`
        (:attr:`exchangeInterval`). It must be a multiple of the ``titrationInterval`` of the
        simulation. By default it is equal to this interval, so there is a round of swaps after
        every sweep.
    exchangeLog : str or path-like, optional
        The file into which rank 0 writes the exchange log. The log has one line per round of swaps,
        with the ladder position of every replica after it (see :func:`loadExchangeLog`). With
        ``None``, no log is written.
    resume : bool, default=False
        Continue the run that is recorded in ``exchangeLog``. Every replica starts at its ladder
        position from the last round of the log, and not at the ``r``-th position. The numbers of
        the rounds continue as well, so the alternation of the pairs is kept. The acceptance counts
        are carried over, and new rounds are appended to the log.

        Only the pH of each replica is restored in this way. The caller must restore the
        coordinates, velocities and protonation states of each replica on ``simulation``. They must
        come from the same step of the run for all replicas, because :meth:`run` refuses replicas
        with different step counts.

        If a job was killed some time after it last saved its files, the log contains rounds that
        are later than the step of these files. The run is then continued from the last round at or
        before this step, and the later rounds are made again. A warning names the round from which
        the run continues. If the replicas were restored without their step counter, they are at a
        step before the first round of the log. They then continue from its last round, with a
        warning.
    overwrite : bool, default=False
        Replace an existing ``exchangeLog`` instead of refusing to start.

    Attributes
    ----------
    pHIndex : int
        The current ladder position of this replica.
    numAttempted, numAccepted : numpy.ndarray
        The numbers of attempted and accepted swaps for each neighbor pair ``(k, k+1)``. They are
        identical on every rank.
    exchangeLog : str or None
        The path of the exchange log.

    Raises
    ------
    FileExistsError
        If ``exchangeLog`` exists and neither ``resume`` nor ``overwrite`` is set.
    FileNotFoundError
        If ``resume`` is set and ``exchangeLog`` does not exist.
    TypeError
        If a value of the ladder is not a number, or if ``exchangeInterval`` is not a whole number.
    ValueError
        In these cases:

        * The ladder does not match the number of replicas or, with ``resume``, the ladder of the
          log.
        * ``exchangeInterval`` is less than one.
        * Two replicas were built with the same seed, or their dynamics use the same seed.
        * Two replicas do not sample the same ensemble.

    Warns
    -----
    UserWarning
        On replica 0, if the replicas do not have the same number of particles. The exchange is
        still correct, but the frames of one pH then come from different systems and cannot be put
        into one trajectory.

    Notes
    -----
    The results for one pH are collected from every replica that had this pH. The replicas must
    therefore be the same in everything except the pH. This includes the titration sites, the
    temperature, and the reference energies and pKa values with which their moves are decided. All
    of these are compared here, and every replica refuses the run if two replicas differ. The
    temperature is compared again at every round of swaps, because a script may change it on the
    integrator.

    If each replica solvates a structure by itself, the ions are placed at random, and the number of
    water molecules may differ as well. Let one replica build the structure and send it to the
    others with ``modeller = comm.bcast(modeller, root=0)``.

    The exchange log is opened by rank 0. If this fails, the error is raised on every rank. A run
    that cannot start therefore stops, and no rank waits for one that has already ended.

    Two replicas with the same seed would have the same thermostat noise and decide their moves with
    the same random numbers. The method assumes that the replicas are independent, and these would
    not be. Every rank therefore refuses them. This applies to the seed of a simulation and to a
    seed that was set on its integrator. A simulation without a seed draws its own, so the usual
    script does not have to do anything. If a script sets the seeds, it must give each replica a
    different one (``seed=base + comm.rank``). The seeds of the simulations are written into the
    exchange log.
    """

    def __init__(self, simulation: Any, ladder: Sequence[float], comm: Optional[Any] = None,
                 seed: Optional[int] = None, *,
                 exchangeInterval: Optional[int] = None,
                 exchangeLog: Optional[Union[str, "os.PathLike[str]"]] = None,
                 resume: bool = False, overwrite: bool = False) -> None:
        if comm is None:
            from mpi4py import MPI          # imported only here, because importing mpi4py initializes MPI
            comm = MPI.COMM_WORLD
        self.comm = comm
        # The ladder is checked in the same way as the pH of a simulation, and before the first
        # collective call. Otherwise a value that is not a number would stop only the rank to which
        # it is assigned, and the other ranks would wait for it.
        ladder = list(ladder)               # read only once, because a ladder can also be a generator or a map()
        if any(p is None for p in ladder):
            raise TypeError("The pH ladder contains None. Give a number for every replica.")
        self.ladder = sorted(checkedPH(p) for p in ladder)
        if len(self.ladder) != comm.size:
            raise ValueError(f"There are {len(self.ladder)} pH values for {comm.size} replicas. Give one value "
                             "for each replica.")
        if len(set(self.ladder)) != len(self.ladder):
            raise ValueError("The pH ladder has repeated values.")
        if resume and exchangeLog is None:
            raise ValueError("resume=True needs exchangeLog=, the exchange log of the run to continue.")
        if resume and overwrite:
            raise ValueError("resume=True appends to the exchange log, and overwrite=True replaces it. Set only "
                             "one of them.")
        self.simulation = simulation
        # Like the ladder, this is checked where every rank has the same value, so all of them
        # refuse it together. The method run() later checks on all replicas at once whether it is a
        # multiple of their titrationInterval.
        self.exchangeInterval = exchangeInterval
        self.exchangeLog = None if exchangeLog is None else os.fspath(exchangeLog)
        self._log: Optional[TextIO] = None
        self._closed = False
        self._continued = ""                # lines that a continued log gets before its next round
        # Every rank gets the seeds of all replicas, so all ranks refuse the same seeds.
        gathered = comm.allgather(self._seedsOf(simulation))
        self._simulationSeeds = [own for own, _dynamics in gathered]
        for rank, own in enumerate(self._simulationSeeds):
            if own is not None and own in self._simulationSeeds[:rank]:
                raise ValueError(
                    f"Replicas {self._simulationSeeds.index(own)} and {rank} have the same seed ({own}), so they "
                    "would use the same random numbers for the thermostat and for the Monte Carlo decisions. "
                    "Give each replica its own seed, for example seed=base + comm.rank. Without a seed, each "
                    "replica draws one.")
        # The seeds of the integrators are checked in the same way. A seed that was set on an
        # integrator does not appear in the seed of its simulation. In rare cases, two different
        # seeds of simulations can also lead to the same seed for the dynamics.
        dynamics = [theirs for _own, theirs in gathered]
        for rank, theirs in enumerate(dynamics):
            if theirs is not None and theirs in dynamics[:rank]:
                raise ValueError(
                    f"The integrators of replicas {dynamics.index(theirs)} and {rank} have the same random number "
                    f"seed ({theirs}), so their thermostats would add the same noise. If you do not set the seed "
                    "of the integrators, each simulation derives one from its own seed. You can also give each "
                    "integrator a different seed.")
        self._compare(comm.allgather(self._describe(simulation)))
        seed = comm.bcast(seed if seed is not None else int(np.random.SeedSequence().entropy % 2**63),
                          root=0)
        seed = checkedCount(seed, "seed")                      # checked before an existing log can be replaced

        # Rank 0 opens the log. With resume=True, it also reads from the log where the run
        # continues. Every rank gets the result.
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
        # A continued run must not repeat the random numbers of its first part.
        self._rng = np.random.default_rng(seed if self._round == 0 else [seed, self._round])
        self.numAttempted = np.array(attempted, dtype=int)
        self.numAccepted = np.array(accepted, dtype=int)
        simulation.pH = self.ladder[self.pHIndex]

    @property
    def pH(self) -> float:
        """The current pH of this replica."""
        return self.ladder[self.pHIndex]

    @property
    def exchangeInterval(self) -> int:
        """
        The number of MD steps between two rounds of swaps in :meth:`run`.

        A round of swaps is made whenever the step count reaches a multiple of this number, after
        the sweep of that step. The number must therefore be a multiple of the ``titrationInterval``
        of the simulation. It is given to the constructor and can be changed between two runs, in
        the same way on every replica. ``None`` (the default) stands for the ``titrationInterval``
        of the simulation, with a round of swaps after every sweep. Reading the property then
        returns this interval.

        Raises
        ------
        TypeError
            If the assigned value is neither a whole number nor ``None``.
        ValueError
            If the assigned number is less than one.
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
        """Check that no round of swaps falls between two sweeps."""
        if exchangeInterval % titrationInterval:
            raise ValueError(
                f"exchangeInterval ({exchangeInterval}) must be a multiple of the titrationInterval of the "
                f"simulation ({titrationInterval}), because the swaps follow a sweep.")

    @property
    def acceptance(self) -> np.ndarray:
        """The swap acceptance of each neighbor pair. It is ``nan`` for a pair that was not tried."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.numAccepted / self.numAttempted

    def _refuseClosedLog(self) -> None:
        if self.exchangeLog is not None:
            raise ValueError(f"The exchange log '{self.exchangeLog}' was closed, so it would not contain another "
                             "round. To continue, create a new PHReplicaExchange with resume=True.")

    def exchange(self) -> bool:
        """
        Attempt one round of swaps between neighbors, and return whether the pH of this replica
        changed.

        The call is collective, so every replica has to make it at the same point.

        Raises
        ------
        ValueError
            If the replicas do not have the same temperature. It was the same when they were first
            compared, but a script may have changed it since then
            (``simulation.integrator.setTemperature()``). The error is also raised if the exchange
            log has been closed (:meth:`close`), because the round would be missing in it. Every
            replica raises the same error.
        """
        gathered = self.comm.allgather((self.pHIndex, self.simulation.protonation.getTotalProtons(),
                                        self._kelvin(self.simulation), self._closed))
        self._checkTemperatures([g[2] for g in gathered])
        if any(g[3] for g in gathered):
            self._refuseClosedLog()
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
        Run constant-pH dynamics with pH swaps.

        The run takes ``steps`` MD steps. A round of swaps is made whenever the step count reaches a
        multiple of :attr:`exchangeInterval`.

        Between two rounds, a replica runs in the same way as its simulation does without an
        exchange (:meth:`~protonica.cphsimulation.CpHSimulation.run`). There is a titration sweep at
        every multiple of the ``titrationInterval`` of the simulation. If a report, a sweep and a
        round of swaps fall on the same step, the reporters write first, the sweep follows, and the
        swaps come last. A record therefore contains the pH at which its dynamics were run. There is
        no round of swaps at the start of a call. The rounds stay regular if a run is split over
        several calls or continued from a checkpoint.

        The call is collective. Every replica has to make it at the same point, with the same
        ``steps``. A round takes place when the step count of the replica itself reaches a multiple
        of the interval. Replicas with different step counts or different intervals would come to
        different numbers of rounds, and those with more rounds would wait forever. The replicas
        therefore compare these values first, and all of them refuse the run if the values do not
        agree.

        Parameters
        ----------
        steps : int
            The number of MD steps to run.

        Raises
        ------
        ValueError
            In these cases, before anything has run and with the same error on every replica:

            * ``steps``, the step counts of the simulations, their ``titrationInterval`` or the
              ``exchangeInterval`` are different on the replicas, or one of them is not a valid
              number.
            * ``exchangeInterval`` is not a multiple of ``titrationInterval``.
            * The replicas do not have the same temperature.
            * A reporter of one replica raises an error when it is asked for its next report. The
              reporters of Protonica do this if they cannot open their log. The message names the
              replica and its error.

        Notes
        -----
        A problem that is found before the run raises an error on every replica. An error that one
        replica meets later is raised on this replica alone. It can occur in the dynamics, or when a
        log can no longer be written because the disk is full. Under MPI, the other replicas then
        wait for this one until the job is stopped. If the script is started through ``mpi4py``
        (``mpirun -n N python -m mpi4py script.py``), all of them end instead.
        """
        def ask() -> Tuple[Dict[str, int], int]:
            count = checkedCount(steps, "steps", of=" of MD steps")
            return {"steps to run": count}, count

        count = self._agree(ask)[self.comm.rank]
        simulation, exchange = self.simulation, self.exchangeInterval
        end = simulation.currentStep + count
        while simulation.currentStep < end:
            boundary = (simulation.currentStep // exchange + 1) * exchange
            simulation.run(min(boundary, end) - simulation.currentStep)
            if simulation.currentStep % exchange == 0:
                self.exchange()

    def runForClockTime(self, time: Any,
                        checkpointFile: Optional[Union[str, "os.PathLike[str]"]] = None,
                        stateFile: Optional[Union[str, "os.PathLike[str]"]] = None,
                        checkpointInterval: Any = None) -> None:
        """
        Run constant-pH dynamics with pH swaps for a given wall-clock time.

        The method takes the same arguments as the one of the simulation
        (:meth:`~protonica.cphsimulation.CpHSimulation.runForClockTime`), and it works like
        :meth:`run`. The dynamics and their sweeps run to the next multiple of
        :attr:`exchangeInterval`, and the round of swaps of that step follows. Such blocks are
        repeated until ``time`` has passed. This is useful for a job with a wall-time limit. The run
        goes as far as the limit allows and leaves the files of every replica, from which the next
        job can continue.

        Only the clock of replica 0 is used. It starts when replica 0 calls the method, and it is
        read after each round. Replica 0 then tells the others whether to continue. If every replica
        used its own clock, they would not all stop after the same round. A replica that made one
        more round would then wait for the others forever.

        The run can exceed ``time`` by one block with its round of swaps, and by the writing of the
        files. The files are written once at the end, and once more if a ``checkpointInterval`` was
        over shortly before it. Leave this much of the time limit of the job free.

        The call is collective, so every replica has to make it at the same point. If one of them
        finds an error before the run, the error is raised on all of them.

        Parameters
        ----------
        time : openmm.unit.Quantity or float
            The wall-clock time to run. A number without a unit is in hours, as in OpenMM. Only the
            value of replica 0 is used. A script can therefore pass the time that is left of its
            job, although every replica calculates a slightly different value.
        checkpointFile : str or path-like, optional
            The file for the checkpoint of this replica. It is written with ``saveCheckpoint()`` at
            the end of the run, and also after every ``checkpointInterval`` if one is given. Every
            replica needs its own file, for example ``f"replica_{comm.rank}.chk"``.
        stateFile : str or path-like, optional
            The file for the state of this replica. It is written with ``saveState()`` at the same
            times. A state can also be read by another version of OpenMM and on another kind of
            machine.
        checkpointInterval : openmm.unit.Quantity or float, optional
            The wall-clock time between two writes of the files during the run. A number without a
            unit is in hours, and only the value of replica 0 is used. The files are written after a
            round of swaps, so there is at least one block between two writes.

        Raises
        ------
        ValueError
            In these cases, before anything has run and with the same error on every replica:

            * :meth:`run` would refuse the run.
            * ``time`` is not a time or is negative, or ``checkpointInterval`` is not positive.
            * A file cannot be written at its path, or an open file is given instead of a name.
            * Some replicas name a file and others do not.
            * Two files of the replicas would be written to the same place.
        OSError
            If one of the replicas cannot write its files, for example because the disk is full. The
            error is the same on every replica. The previous files are then still there, on all
            replicas.

        Notes
        -----
        The files on disk belong together. They are from the same step, after the round of swaps
        that the exchange log contains for this step. This has to be true even if the disk is full
        or the job is killed. Every replica therefore writes ``<file>.new`` first, and the new files
        replace the old ones when all of them are complete. A job that is killed while it writes
        leaves a ``<file>.new``, which the next job overwrites.

        There is one exception. A job can be killed at the very moment when the new files replace
        the old ones. The replicas then have files from two different steps, and the next run is
        refused. Only in this case are the files that are still called ``<file>.new`` complete.
        Rename them, and the files belong together again.

        The next job loads the files and continues the exchange log::

            simulation.loadCheckpoint(f"replica_{comm.rank}.chk")
            remd = PHReplicaExchange(simulation, ladder, exchangeLog="exchange.log",
                                     resume=True)

        If ``time`` is zero, nothing runs and the files are not written.
        """
        from .cphsimulation import _checkedClockTime, _directoryEntry     # imported only here, because it needs OpenMM
        began = _monotonic() if self.comm.rank == 0 else 0.0              # read before waiting for the other replicas

        def ask() -> Tuple[Dict[str, int], Any]:
            seconds, every, *files = _checkedClockTime(time, checkpointFile, stateFile, checkpointInterval)
            for argument, file in zip(("checkpointFile", "stateFile"), files):
                if not (file is None or isinstance(file, str)):
                    raise TypeError(f"{argument} must be a file name, not an open file ({file!r}). The data is "
                                    "first written to '<file>.new', which is renamed when the files of all "
                                    "replicas are complete.")
                if file is not None and os.path.exists(f"{file}.new") and (
                        os.path.isdir(f"{file}.new") or not os.access(f"{file}.new", os.W_OK)):
                    raise PermissionError(f"{argument} is first written to '{file}.new', but this already exists "
                                          "and is not writable. Remove it.")
            return {}, (seconds, every, files, [file and _directoryEntry(file) for file in files])

        told = self._agree(ask)
        self._checkFiles([places for _seconds, _every, _files, places in told])
        seconds, every = told[0][:2]
        files = told[self.comm.rank][2]
        simulation, exchange = self.simulation, self.exchangeInterval
        goOn, unsaved, nextSave = seconds > 0.0, False, every
        while goOn:
            simulation.run((simulation.currentStep // exchange + 1) * exchange - simulation.currentStep)
            self.exchange()
            unsaved, decision = True, None
            if self.comm.rank == 0:
                passed = _monotonic() - began                  # read once for each block, after its round
                due = nextSave is not None and passed >= nextSave
                if due:
                    nextSave = passed + every
                decision = (due, passed < seconds)
            due, goOn = self.comm.bcast(decision, root=0)
            if due:
                self._saveTogether(*files)
                unsaved = False
        # Write the files at the end, unless this has just been done.
        if unsaved:
            self._saveTogether(*files)

    def _agree(self, ask: Callable[[], Tuple[Dict[str, int], Any]]) -> List[Any]:
        """
        Compare the replicas before a run, so that either all of them run or all of them refuse.

        ``ask`` checks the arguments of the run on this replica and returns two objects. The first
        contains the values that must be the same on all replicas, in addition to the step counts
        and the intervals. Each value has the name that is used in the error message. The second
        object is what this replica sends to the others. If ``ask`` raises an error, it is passed on
        to every replica. An error that is raised only here would stop this replica alone.

        Returns what each replica sent, in the order of the ranks.
        """
        simulation = self.simulation
        mine: Tuple[Optional[str], Dict[str, int], Any, Optional[float]]
        try:
            if self._closed:
                self._refuseClosedLog()
            same, tells = ask()
            titration = checkedCount(simulation.titrationInterval, "titrationInterval", least=1)
            exchange = checkedCount(self.exchangeInterval, "exchangeInterval", least=1)
            self._checkIntervals(exchange, titration)
            # The reporters of Protonica open their logs when they are first asked for their next
            # report. They raise an error if this fails, for example because a directory does not
            # exist or because the log to be continued belongs to another system. If they are asked
            # here, the error reaches every replica. During the run it would stop only this replica,
            # and the others would wait for it at the next round. A reporter that opens its file
            # only when it writes is not covered by this check.
            for reporter in getattr(simulation, "reporters", ()):
                reporter.describeNextReport(simulation)
            mine = (None, {"step counts": int(simulation.currentStep), "titrationInterval": titration,
                           "exchangeInterval": exchange, **same}, tells, self._kelvin(simulation))
        except (TypeError, ValueError) as error:
            mine = (str(error), {}, None, None)
        except Exception as error:              # for example a file that cannot be opened, or a pH that is not set
            mine = (f"{type(error).__name__}: {error}", {}, None, None)
        everyone = self.comm.allgather(mine)
        refused = [(rank, told[0]) for rank, told in enumerate(everyone) if told[0] is not None]
        if refused:
            raise ValueError("The replicas cannot run. "
                             + " ".join(f"Replica {rank}: {reason.rstrip('.')}." for rank, reason in refused))
        differing = []
        for name in dict.fromkeys(name for told in everyone for name in told[1]):
            values = [told[1].get(name) for told in everyone]
            if len(set(values)) != 1:
                differing.append(f"{name} {values}")
        if differing:
            raise ValueError(
                f"The replicas do not have the same settings (by replica: {', '.join(differing)}). The swaps take "
                "place at multiples of exchangeInterval in the step count of each replica, so these replicas "
                "would make different numbers of rounds. Restore every replica from the same point of the run, "
                "and give all of them the same intervals and the same number of steps.")
        # The hybrid engine refuses a temperature other than its own at its next sweep. If only one
        # replica was heated, it would raise this error alone, while the others wait for it at the
        # round of swaps.
        self._checkTemperatures([told[3] for told in everyone])
        return [told[2] for told in everyone]

    @staticmethod
    def _checkTemperatures(kelvin: Sequence[Optional[float]]) -> None:
        """Check that all replicas have the same temperature. ``kelvin`` contains the temperature of
        each replica, so the error is the same on every rank."""
        for rank, theirs in enumerate(kelvin):
            if theirs != kelvin[0]:
                raise ValueError(
                    f"Replicas 0 and {rank} are at different temperatures ({kelvin[0]} and {theirs} K). The "
                    "acceptance of a swap is only correct if all replicas have the same temperature. Set the "
                    "same temperature on every replica before the next round.")

    @staticmethod
    def _checkFiles(places: Sequence[Sequence[Optional[str]]]) -> None:
        """Check that the files from which the run is continued form a complete set.

        ``places`` contains the paths of the checkpoint and of the state for every replica, with
        ``None`` for a file that it does not write. The error is the same on every rank."""
        arguments = ("checkpointFile", "stateFile")
        for argument, those in zip(arguments, zip(*places)):
            without = [str(rank) for rank, place in enumerate(those) if place is None]
            if 0 < len(without) < len(those):
                raise ValueError(f"{argument} is set on some replicas but not on others (not on replica "
                                 f"{', '.join(without)}). A run can only be continued with the files of all "
                                 "replicas.")
        taken: Dict[str, str] = {}
        for rank, those in enumerate(places):
            for argument, place in zip(arguments, those):
                for written in () if place is None else (place, f"{place}.new"):
                    this = f"the {argument} of replica {rank}"
                    if written in taken:
                        raise ValueError(f"{taken[written]} and {this} would both be written to '{written}'. A "
                                         "file is first written as '<file>.new' and then renamed. Give every "
                                         'replica its own files, for example f"replica_{comm.rank}.chk".')
                    taken[written] = this

    def _saveTogether(self, checkpointFile: Optional[str], stateFile: Optional[str]) -> None:
        """
        Write the files from which every replica continues.

        The files on disk must always be from the same step. Each replica therefore writes its new
        files next to the existing ones. They replace the old ones only when all of them are
        complete. If one replica cannot write, the previous files are kept on all replicas. The call
        is collective, and an error on one replica is raised on all of them.
        """
        if checkpointFile is None and stateFile is None:
            return                              # the same on every replica, as checked by _checkFiles()
        new = []
        problem = None
        try:
            if self._log is not None:
                os.fsync(self._log.fileno())    # the log must contain the round to which these files belong
            for file, save, mode, encoding in ((checkpointFile, self.simulation.saveCheckpoint, "wb", None),
                                               (stateFile, self.simulation.saveState, "w", "utf-8")):
                if file is not None:
                    new.append(file)
                    with open(f"{file}.new", mode, encoding=encoding) as handle:
                        save(handle)
                        handle.flush()
                        os.fsync(handle.fileno())
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
        try:
            self._raiseTogether(problem, "The files for the continuation could not be written",
                                "The files of the previous save are unchanged.")
        except OSError:
            for file in new:                    # an incomplete set is of no use and takes up space
                try:
                    os.remove(f"{file}.new")
                except OSError:
                    pass
            raise
        try:
            for file in new:
                os.replace(f"{file}.new", file)
        except OSError as error:
            problem = f"{type(error).__name__}: {error}"
        self._raiseTogether(problem, "Not all files for the continuation could be renamed",
                            "A file that was not renamed still has the name '<file>.new'. Rename it to continue "
                            "from these files.")

    def _raiseTogether(self, problem: Optional[str], what: str, then: str) -> None:
        """Raise the error of one replica on all of them. ``problem`` is None on a replica without
        an error."""
        problems = [f"replica {rank}: {theirs}" for rank, theirs in enumerate(self.comm.allgather(problem))
                    if theirs is not None]
        if problems:
            raise OSError(f"{what} ({', '.join(problems)}). {then}")

    def close(self) -> None:
        """Close the exchange log after the last round.

        Every line is written to the disk at once, so this only releases the file. Another round of
        swaps is then refused."""
        self._closed = True
        if self._log is not None:
            self._log.close()
            self._log = None

    # ---- the exchange log (rank 0) ----

    def _clock(self) -> Tuple[int, float]:
        """Return the MD step and the time (ps) of this replica."""
        from openmm import unit
        time = self.simulation.context.getState().getTime()
        return int(self.simulation.currentStep), float(time.value_in_unit(unit.picosecond))

    def _write_round(self, assignment: Sequence[int]) -> None:
        """Write one line with the round, its step and time, and the ladder position of every
        replica after it."""
        self._log.write(self._continued + self._roundLine(self._round, *self._clock(), assignment))
        self._log.flush()
        self._continued = ""

    @staticmethod
    def _roundLine(round_: int, step: int, time: float, assignment: Sequence[int]) -> str:
        """Return the line of the exchange log for one round."""
        return f"{int(round_)} {int(step)} {time:.4f} {' '.join(str(int(k)) for k in assignment)}\n"

    @staticmethod
    def _seedsOf(simulation: Any) -> Tuple[Optional[int], Optional[int]]:
        """Return the seed with which the simulation of a replica was built, and the random number
        seed of its dynamics.

        Each of them is ``None`` if there is nothing to compare. This applies to a stand-in
        simulation without a seed, to an integrator without one, and to the value 0, for which
        OpenMM draws a new seed in every Context."""
        dynamics = None
        try:
            dynamics = int(simulation.compoundIntegrator.getIntegrator(0).getRandomNumberSeed()) or None
        except Exception:                                # no such integrator, or one without a seed
            pass
        return getattr(simulation, "seed", None), dynamics

    @staticmethod
    def _kelvin(simulation: Any) -> Optional[float]:
        """Return the temperature of a replica in K, or ``None`` for a stand-in simulation without a
        temperature.

        The value is rounded, because the last digits of a calculated temperature can be wrong."""
        kelvin = getattr(simulation, "temperature", None)
        return None if kelvin is None else round(kelvin, 6)

    @staticmethod
    def _describe(simulation: Any) -> Dict[str, Dict[str, Any]]:
        """Return the quantities that define what a replica samples, apart from its pH.

        Each quantity has the name that is used in the error message. If a stand-in simulation does
        not have a quantity, it is left out and not compared."""
        described: Dict[str, Dict[str, Any]] = {}
        sites = getattr(simulation, "titrationSites", None)
        if sites is not None:
            from .titration_data import _toggling_names
            of_sites: Dict[str, Any] = {f"site {place}": f"{site.residueName} of residue index {site.residueIndex}"
                                        for place, site in enumerate(sites)}
            # This number is also used to recognize a checkpoint of other sites. It depends on the
            # atoms and the states of the sites as well.
            of_sites["the atoms and the states of the sites, as a number"] = int(simulation._lambdas.identity())
            described["titration sites"] = of_sites
            for name, ask in (("reference energies (kJ/mol)", simulation.getReferenceEnergy),
                              ("pKa values", simulation.getReferencePKa)):
                values = described[name] = {}
                for site in sites:
                    for proton in sorted(_toggling_names(site)):
                        try:
                            values[f"{site.referenceKey} {proton}"] = ask(site.referenceKey, proton)
                        except KeyError:        # a residue of the user that does not have a value yet
                            pass
        kelvin = PHReplicaExchange._kelvin(simulation)
        if kelvin is not None:
            described["temperature"] = {"in K": kelvin}
        if getattr(simulation, "system", None) is not None:
            described["number of particles"] = {"in all": simulation.system.getNumParticles()}
        return described

    def _compare(self, everyone: Sequence[Dict[str, Dict[str, Any]]]) -> None:
        """Check that all replicas sample the same ensemble. If they do not, every rank raises the
        same error."""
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
                        f"Replicas {first} and {rank} do not sample the same ensemble ({differ}). The results at "
                        "a pH combine the data of all replicas that were at this pH, so the replicas may only "
                        "differ in the pH.")
                if self.comm.rank == 0:
                    warnings.warn(
                        f"Replicas {first} and {rank} do not have the same system ({differ}). The exchange is "
                        "still correct, but the frames of one pH cannot be combined into one trajectory. Build "
                        "the structure on one replica and send it to the others (comm.bcast).", stacklevel=3)
                break

    def _seedsLine(self) -> str:
        """Return the comment line of the exchange log that contains the seeds of the replicas, in
        their order.

        With these seeds a run can be repeated. The line is empty if no replica has a seed, as with
        stand-in simulations."""
        if all(own is None for own in self._simulationSeeds):
            return ""
        return ("# seeds of the replicas: "
                + " ".join("-" if own is None else str(own) for own in self._simulationSeeds) + "\n")

    def _open_log(self, resume: bool, overwrite: bool, seed: int
                  ) -> Tuple[List[int], int, List[int], List[int]]:
        """
        Open a new exchange log, or an existing one to continue it, and return where the run starts.

        The result consists of the ladder position of every replica, the round, and the numbers of
        attempted and accepted swaps for each pair.
        """
        n = len(self.ladder)
        fresh = (list(range(n)), 0, [0] * (n - 1), [0] * (n - 1))
        path = self.exchangeLog
        if path is None:
            return fresh
        if not resume:
            if os.path.exists(path) and not overwrite:
                raise FileExistsError(
                    f"{path} already exists. Pass resume=True to continue its run, or overwrite=True to replace "
                    "it.")
            self._log = open(path, "w", encoding="utf-8")
            self._log.write(f"{_LOG_MAGIC}, version 1\n"
                            f"# ladder: {' '.join(repr(pH) for pH in self.ladder)}\n"
                            f"# seed: {seed}\n"
                            f"{self._seedsLine()}"
                            f"# round, MD step, time (ps), then the ladder position of each replica "
                            f"(0 to {n - 1}) after the round (round 0 is the start)\n")
            self._round = 0
            self._write_round(fresh[0])
            return fresh

        log, valid_end = _read_exchange_log(path)
        if not np.array_equal(log.ladder, self.ladder):
            raise ValueError(f"{path} belongs to a run on the pH ladder "
                             f"{', '.join(f'{pH:g}' for pH in log.ladder)}, not on "
                             f"{', '.join(f'{pH:g}' for pH in self.ladder)}.")
        if len(log) == 0:
            raise ValueError(f"{path} contains no round from which a run could continue.")
        attempted, accepted = log.attempts()
        with open(path, "r+b") as handle:           # remove an incomplete last line from a run that was killed
            handle.truncate(valid_end)
        step, time = self._clock()
        row, again = len(log) - 1, ""
        if step < int(log.steps[row]):
            # The log contains rounds that are later than the files of the replicas. It shows where
            # each replica was at the step of the files. This is its position after the last round
            # at or before the step, or its position at the start. Step 0 gives no information,
            # because a simulation that was restored from its coordinates without the step counter
            # is also at step 0.
            ends = (f"{path} ends with round {int(log.rounds[row])} at MD step {int(log.steps[row])}, but this "
                    f"run starts at the earlier step {step}. ")
            before = np.flatnonzero(log.steps <= step) if step > 0 else ()
            if len(before):
                row = int(before[-1])
                again = self._roundLine(log.rounds[row], log.steps[row], log.times[row], log.pHIndex[row])
                more = int(log.rounds[-1] - log.rounds[row])
                place = f"round {int(log.rounds[row])}" if log.rounds[row] else "the start of the run"
                message = (
                    f"{ends}The replicas continue from {place} (MD step {int(log.steps[row])}) with the pH values "
                    f"that they had at that point, and the {'round' if more == 1 else f'{more} rounds'} after it "
                    f"{'is' if more == 1 else 'are'} repeated. Let the replicas write new files, because those of "
                    f"the previous run already contain steps after {step}. If the replicas are in fact at the end "
                    "of that run and only their step counters are wrong, set simulation.currentStep before you "
                    "create the PHReplicaExchange.")
            else:
                message = (
                    f"{ends}The replicas continue with the pH values of that round, but the steps from {step} on "
                    "are used a second time. Files that are continued will contain these steps twice, so a step "
                    "no longer identifies a round. To avoid this, restore every replica from the point where it "
                    "stopped (an OpenMM state or checkpoint contains the step counter).")
            warnings.warn(message, stacklevel=3)
        elif step - int(log.steps[row]) >= max([self.exchangeInterval, *np.diff(log.steps).tolist()]):
            # A run that reached this step has made another round. A run that stopped between two
            # rounds has not reached the step of the next one.
            warnings.warn(
                f"{path} ends with round {int(log.rounds[row])} at MD step {int(log.steps[row])}, but this run "
                f"starts at step {step}, after the time of the next round. The replicas continue with the pH "
                f"values of round {int(log.rounds[row])}. If they have swapped their pH since then, this is not "
                "the log of the run that wrote their files.", stacklevel=3)
        self._log = open(path, "a", encoding="utf-8")
        # These lines are written together with the next round and not now. A start can be refused
        # before it makes a round, for example because the replicas turn out to be at two different
        # steps. The log would then end with the round to which this start went back. The next
        # start, with the right files, would continue from this round as if it were the last one.
        self._continued = (f"# resumed after round {int(log.rounds[row])} at MD step {step}, time "
                           f"{time:.4f} ps, seed: {seed}\n{self._seedsLine()}{again}")
        return (log.pHIndex[row].tolist(), int(log.rounds[row]), attempted.tolist(), accepted.tolist())


# ============================================================
# Reading the exchange log
# ============================================================

@dataclass
class ExchangeLog:
    """
    The exchange log of a pH replica-exchange run, which records the pH of every replica round by
    round.

    In the shapes below, ``m`` is the number of lines, with one for the start and one for each round
    of swaps. ``n`` is the number of replicas. A run can be continued from a round before the last
    one in the log. The log then contains this round a second time, at the point where the run was
    continued. The rounds that were made again follow after it.

    Attributes
    ----------
    ladder : numpy.ndarray
        The ``n`` pH values in ascending order.
    rounds : numpy.ndarray
        Shape ``(m,)``. The round that each line records. 0 is the start of the run.
    steps, times : numpy.ndarray
        Shape ``(m,)``. The MD step and the time (ps) at which the round took place.
    pHIndex : numpy.ndarray
        Shape ``(m, n)``. ``pHIndex[i, r]`` is the ladder position of replica ``r`` after the round
        in line ``i``. The replica stays there until the next round.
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
        """The pH of every replica after each round, with shape ``(m, n)``."""
        return self.ladder[self.pHIndex]

    @property
    def replicaAt(self) -> np.ndarray:
        """The replica at each ladder position after each round, with shape ``(m, n)``.

        ``replicaAt[i, k]`` is the replica at position ``k``."""
        return np.argsort(self.pHIndex, axis=1)

    def attempts(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the numbers of attempted and accepted swaps for each neighbor pair ``(k, k+1)``.

        If ``R`` is odd, round ``R`` tries the pairs with an even ``k``. If ``R`` is even, it tries
        the pairs with an odd ``k``. A swap was accepted if another replica is at position ``k``
        after the round. A round is not counted if the round before it is not in the log. Rounds
        that were made again after a job was killed are counted each time, because every one of them
        was tried.

        Returns
        -------
        attempted, accepted : numpy.ndarray
            Two arrays with shape ``(n - 1,)``.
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
        """The swap acceptance of each neighbor pair. It is ``nan`` for a pair that was not tried."""
        attempted, accepted = self.attempts()
        with np.errstate(invalid="ignore", divide="ignore"):
            return accepted / attempted

    def roundTrips(self) -> np.ndarray:
        """
        Count how often each replica crossed the whole ladder and came back.

        A replica that moves freely over the ladder carries conformations from one end of the pH
        range to the other. A replica that stays within a few positions does not, even if the swap
        acceptance is high. A round trip is counted each time a replica has gone from one end of the
        ladder to the other and back to the end from which it started. If a run was continued from
        an earlier round, the rounds after this one were made again. Their first version is left
        out, because the replicas did not continue from it.

        Returns
        -------
        numpy.ndarray
            Shape ``(n,)``. The number of complete round trips of each replica.
        """
        top = len(self.ladder) - 1
        trips = np.zeros(len(self.ladder), dtype=int)
        if top < 1 or len(self) == 0:
            return trips
        # A line belongs to the run as it continued if all lines after it are from later rounds.
        lowest = np.minimum.accumulate(self.rounds[::-1])[::-1]
        kept = np.append(self.rounds[:-1] < lowest[1:], True)
        for r in range(len(self.ladder)):
            position = self.pHIndex[kept, r]
            ends = position[(position == 0) | (position == top)]
            trips[r] = np.count_nonzero(np.diff(ends)) // 2
        return trips

    def indexAt(self, step: Any) -> np.ndarray:
        """
        Return the ladder position of every replica during the dynamics up to a given MD step.

        A round of swaps takes place after the dynamics have reached its step. The configuration at
        the step of a round was therefore still sampled at the pH from before the round. For this
        reason, the result is taken from the last round at an earlier step.

        Parameters
        ----------
        step : int or array of int
            One or several MD steps after the start of the run.

        Returns
        -------
        numpy.ndarray
            The ladder position of each replica, with shape ``(n,)``. For an array of steps the
            shape is ``(len(step), n)``.

        Raises
        ------
        ValueError
            In these cases:

            * The log does not contain a round.
            * A step is not after the start of the log.
            * The steps of the log go back at some point, so a step can stand for two different
              moments. This happens if rounds were made again after a job was killed, or if a
              continued run started its step counter again.
        """
        if len(self) == 0:
            raise ValueError("This exchange log contains no round, so it has no pH for any step.")
        if np.any(np.diff(self.steps) < 0):
            raise ValueError("The steps of this exchange log do not always increase, so a step does not identify "
                             "a round.")
        steps = np.asarray(step, dtype=np.int64)
        if np.any(steps <= self.steps[0]):
            raise ValueError(f"The run in this log starts at step {int(self.steps[0])}, and the log only has the "
                             "pH for later steps.")
        return self.pHIndex[np.searchsorted(self.steps, steps, side="left") - 1]


def _read_exchange_log(path: Union[str, "os.PathLike[str]"]) -> Tuple[ExchangeLog, int]:
    """Read an exchange log, and return it with the number of bytes up to the end of its last
    complete line."""
    path = os.fspath(path)
    with open(path, "rb") as handle:
        data = handle.read()
    valid_end = data.rfind(b"\n") + 1                   # anything after this is an incomplete line
    lines = data[:valid_end].decode("utf-8", errors="replace").splitlines()
    if not lines or not lines[0].startswith(_LOG_MAGIC):
        raise ValueError(f"{path} is not a Protonica exchange log.")
    ladder: Optional[List[float]] = None
    rows: List[List[int]] = []
    times: List[float] = []
    for number, line in enumerate(lines, start=1):
        if line.startswith("# ladder:"):
            try:
                ladder = [float(value) for value in line.split(":", 1)[1].split()]
            except ValueError:
                raise ValueError(f"{path}, line {number} is not a pH ladder: {line!r}") from None
        if line.startswith("#") or not line.strip():
            continue
        fields = line.split()
        try:
            if ladder is None or len(fields) != 3 + len(ladder):
                raise ValueError
            rows.append([int(fields[0]), int(fields[1])] + [int(value) for value in fields[3:]])
            times.append(float(fields[2]))
        except ValueError:
            raise ValueError(f"{path}, line {number} is not a round of "
                             f"{'an unknown number of' if ladder is None else len(ladder)} replicas: {line!r}") from None
    if ladder is None:
        raise ValueError(f"{path} does not contain its pH ladder.")
    table = np.array(rows, dtype=np.int64).reshape(len(rows), 2 + len(ladder))
    pHIndex = table[:, 2:]
    if np.any(np.sort(pHIndex, axis=1) != np.arange(len(ladder))):
        bad = int(np.flatnonzero(np.any(np.sort(pHIndex, axis=1) != np.arange(len(ladder)), axis=1))[0])
        raise ValueError(f"{path}: in round {int(table[bad, 0])} the replicas do not occupy every ladder position "
                         "once.")
    return ExchangeLog(np.array(ladder, dtype=float), table[:, 0], table[:, 1],
                       np.array(times, dtype=float), pHIndex), valid_end


def loadExchangeLog(path: Union[str, "os.PathLike[str]"]) -> ExchangeLog:
    """
    Read an exchange log that a :class:`PHReplicaExchange` wrote with ``exchangeLog=``.

    Parameters
    ----------
    path : str or path-like
        The path of the log.

    Returns
    -------
    ExchangeLog
        The recorded rounds. If the run was killed while it wrote the last line, this incomplete
        line is left out.

    Raises
    ------
    ValueError
        If the file is not an exchange log, or if one of its lines is damaged.
    """
    return _read_exchange_log(path)[0]


def main(argv: Optional[Sequence[str]] = None, prog: str = "python -m protonica.replica_exchange") -> int:
    """Run ``protonica exchanges EXCHANGE_LOG``, which prints the swap acceptance and the round
    trips."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Summarize the exchange log of a pH replica-exchange run. The output is the swap acceptance "
                    "of every neighbor pair and the number of times that each replica crossed the ladder.")
    parser.add_argument("log", help="exchange log (exchangeLog= of PHReplicaExchange)")
    args = parser.parse_args(argv)
    try:
        log = loadExchangeLog(args.log)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    rounds = int(np.count_nonzero(np.diff(log.rounds) == 1))        # a line that is repeated does not count as a round
    print(f"{len(log.ladder)} replicas, pH {', '.join(f'{pH:g}' for pH in log.ladder)}, "
          f"{rounds} round{'' if rounds == 1 else 's'} of swaps"
          + (f", steps {int(log.steps[0])} to {int(log.steps[-1])}" if len(log) else ""))
    attempted, accepted = log.attempts()
    print("\nswap acceptance by neighbor pair")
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

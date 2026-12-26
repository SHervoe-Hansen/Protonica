"""
Tests for pH replica exchange (protonica.replica_exchange).

The decision is checked on its own (sign, pairing, determinism), statistically (a ladder of exactly
solvable one-site replicas must sample Henderson-Hasselbalch at every pH, which a wrong sign or a
broken pairing would bias), and end to end on real CpHSimulations run as threads behind an
in-process communicator, which stands in for MPI. The exchange log is checked on stand-in simulations
whose swaps are all accepted, so the replicas move over the ladder in a pattern known beforehand, and
against the replicas' own logs on real ones.
"""
import errno
import math
import os
import threading
import time
import warnings
from dataclasses import replace

import numpy as np
import pytest
import openmm as mm
from openmm import unit

from protonica.cphsimulation import CpHSimulation
from protonica.hybrid import HybridGBEngine
from protonica.integrator import createCpHMDIntegrator
from protonica.io import loadLog
from protonica.referenceenergies import ReferenceEnergies
from protonica.reporters import ProtonationReporter
from protonica import replica_exchange
from protonica.replica_exchange import (LN10, ExchangeLog, PHReplicaExchange, attemptExchanges,
                                        exchangeLogProbability, loadExchangeLog, main, replicaPlatform)
from protonica.tests._site_changes import changeAtoms
from protonica.tests.test_hybrid import _vacuum_compound

REFERENCE = mm.Platform.getPlatformByName("Reference")


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------

def test_log_probability_favors_protons_moving_to_low_ph():
    # Replica i at pH 2 with 3 protons, j at pH 5 with 1: the swap would put 3 protons at pH 5.
    assert exchangeLogProbability(3, 1, 2.0, 5.0) == pytest.approx(LN10 * 2 * -3.0)
    assert exchangeLogProbability(1, 3, 2.0, 5.0) > 0.0         # fewer protons at the low pH
    assert exchangeLogProbability(2, 2, 2.0, 5.0) == 0.0          # same count: always accepted


def test_pairs_alternate_and_favorable_swaps_always_happen():
    ladder = [1.0, 2.0, 3.0, 4.0]
    rng = np.random.default_rng(0)
    # Every replica has the same count, so every attempted pair swaps.
    new, outcomes = attemptExchanges([0, 1, 2, 3], [5, 5, 5, 5], ladder, 0, rng)
    assert [k for k, _ in outcomes] == [0, 2] and all(a for _, a in outcomes)
    assert new == [1, 0, 3, 2]
    new, outcomes = attemptExchanges(new, [5, 5, 5, 5], ladder, 1, rng)
    assert [k for k, _ in outcomes] == [1]
    assert sorted(new) == [0, 1, 2, 3]


def test_hopeless_swap_is_rejected_and_ranks_agree_given_a_seed():
    ladder = [0.0, 10.0]
    # 10 more protons pushed to pH 10: exp(-ln10 * 100), never accepted.
    new, outcomes = attemptExchanges([0, 1], [10, 0], ladder, 0, np.random.default_rng(1))
    assert new == [0, 1] and outcomes == [(0, False)]
    draws = [attemptExchanges([0, 1, 2], [2, 1, 1], [3.0, 3.2, 3.4], 0,
                               np.random.default_rng(7))[0] for _ in range(2)]
    assert draws[0] == draws[1]


def test_ladder_positions_must_be_a_permutation():
    with pytest.raises(ValueError):
        attemptExchanges([0, 0], [1, 1], [1.0, 2.0], 0, np.random.default_rng(0))


@pytest.mark.stochastic
def test_exchanges_preserve_henderson_hasselbalch_at_every_ph():
    # A ladder of replicas, each carrying two independent sites (pKa 4.0 and 3.2). Within a round a
    # replica only occasionally attempts a single-site Metropolis flip at its current pH, so its
    # states persist and the exchanges carry most of the sampling, as in a real run. The fraction
    # tallied at each pH, AFTER the round's exchanges, must be 1/(1 + 10^(pH - pKa)); a sign error
    # or a pairing error in the swap drags it off. Two sites make the counts differ by more than
    # one, which a pairing error needs in order to show.
    rng = np.random.default_rng(12345)
    ladder = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]
    pkas = np.array([4.0, 3.2])
    n = len(ladder)
    index = list(range(n))
    states = rng.integers(0, 2, size=(n, len(pkas)))
    tally = np.zeros((n, len(pkas)))
    rounds = 60000
    for t in range(rounds):
        for r in range(n):
            if rng.random() < 0.2:                      # a rare local move
                site = rng.integers(len(pkas))
                nu = 1 - 2 * states[r, site]            # +1 protonate, -1 deprotonate
                log_p = -LN10 * nu * (ladder[index[r]] - pkas[site])
                if log_p >= 0 or math.log(rng.random()) < log_p:
                    states[r, site] += nu
        index, _ = attemptExchanges(index, states.sum(axis=1).tolist(), ladder, t % 2, rng)
        for r in range(n):
            tally[index[r]] += states[r]
    measured = tally / rounds
    expected = 1.0 / (1.0 + 10.0 ** (np.array(ladder)[:, None] - pkas[None, :]))
    assert np.max(np.abs(measured - expected)) < 0.02


# ---------------------------------------------------------------------------
# End to end, with threads standing in for MPI ranks
# ---------------------------------------------------------------------------

class _ThreadComm:
    """Per-rank view of an in-process communicator: allgather and bcast over threads."""

    class _Shared:
        def __init__(self, size, timeout=None):
            self.size = size
            self.slots = [None] * size
            self.barrier = threading.Barrier(size, timeout=timeout)

    def __init__(self, shared, rank):
        self._shared, self.rank, self.size = shared, rank, shared.size

    def allgather(self, value):
        self._shared.slots[self.rank] = value
        self._shared.barrier.wait()
        out = list(self._shared.slots)
        self._shared.barrier.wait()
        return out

    def bcast(self, value, root=0):
        return self.allgather(value)[root]


def test_replicas_swap_ph_consistently_and_log_it(tmp_path):
    table = ReferenceEnergies({"AS4": -141.0})
    ladder = [2.0, 3.0, 4.0]
    shared = _ThreadComm._Shared(len(ladder))
    results, errors = {}, []

    def replica(rank):
        try:
            system, topology, positions, sites = _vacuum_compound("AS4")
            sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites,
                                platform=REFERENCE, engine=HybridGBEngine(relaxationSteps=2),
                                referenceEnergies=table, titrationInterval=2)
            sim.context.setPositions(positions)
            sim.context.setVelocitiesToTemperature(sim.temperature)
            remd = PHReplicaExchange(sim, ladder, comm=_ThreadComm(shared, rank), seed=99)
            assert remd.pH == ladder[rank] and remd.exchangeInterval == 2
            reporter = ProtonationReporter(tmp_path / f"replica_{rank}.pro", 2)
            sim.reporters.append(reporter)
            remd.run(60)                                  # a record, a sweep and a round every 2 steps
            reporter.close()
            results[rank] = (remd.pHIndex, sim.pH, remd.numAttempted.copy(),
                             remd.numAccepted.copy())
        except Exception as exc:                          # surface a thread's failure in the test
            errors.append(exc)
            shared.barrier.abort()

    threads = [threading.Thread(target=replica, args=(r,)) for r in range(len(ladder))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors

    # The replicas end on a permutation of the ladder, each simulation at the pH it was given, and
    # every rank kept the same exchange bookkeeping.
    assert sorted(results[r][0] for r in results) == [0, 1, 2]
    for rank, (index, pH, attempted, accepted) in results.items():
        assert pH == ladder[index]
        assert np.array_equal(attempted, results[0][2]) and np.array_equal(accepted, results[0][3])
    assert results[0][2].sum() == 30                       # one pair per round on a 3-rung ladder

    # Every record holds the pH its dynamics ran at, and at each of them every pH is held by one
    # replica.
    logs = [loadLog(str(tmp_path / f"replica_{r}.pro"))["records"] for r in range(len(ladder))]
    assert all(len(records) == 30 for records in logs)
    for t in range(30):
        assert sorted(records[t]["pH"] for records in logs) == ladder


# ---------------------------------------------------------------------------
# The exchange log
# ---------------------------------------------------------------------------

def _run_as_ranks(size, body):
    """Run ``body(comm)`` once per rank, each on a thread of its own. Returns the results by rank
    and the exceptions raised.

    A rank that fails does not abort the barrier, which would also break it for the ranks just
    leaving it with the same error to raise. A rank left waiting for one that failed alone gives up
    after the timeout instead."""
    shared = _ThreadComm._Shared(size, timeout=30)
    results, errors = {}, []

    def rank_main(rank):
        try:
            results[rank] = body(_ThreadComm(shared, rank))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=rank_main, args=(r,), name=f"rank {r}") for r in range(size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results, errors


class _Stub:
    """What PHReplicaExchange asks of a simulation, with a proton count that never changes."""

    def __init__(self, protons=1, step=0, titrationInterval=5):
        self.pH, self.protons, self.currentStep = None, protons, step
        self.titrationInterval = titrationInterval
        self.context = self.protonation = self

    def getTotalProtons(self):
        return self.protons

    def getState(self):
        return self

    def getTime(self):
        return 0.002 * self.currentStep * unit.picosecond

    def run(self, steps):
        self.currentStep += steps

    # What a replica saves: the step and the pH it stood at.
    def saveCheckpoint(self, file):
        file.write(f"{self.currentStep} {self.pH}".encode())

    def saveState(self, file):
        file.write(f"{self.currentStep} {self.pH}")


# Replicas with equal proton counts accept every swap. On three rungs the ladder positions of the
# replicas then repeat every six rounds:
_PATTERN = [[0, 1, 2], [1, 0, 2], [2, 0, 1], [2, 1, 0], [1, 2, 0], [0, 2, 1]]
_LADDER = [2.0, 3.0, 4.0]


def _stub_run(path, rounds, *, step=0, **options):
    def body(comm):
        sim = _Stub(step=step)
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3, exchangeLog=path, **options)
        start = (remd.pHIndex, sim.pH, remd._round, remd.numAttempted.copy())
        remd.run(5 * rounds)                             # a round every five steps
        remd.close()
        return start, remd
    return _run_as_ranks(len(_LADDER), body)


def _seeded_stub_run(path, seeds, *, step=0, dynamics=(None, None, None), **options):
    """Three stand-in replicas that carry a simulation's ``seed`` (``None``: no such attribute) and,
    with ``dynamics``, an integrator that reports a random number seed."""
    from types import SimpleNamespace

    def body(comm):
        sim = _Stub(step=step)
        if seeds[comm.rank] is not None:
            sim.seed = seeds[comm.rank]
        if dynamics[comm.rank] is not None:
            # The structural integrator sits at index 0; the propagator's seed, the same on every
            # replica here, is not the one that is compared.
            both = (SimpleNamespace(getRandomNumberSeed=lambda: dynamics[comm.rank]),
                    SimpleNamespace(getRandomNumberSeed=lambda: 999))
            sim.compoundIntegrator = SimpleNamespace(getIntegrator=lambda index: both[index])
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3, exchangeLog=path, **options)
        remd.run(10)
        remd.close()
        return remd
    return _run_as_ranks(len(_LADDER), body)


def test_replicas_built_with_one_seed_are_refused_on_every_rank(tmp_path):
    # One seed on two replicas is one stream of thermostat noise and of Monte Carlo decisions for
    # both. Every rank refuses, so none is left waiting, and no exchange log is started.
    path = tmp_path / "exchange.log"
    results, errors = _seeded_stub_run(str(path), [11, 12, 11])
    assert not results and len(errors) == 3
    for error in errors:
        assert isinstance(error, ValueError)
        assert "Replicas 0 and 2 were built with the same seed (11)" in str(error)
    assert not path.exists()


def test_replicas_whose_integrators_carry_one_seed_are_refused_too(tmp_path):
    # A seed set on the integrators themselves does not show in the simulations' own seeds, which
    # are all different here, and the thermostats would still add the same noise.
    path = tmp_path / "exchange.log"
    results, errors = _seeded_stub_run(str(path), [11, 12, 13], dynamics=[7, 12345, 12345])
    assert not results and len(errors) == 3
    for error in errors:
        assert isinstance(error, ValueError)
        assert "Replicas 1 and 2 run their dynamics from the same random number seed (12345)" in str(error)
    assert not path.exists()
    # OpenMM's 0 is a seed drawn afresh for every Context, and no two of those are compared.
    results, errors = _seeded_stub_run(str(path), [11, 12, 13], dynamics=[0, 0, 5])
    assert not errors, errors


@pytest.mark.parametrize("ladder, error", [([2.0, float("nan"), 4.0], ValueError),
                                           ([2.0, 3.0, float("inf")], ValueError),
                                           (["2", 3.0, 4.0], TypeError), ([2.0, True, 4.0], TypeError),
                                           ([2.0, None, 4.0], TypeError)])
def test_a_ladder_value_that_is_no_ph_is_refused_on_every_rank(tmp_path, ladder, error):
    # A simulation refuses such a pH when it is assigned. Assigned by the replica exchange, that
    # would stop the one rank whose value it is, after rank 0 had written the log, and leave the
    # others running: the ladder is checked first, where every rank sees all of it.
    path = tmp_path / "exchange.log"

    def body(comm):
        return PHReplicaExchange(_Stub(), ladder, comm=comm, seed=3, exchangeLog=str(path))

    results, errors = _run_as_ranks(3, body)
    assert not results and len(errors) == 3 and all(isinstance(e, error) for e in errors)
    assert not path.exists()
    # Each says what is wrong with the ladder, and not what sorting made of it.
    said = "holds None" if None in ladder else "The pH has to be"
    assert all(said in str(e) for e in errors), errors


@pytest.mark.parametrize("ladder", [lambda: (p for p in (4.0, 2.0, 3.0)), lambda: map(float, ["4", "2", "3"]),
                                    lambda: np.array([4.0, 2.0, 3.0]), lambda: (4.0, 2.0, 3.0)])
def test_a_ladder_is_anything_that_can_be_read_once(tmp_path, ladder):
    # A generator, or map(float, sys.argv[1:]): the ladder is read once and kept as a sorted list.
    def body(comm):
        return PHReplicaExchange(_Stub(), ladder(), comm=comm, seed=3).ladder

    results, errors = _run_as_ranks(3, body)
    assert not errors, errors
    assert all(results[rank] == [2.0, 3.0, 4.0] for rank in range(3))


def test_the_exchange_log_records_the_seed_of_every_replica(tmp_path):
    path = tmp_path / "exchange.log"
    results, errors = _seeded_stub_run(str(path), [11, 12, 13])
    assert not errors, errors
    assert "# seeds of the replicas: 11 12 13\n" in path.read_text()
    # A continuation is a new set of simulations, with seeds of their own, and says so; the log
    # still reads as before.
    results, errors = _seeded_stub_run(str(path), [21, None, 23], step=10, resume=True)
    assert not errors, errors
    text = path.read_text()
    assert text.count("# seeds of the replicas:") == 2 and "# seeds of the replicas: 21 - 23\n" in text
    assert len(loadExchangeLog(str(path))) == 5                 # the start and four rounds
    # Stand-ins without a seed leave the line out.
    other = tmp_path / "other.log"
    results, errors = _seeded_stub_run(str(other), [None, None, None])
    assert not errors, errors
    assert "seeds of the replicas" not in other.read_text()


def test_exchange_log_holds_the_ladder_position_of_every_replica_after_each_round(tmp_path):
    path = str(tmp_path / "exchange.log")
    results, errors = _stub_run(path, 12)
    assert not errors, errors

    log = loadExchangeLog(path)
    assert len(log) == 13 and list(log.ladder) == _LADDER
    assert list(log.rounds) == list(range(13))                  # round 0 is the start
    assert list(log.steps) == [5 * r for r in range(13)]
    assert log.times == pytest.approx([0.01 * r for r in range(13)])
    assert log.pHIndex.tolist() == [_PATTERN[r % 6] for r in range(13)]
    assert list(log.pH[1]) == [3.0, 2.0, 4.0]
    assert log.replicaAt[2].tolist() == [1, 2, 0]              # replica 1 is at the lowest pH

    # Six rounds tried each pair, all swaps went through, and every rank counted the same.
    attempted, accepted = log.attempts()
    assert attempted.tolist() == accepted.tolist() == [6, 6] and log.acceptance.tolist() == [1, 1]
    for _, remd in results.values():
        assert remd.numAttempted.tolist() == [6, 6] and remd.numAccepted.tolist() == [6, 6]
        assert remd.pHIndex == log.pHIndex[-1, remd.comm.rank]
    # Replicas 0 and 2 start at an end of the ladder and are back there, after the other end,
    # every six rounds; replica 1 starts in the middle and has returned to its first end once.
    assert log.roundTrips().tolist() == [2, 1, 2]


def test_no_round_is_made_after_the_exchange_log_was_closed(tmp_path):
    # It would swap, and not be in the log, which a continued run reads its assignment from.
    path = str(tmp_path / "exchange.log")

    def body(comm):
        remd = PHReplicaExchange(_Stub(), _LADDER, comm=comm, seed=3, exchangeLog=path)
        remd.simulation.currentStep = 10
        remd.exchange()
        if comm.rank == 1:                                       # (one replica is enough)
            remd.close()
        before = remd.pHIndex, remd.numAttempted.tolist()
        closed = (r"The exchange log '.*exchange\.log' has been closed, and another round would not be in it\. To go on, "
                  r"make another PHReplicaExchange with resume=True\.$")
        with pytest.raises(ValueError, match="^" + closed):
            remd.exchange()
        with pytest.raises(ValueError, match="^The replicas cannot run: replica 1: " + closed):
            remd.run(10)
        with pytest.raises(ValueError, match="^The replicas cannot run: replica 1: " + closed):
            remd.runForClockTime(1.0)
        remd.close()
        return before == (remd.pHIndex, remd.numAttempted.tolist()) and remd.simulation.currentStep == 10

    assert _run_as_ranks(3, body) == ({0: True, 1: True, 2: True}, [])
    # Without a log there is none that a round could be missing from.
    def without(comm):
        remd = PHReplicaExchange(_Stub(), _LADDER, comm=comm, seed=3)
        remd.close()
        remd.exchange()
        return int(remd.numAttempted.sum())

    assert _run_as_ranks(3, without) == ({0: 1, 1: 1, 2: 1}, [])


@pytest.mark.parametrize("seed", [-1, 1.5, "3"])
def test_a_seed_that_is_refused_leaves_the_log_of_the_run_before(tmp_path, seed):
    path = tmp_path / "exchange.log"
    _stub_run(str(path), 3)
    before = path.read_text()
    results, errors = _run_as_ranks(3, lambda comm: PHReplicaExchange(_Stub(), _LADDER, comm=comm, seed=seed,
                                                                      exchangeLog=str(path), overwrite=True))
    assert all(isinstance(error, (TypeError, ValueError)) and "seed" in str(error) for error in errors)
    assert path.read_text() == before


def test_a_step_belongs_to_the_round_before_it(tmp_path):
    path = str(tmp_path / "exchange.log")
    assert not _stub_run(path, 12)[1]
    log = loadExchangeLog(path)
    # Round 1 took place at step 5, after the MD that led there: the configuration at step 5 was
    # sampled at the starting pH, the one at step 6 at the pH from round 1.
    assert log.indexAt(5).tolist() == _PATTERN[0]
    assert log.indexAt(6).tolist() == _PATTERN[1]
    assert log.indexAt([1, 10, 11, 60, 99]).tolist() == [_PATTERN[k] for k in (0, 1, 2, 5, 0)]
    with pytest.raises(ValueError, match="starts at step 0"):
        log.indexAt(0)


def test_rejected_swaps_are_counted_and_leave_the_replicas_in_place(tmp_path):
    path = str(tmp_path / "exchange.log")

    def body(comm):
        # Ten protons at pH 0 and none at pH 10: the swap would be accepted with 10^-100.
        sim = _Stub(protons=[10, 0][comm.rank])
        remd = PHReplicaExchange(sim, [0.0, 10.0], comm=comm, seed=1, exchangeLog=path)
        remd.run(20)
        remd.close()

    assert not _run_as_ranks(2, body)[1]
    log = loadExchangeLog(path)
    assert log.pHIndex.tolist() == [[0, 1]] * 5
    attempted, accepted = log.attempts()                         # one pair, tried every other round
    assert attempted.tolist() == [2] and accepted.tolist() == [0]
    assert log.roundTrips().tolist() == [0, 0]


def test_the_ladder_must_fit_the_replicas_and_the_options_each_other():
    alone = _ThreadComm(_ThreadComm._Shared(3), 0)      # the checks come before any communication
    with pytest.raises(ValueError, match="2 pH values for 3 replicas"):
        PHReplicaExchange(_Stub(), [1.0, 2.0], comm=alone)
    with pytest.raises(ValueError, match="repeated values"):
        PHReplicaExchange(_Stub(), [1.0, 1.0, 2.0], comm=alone)
    with pytest.raises(ValueError, match="needs the exchangeLog"):
        PHReplicaExchange(_Stub(), _LADDER, comm=alone, resume=True)
    with pytest.raises(ValueError, match="set one of them"):
        PHReplicaExchange(_Stub(), _LADDER, comm=alone, exchangeLog="x.log", resume=True,
                          overwrite=True)


def test_swaps_every_so_many_steps_are_logged_when_they_take_place(tmp_path):
    path = str(tmp_path / "exchange.log")

    def body(comm):
        sim = _Stub()
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3, exchangeLog=path, exchangeInterval=10)
        remd.run(30)                                    # six sweeps of five steps, three rounds
        remd.close()
        return remd

    results, errors = _run_as_ranks(len(_LADDER), body)
    assert not errors, errors
    log = loadExchangeLog(path)
    assert list(log.rounds) == [0, 1, 2, 3] and list(log.steps) == [0, 10, 20, 30]
    assert log.pHIndex.tolist() == _PATTERN[:4]
    assert results[0].acceptance.tolist() == log.acceptance.tolist() == [1.0, 1.0]


def test_the_rounds_fall_on_multiples_of_the_interval_and_not_on_the_calls(tmp_path):
    path = str(tmp_path / "exchange.log")

    def body(comm):
        sim = _Stub(titrationInterval=5)
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3, exchangeLog=path)
        assert remd.exchangeInterval == 5               # none given: a round after every sweep
        remd.run(12)                                    # rounds at 5 and 10; stops between two
        remd.run(4)                                     # reaches 15 on the way to 16
        remd.run(0)
        remd.run(4)                                     # ends on a multiple: the round of step 20
        remd.exchangeInterval = 10                      # from where the count stands
        remd.run(25)                                    # rounds at 30 and 40, none at 45
        assert remd.exchangeInterval == 10 and sim.currentStep == 45
        remd.exchangeInterval = None                    # the simulation's interval again, as it is now
        sim.titrationInterval = 3
        assert remd.exchangeInterval == 3
        remd.run(4)                                     # a round at 48
        remd.close()

    results, errors = _run_as_ranks(len(_LADDER), body)
    assert not errors, errors
    assert list(loadExchangeLog(path).steps) == [0, 5, 10, 15, 20, 30, 40, 48]


@pytest.mark.parametrize("interval, error", [(0, ValueError), (-10, ValueError), (2.5, TypeError),
                                             ("10", TypeError), (True, TypeError)])
def test_an_exchange_interval_that_is_no_number_of_steps_is_refused(tmp_path, interval, error):
    # Refused before the first collective call, on every rank, and before a log is written.
    path = tmp_path / "exchange.log"
    results, errors = _run_as_ranks(3, lambda comm: PHReplicaExchange(
        _Stub(), _LADDER, comm=comm, seed=3, exchangeLog=str(path), exchangeInterval=interval))
    assert not results and len(errors) == 3
    assert all(isinstance(e, error) and "exchangeInterval has to be" in str(e) for e in errors), errors
    assert not path.exists()

    def assigned(comm):
        remd = PHReplicaExchange(_Stub(), _LADDER, comm=comm, seed=3, exchangeInterval=10)
        with pytest.raises(error, match="exchangeInterval has to be"):
            remd.exchangeInterval = interval
        return remd.exchangeInterval

    results, errors = _run_as_ranks(3, assigned)
    assert not errors and set(results.values()) == {10}


@pytest.mark.parametrize("differing, said", [
    (dict(step=[0, 5, 0]), r"step counts \[0, 5, 0\]"),
    (dict(steps=[20, 20, 25]), r"steps to run \[20, 20, 25\]"),
    (dict(titrationInterval=[5, 5, 10]), r"titrationInterval \[5, 5, 10\]"),
    (dict(exchangeInterval=[10, 20, 10]), r"exchangeInterval \[10, 20, 10\]"),
    (dict(exchangeInterval=[None, 5, None], titrationInterval=[5, 1, 5]), r"titrationInterval \[5, 1, 5\]"),
    (dict(steps=[20, 2.5, 20]), "replica 1: steps has to be a whole number"),
    (dict(steps=[20, 20, -5]), "replica 2: steps has to be at least 0"),
    (dict(exchangeInterval=[12, 12, 12]), "replica 0: exchangeInterval .12. has to be a multiple of the "
                                          "simulation's titrationInterval .5."),
    (dict(titrationInterval=[5, 5, 0]), "replica 2: titrationInterval has to be at least 1"),
])
def test_replicas_that_do_not_agree_on_the_run_all_refuse_it(tmp_path, differing, said):
    # A round falls on a multiple of a replica's own step count, so replicas that differ in where
    # they stand, in an interval or in the steps to run would come to different numbers of rounds
    # and the ones with more would wait for the others for ever. Every replica is told, and none
    # runs; a replica raising alone would leave the others waiting just the same.
    path = str(tmp_path / "exchange.log")

    def of(name, rank, default):
        return differing.get(name, [default] * 3)[rank]

    def body(comm):
        sim = _Stub(step=of("step", comm.rank, 0), titrationInterval=of("titrationInterval", comm.rank, 5))
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3, exchangeLog=path, overwrite=True,
                                 exchangeInterval=of("exchangeInterval", comm.rank, None))
        with pytest.raises(ValueError, match=said):
            remd.run(of("steps", comm.rank, 20))
        ran = sim.currentStep - of("step", comm.rank, 0)
        remd.close()
        return ran, remd._round

    results, errors = _run_as_ranks(3, body)
    assert not errors, errors
    assert set(results.values()) == {(0, 0)}                     # nothing ran, no round was made
    assert len(loadExchangeLog(path)) == 1                       # the start alone


def test_replicas_that_agree_run_whatever_step_they_stand_at(tmp_path):
    # Restored from one point of a run, every replica stands at the same step, a multiple or not.
    path = str(tmp_path / "exchange.log")

    def body(comm):
        sim = _Stub(step=37)
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3, exchangeLog=path, exchangeInterval=10)
        remd.run(np.int64(25))                                   # any whole number
        remd.close()
        return sim.currentStep

    results, errors = _run_as_ranks(3, body)
    assert not errors and set(results.values()) == {62}
    assert list(loadExchangeLog(path).steps) == [37, 40, 50, 60]


@pytest.mark.parametrize("torn", ["8 40 0.08", "8 40 0.0800 2 0 1"])         # the last may have been going to be 10
def test_resume_takes_the_ph_assignment_parity_and_counts_from_the_log(tmp_path, torn):
    path = str(tmp_path / "exchange.log")
    assert not _stub_run(path, 7)[1]
    with open(path, "a") as handle:                              # killed while writing round 8
        handle.write(torn)
    assert len(loadExchangeLog(path)) == 8

    with warnings.catch_warnings():
        warnings.simplefilter("error")                           # continued from where it stopped
        results, errors = _stub_run(path, 5, step=35, resume=True)
    assert not errors, errors
    for rank, ((pHIndex, pH, round_, attempted), remd) in results.items():
        assert pHIndex == _PATTERN[7 % 6][rank] and pH == _LADDER[pHIndex]
        assert round_ == 7 and attempted.tolist() == [4, 3]
        assert remd.numAttempted.tolist() == [6, 6]
    # The rounds carry on as if the run had never stopped: the pairs kept alternating.
    log = loadExchangeLog(path)
    assert list(log.rounds) == list(range(13))
    assert log.pHIndex.tolist() == [_PATTERN[r % 6] for r in range(13)]
    assert log.attempts()[0].tolist() == [6, 6]
    assert list(log.steps) == [5 * r for r in range(13)]
    text = open(path).read()
    # The half-written line went before anything was added, so round 8 stands on a line of its own.
    resumed = "\n# resumed after round 7 at MD step 35, time 0.0700 ps; seed: 3\n8 40 0.0800 2 0 1\n"
    assert resumed in text
    assert "0.08#" not in text and text.count("\n8 40 ") == 1

    # Continued with the step counter starting over, a step no longer identifies a round.
    with pytest.warns(UserWarning, match="ends with round 12 at MD step 60, and this run starts at "
                                         "step 0, before it"):
        assert not _stub_run(path, 2, step=0, resume=True)[1]
    log = loadExchangeLog(path)
    assert list(log.rounds) == list(range(15)) and log.attempts()[0].tolist() == [7, 7]
    with pytest.raises(ValueError, match="do not increase"):
        log.indexAt(12)


def test_a_run_continued_from_before_the_end_of_its_log_goes_on_from_the_round_of_its_step(tmp_path):
    # A job is killed some time after it last saved the replicas' files: the log has rounds that are
    # not in them. The replicas go on where the files are from, and what came after is made again.
    path = str(tmp_path / "exchange.log")
    assert not _stub_run(path, 11)[1]                           # rounds at steps 5 to 55
    with pytest.warns(UserWarning, match=r"ends with round 11 at MD step 55, and this run starts at step 20, "
                                         r"before it. The replicas continue from round 4 .MD step 20., at the pH "
                                         r"they had then, and the 7 rounds after it are made again") as said:
        results, errors = _stub_run(path, 2, step=20, resume=True)
    assert not errors, errors
    assert len(said) == 1 and said[0].filename == __file__      # said once, where the script makes it
    for rank, ((pHIndex, pH, round_, attempted), remd) in results.items():
        assert pHIndex == _PATTERN[4][rank] and pH == _LADDER[pHIndex]
        assert round_ == 4 and attempted.tolist() == [6, 5]     # what was tried was tried
        assert remd.numAttempted.tolist() == [7, 6] and remd._round == 6
    log = loadExchangeLog(path)
    assert log.rounds.tolist() == [*range(12), 4, 5, 6] and log.steps.tolist() == [*range(0, 60, 5), 20, 25, 30]
    assert log.pHIndex[12:].tolist() == [_PATTERN[r] for r in (4, 5, 0)]        # the pairs alternate on
    assert "\n# resumed after round 4 at MD step 20, time 0.0400 ps; seed: 3\n4 20 0.0400 " in open(path).read()
    assert log.attempts()[0].tolist() == [7, 6]                 # the line that is there again is no round

    # And again: from the step of a round that has been made again, from between two rounds, and from
    # before the point where the last run went on.
    for step, round_ in ((25, 5), (24, 4), (12, 2)):
        with pytest.warns(UserWarning, match=rf"continue from round {round_} .MD step {5 * round_}."):
            results, errors = _stub_run(path, 1, step=step, resume=True)
        assert not errors, errors
        assert all(start[0] == _PATTERN[round_][rank] and start[2] == round_
                   for rank, (start, _remd) in results.items())
        last = loadExchangeLog(path)
        assert last.rounds[-2:].tolist() == [round_, round_ + 1]
        assert last.steps[-2:].tolist() == [5 * round_, 5 * round_ + 5]
    with pytest.raises(ValueError, match="do not increase"):    # the replicas' files hold such a step twice
        last.indexAt(12)

    # One round is told in the singular.
    assert not _stub_run(path, 3, overwrite=True)[1]
    with pytest.warns(UserWarning, match="and the round after it is made again"):
        assert not _stub_run(path, 1, step=10, resume=True)[1]


def test_a_run_that_stopped_before_its_first_round_starts_again_at_the_start(tmp_path):
    # Its files are of the step it started at, or of one before the first round: saved after the
    # equilibration, say, and the job was killed before it saved again.
    path = str(tmp_path / "exchange.log")
    assert not _stub_run(path, 0, step=40)[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results, errors = _stub_run(path, 2, step=40, resume=True)
    assert not errors and results[0][0][2] == 0
    for step in (40, 43):
        with pytest.warns(UserWarning, match=f"starts at step {step}, before it. The replicas continue from the "
                                             "start of the run .MD step 40., at the pH they had then, and the "):
            results, errors = _stub_run(path, 1, step=step, resume=True)
        assert not errors and results[0][0][2] == 0
        assert [start[0] for start, _remd in (results[r] for r in range(3))] == _PATTERN[0]
        log = loadExchangeLog(path)
        assert log.rounds[-2:].tolist() == [0, 1] and log.steps[-2:].tolist() == [40, 45]
        assert log.pHIndex[-2:].tolist() == [_PATTERN[0], _PATTERN[1]]

    # A step before the start is no such place, and step 0 never is: replicas that were restored from
    # their coordinates alone stand there, and they have made all the rounds of the log.
    for start, step in ((40, 39), (40, 0), (0, 0)):
        assert not _stub_run(path, 3, step=start, overwrite=True)[1]
        with pytest.warns(UserWarning, match=f"starts at step {step}, before it. The replicas continue at the pH "
                                             "that round left them at"):
            results, errors = _stub_run(path, 1, step=step, resume=True)
        assert not errors and results[0][0][2] == 3


def _written_log(path, *rows, ladder=(2.0, 3.0, 4.0)):
    """An exchange log with these rounds, whatever a run would have made of them."""
    path.write_text(f"# Protonica pH replica exchange log, version 1\n# ladder: {' '.join(map(str, ladder))}\n# seed: 3\n"
                    + "".join(f"{row}\n" for row in rows))
    return str(path)


def test_a_round_that_was_made_twice_counts_as_it_was_made_the_second_time(tmp_path):
    # Rounds 1 to 4 were made, and after a kill 2 to 4 again, with other swaps. (The times are none
    # that a step has here: the line that is written again has to take its own from the log.)
    rows = ("0 0 0.0000 0 1 2", "1 5 0.5000 1 0 2", "2 10 1.0000 1 2 0", "3 15 1.5000 2 1 0", "4 20 2.0000 2 0 1",
            "1 5 0.5000 1 0 2", "2 10 1.0000 0 2 1", "3 15 1.5000 0 1 2", "4 20 2.0000 1 0 2")
    for step, round_, again, assignment in ((15, 3, "the round after it is made again", [0, 1, 2]),
                                            (12, 2, "the 2 rounds after it are made again", [0, 2, 1]),
                                            (5, 1, "the 3 rounds after it are made again", [1, 0, 2]),
                                            (4, 0, "the 4 rounds after it are made again", [0, 1, 2])):
        path = _written_log(tmp_path / "exchange.log", *rows)
        place = f"round {round_}" if round_ else "the start of the run"
        with pytest.warns(UserWarning, match=f"continue from {place} .*, and {again}"):
            results, errors = _stub_run(path, 1, step=step, resume=True)
        assert not errors, errors
        assert [results[rank][0][0] for rank in range(3)] == assignment
        repeated = f"{round_} {5 * round_} {0.5 * round_:.4f} {' '.join(map(str, assignment))}\n"
        assert f"seed: 3\n{repeated}{round_ + 1} {5 * round_ + 5} " in open(path).read()


def test_a_continued_run_draws_other_random_numbers_than_the_part_before_it(tmp_path):
    # Two replicas with one proton more on the second: the swap is always taken one way, and half of
    # the time the other way, so a hundred rounds are some thirty coin tosses.
    def swaps(round_):
        path = _written_log(tmp_path / f"from_{round_}.log", "0 0 0.0 0 1", f"{round_} {5 * round_} 0.0 0 1",
                            ladder=(4.0, 4.3))

        def body(comm):
            sim = _Stub(protons=1 - comm.rank, step=5 * round_)
            remd = PHReplicaExchange(sim, [4.0, 4.3], comm=comm, seed=3, exchangeLog=path,
                                     **({"resume": True} if round_ else {"overwrite": True}))
            remd.run(500)
            remd.close()
        assert not _run_as_ranks(2, body)[1]
        return loadExchangeLog(path).pHIndex[-101:, 0].tolist()

    made = [swaps(round_) for round_ in (0, 100, 200)]
    assert all(10 < sum(swapped) < 90 and swapped[0] == 0 for swapped in made)
    assert made[0] != made[1] and made[1] != made[2] and made[0] != made[2]
    assert swaps(100) == made[1]                                 # the seed and the round give the numbers


def test_files_from_long_after_the_end_of_the_log_are_said_to_be_of_another_run(tmp_path):
    # Rounds at steps 5 to 25. A run that stops at step 29 has made no other. One that has come to step
    # 30 has, so a log without it is an old copy, or another run's.
    path = str(tmp_path / "exchange.log")
    assert not _stub_run(path, 5)[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results, errors = _stub_run(path, 0, step=29, resume=True)
    assert not errors and results[0][0][2] == 5
    with pytest.warns(UserWarning, match=r"ends with round 5 at MD step 25, and this run starts at step 30, later than "
                                         r"the next round would have been. The replicas continue at the pH that round "
                                         r"5 left them at.") as said:
        results, errors = _stub_run(path, 1, step=30, resume=True)
    assert not errors and len(said) == 1 and said[0].filename == __file__
    assert [results[rank][0][0] for rank in range(3)] == _PATTERN[5]

    # The run before had another interval, or only the short one from its start to the first multiple.
    for rows, step in ((("0 0 0.0 0 1 2", "1 20 0.0 1 0 2"), 39), (("0 4 0.0 0 1 2", "1 5 0.0 1 0 2"), 9)):
        path = _written_log(tmp_path / "other.log", *rows)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert not _stub_run(path, 0, step=step, resume=True)[1]
        with pytest.warns(UserWarning, match="ends with round 1 at"):
            assert not _stub_run(path, 0, step=step + 1, resume=True)[1]


def test_rounds_that_were_made_again_are_left_out_of_the_round_trips(tmp_path):
    # Twelve rounds take every replica over the ladder and back twice. Continued from round 3, the
    # nine after it are another run's: a replica did not cross the ladder in them and again after.
    path = str(tmp_path / "exchange.log")
    assert not _stub_run(path, 12)[1]
    assert loadExchangeLog(path).roundTrips().tolist() == [2, 1, 2]
    with pytest.warns(UserWarning, match="continue from round 3 "):
        assert not _stub_run(path, 3, step=15, resume=True)[1]
    log = loadExchangeLog(path)
    assert log.rounds.tolist() == [*range(13), 3, 4, 5, 6]
    assert log.roundTrips().tolist() == [1, 0, 1]               # those of the six rounds of _PATTERN
    assert log.attempts()[0].tolist() == [7, 8]                 # all that were tried


def test_a_log_that_cannot_be_opened_stops_every_rank(tmp_path):
    path = str(tmp_path / "exchange.log")
    assert not _stub_run(path, 2)[1]

    def everywhere(errors, kind):
        return len(errors) == len(_LADDER) and all(isinstance(e, kind) for e in errors)

    # Only rank 0 touches the file, but all ranks must hear of it, or the others wait forever.
    assert everywhere(_stub_run(path, 2)[1], FileExistsError)
    assert len(loadExchangeLog(path)) == 3                     # and the log is left as it was
    assert everywhere(_stub_run(str(tmp_path / "none.log"), 2, resume=True)[1], FileNotFoundError)

    def other_ladder(comm):
        PHReplicaExchange(_Stub(), [2.0, 3.0, 5.0], comm=comm, exchangeLog=path, resume=True)
    errors = _run_as_ranks(3, other_ladder)[1]
    assert everywhere(errors, ValueError) and "not on 2, 3, 5" in str(errors[0])

    assert everywhere(_stub_run(path, 2, resume=True, overwrite=True)[1], ValueError)
    assert everywhere(_stub_run(None, 2, resume=True)[1], ValueError)
    assert not _stub_run(path, 1, overwrite=True)[1]
    assert len(loadExchangeLog(path)) == 2


def test_reading_tolerates_a_torn_last_line_but_no_other_damage(tmp_path):
    path = tmp_path / "exchange.log"
    head = "# Protonica pH replica exchange log, version 1\n# ladder: 1.0 2.5\n# seed: 4\n"
    path.write_text(head + "0 0 0.0000 0 1\n1 250 0.5000 1 0\n2 500 1.00")
    log = loadExchangeLog(str(path))
    assert isinstance(log, ExchangeLog) and list(log.rounds) == [0, 1] and list(log.ladder) == [1.0, 2.5]
    assert log.times.tolist() == [0.0, 0.5]

    path.write_text(head + "0 0 0.0000 0 1\n1 250 0.5000 1\n2 500 1.0000 0 1\n")
    with pytest.raises(ValueError, match="line 5"):
        loadExchangeLog(str(path))
    path.write_text(head + "0 0 0.0000 0 0\n")
    with pytest.raises(ValueError, match="round 0"):
        loadExchangeLog(str(path))
    path.write_text("round step\n0 0\n")
    with pytest.raises(ValueError, match="not a Protonica exchange log"):
        loadExchangeLog(str(path))
    path.write_text(head.replace("2.5", "2.5,") + "0 0 0.0000 0 1\n")
    with pytest.raises(ValueError, match="exchange.log, line 2: not a pH ladder: '# ladder: 1.0 2.5,'"):
        loadExchangeLog(str(path))
    path.write_text(head)                                        # a run that never started
    log = loadExchangeLog(str(path))
    assert len(log) == 0 and log.roundTrips().sum() == 0 and log.attempts()[0].tolist() == [0]


def test_a_log_without_a_ladder_or_without_rounds_is_said_to_be(tmp_path, capsys):
    path = tmp_path / "exchange.log"
    magic = "# Protonica pH replica exchange log, version 1\n"
    path.write_text(magic + "# seed: 4\n0 0 0.0000 0 1\n")
    with pytest.raises(ValueError, match="an unknown number of replicas"):
        loadExchangeLog(str(path))
    path.write_text(magic + "# seed: 4\n")
    with pytest.raises(ValueError, match="does not name its pH ladder"):
        loadExchangeLog(str(path))

    # The ladder but no round: nothing to continue from, and no step has a pH in it.
    path.write_text(magic + "# ladder: 2.0 3.0 4.0\n# seed: 3\n")
    log = loadExchangeLog(str(path))
    with pytest.raises(ValueError, match="holds no round"):
        log.indexAt(5)
    errors = _stub_run(str(path), 2, resume=True)[1]
    assert len(errors) == len(_LADDER) and all("no round to continue from" in str(e) for e in errors)
    assert main([str(path)]) == 0
    assert "0 rounds of swaps" in capsys.readouterr().out

    # One replica: a ladder without pairs, over which no round trip is possible.
    path.write_text(magic + "# ladder: 4.0\n# seed: 3\n0 0 0.0000 0\n1 5 0.0100 0\n")
    log = loadExchangeLog(str(path))
    assert log.attempts()[0].tolist() == [] and log.acceptance.tolist() == []
    assert log.roundTrips().tolist() == [0] and log.indexAt(3).tolist() == [0]
    assert main([str(path)]) == 0


def test_command_line_prints_acceptance_and_round_trips(tmp_path, capsys):
    path = str(tmp_path / "exchange.log")
    assert not _stub_run(path, 12)[1]
    assert main([path]) == 0
    printed = capsys.readouterr().out
    assert "3 replicas · pH 2, 3, 4 · 12 rounds of swaps · steps 0 to 60" in printed
    assert "pH 2 / 3" in printed and "(6 of 6)" in printed
    assert "round trips" in printed and "in all" in printed
    assert main([str(tmp_path / "none.log")]) == 1
    assert "error:" in capsys.readouterr().err

    # Continued from round 8, two more: 14 rounds were made, and the one it went on from is no other.
    with pytest.warns(UserWarning, match="continue from round 8 "):
        assert not _stub_run(path, 2, step=40, resume=True)[1]
    assert main([path]) == 0
    printed = capsys.readouterr().out
    assert "14 rounds of swaps · steps 0 to 50" in printed and "(7 of 7)" in printed


# ---------------------------------------------------------------------------
# A run for an amount of clock time, and the files the next one continues from
# ---------------------------------------------------------------------------

@pytest.fixture
def clock(monkeypatch):
    """The clock of the replicas, ``tick`` seconds later each time it is read; ``passed`` can be moved by a
    test. Only replica 0 may read it: two clocks would let the replicas stop at different rounds."""
    class Clock:
        tick, passed, reads = 10.0, 0.0, 0

        def read(self):
            assert threading.current_thread().name == "rank 0", "a replica reads a clock of its own"
            now = self.passed
            self.passed, self.reads = now + self.tick, self.reads + 1
            return now

    clock = Clock()
    monkeypatch.setattr(replica_exchange, "_monotonic", clock.read)
    return clock


class _Saving(_Stub):
    """A stand-in that keeps the steps it ran to and the steps it saved at."""

    def __init__(self, **options):
        super().__init__(**options)
        self.ran, self.saved = [], []

    def run(self, steps):
        super().run(steps)
        self.ran.append(self.currentStep)

    def saveCheckpoint(self, file):
        self.saved.append(self.currentStep)
        super().saveCheckpoint(file)


def _clock_run(folder, *args, step=0, **options):
    """Three replicas that run for a clock time, each with the files ``replica_<rank>.chk`` and
    ``.xml``; ``args`` and ``options`` are those of runForClockTime()."""
    def body(comm):
        sim = _Saving(step=step)
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3, exchangeLog=str(folder / "exchange.log"),
                                 exchangeInterval=10, overwrite=True)
        try:
            remd.runForClockTime(*args, checkpointFile=folder / f"replica_{comm.rank}.chk",
                                 stateFile=str(folder / f"replica_{comm.rank}.xml"), **options)
        finally:
            remd.close()
        return sim, remd
    return _run_as_ranks(len(_LADDER), body)


SECOND = 1.0 / 3600.0                                          # a bare number is in hours, as in OpenMM


@pytest.mark.parametrize("seconds, tick, rounds", [
    (35.0, 10.0, 4),                                           # read at 10, 20, 30 and 40 s
    (40.0, 10.0, 4),                                           # 40 s have passed: that is the time
    (40.1, 10.0, 5),
    (1e-3, 10.0, 1),                                           # any time at all is one block
    (0.0, 10.0, 0),
])
def test_the_replicas_run_for_a_clock_time_and_stop_after_one_round(tmp_path, clock, seconds, tick, rounds):
    clock.tick = tick
    results, errors = _clock_run(tmp_path, seconds * unit.second, step=37)
    assert not errors, errors
    steps = [40 + 10 * block for block in range(rounds)]       # to the multiples, from wherever it stood
    log = loadExchangeLog(str(tmp_path / "exchange.log"))
    assert log.steps.tolist() == [37, *steps] and log.pHIndex.tolist() == _PATTERN[:rounds + 1]
    assert clock.reads == rounds + 1                           # at the call and once a round
    for rank, (sim, remd) in results.items():
        assert sim.ran == steps and remd._round == rounds
        # Saved once, at the end, after the round: the step and the pH the log has last.
        assert sim.saved == steps[-1:]
        for name in (f"replica_{rank}.chk", f"replica_{rank}.xml"):
            if rounds:
                assert (tmp_path / name).read_text() == f"{steps[-1]} {_LADDER[log.pHIndex[-1, rank]]}"
            else:
                assert not (tmp_path / name).exists()          # nothing ran, so nothing is written
    assert not list(tmp_path.glob("*.new"))


@pytest.mark.parametrize("seconds, every, saved", [
    (55, 15, [20, 40, 60]),                                    # at 20, 40 and 60 s, the last of which is the end;
    (65, 15, [20, 40, 60, 70]),                                # and at an end that is not
    (55, 20, [20, 40, 60]),                                    # 20 s have passed: that is the interval
])
def test_the_files_are_written_every_so_often_and_at_the_end(tmp_path, clock, seconds, every, saved):
    results, errors = _clock_run(tmp_path, seconds * SECOND, checkpointInterval=every * unit.second)
    assert not errors, errors
    assert all(sim.saved == saved for sim, _remd in results.values())
    # Counted from the reading that found one due, not from when it was: 20 + 15 is 40, not 30.


def test_the_clock_starts_at_the_call_of_replica_0(tmp_path, clock):
    # The time replica 0 waits for one that is late is part of the job's. One block runs all the same.
    def body(comm):
        sim = _Saving()
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3)
        if comm.rank == 1:
            until = time.monotonic() + 20.0
            while not clock.reads and time.monotonic() < until:        # until replica 0 has called it
                time.sleep(0.001)
            clock.passed += 1000.0
        remd.runForClockTime(500 * unit.second)
        return sim

    results, errors = _run_as_ranks(3, body)
    assert not errors, errors
    assert [results[rank].ran for rank in range(3)] == [[5]] * 3 and clock.reads == 2


def test_the_clock_is_read_after_the_round(tmp_path, clock, monkeypatch):
    # The replicas wait for each other in a round, for the slowest of them. That is time of the job's.
    waited = _Stub.getTotalProtons

    def late(self):
        if threading.current_thread().name == "rank 0":
            clock.passed += 1000.0
        return waited(self)

    monkeypatch.setattr(_Stub, "getTotalProtons", late)
    results, errors = _clock_run(tmp_path, 500 * unit.second)
    assert not errors and all(sim.ran == [10] for sim, _remd in results.values())


def test_the_times_of_replica_0_count(tmp_path, clock):
    # A script gives what is left of its job, which comes out a little different on every replica:
    # replicas that each went by their own number would not make the same rounds.
    def run(times, every):
        def body(comm):
            sim = _Saving()
            remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3)
            remd.runForClockTime(times[comm.rank] * unit.second, tmp_path / f"replica_{comm.rank}.chk",
                                 checkpointInterval=every[comm.rank] and every[comm.rank] * unit.second)
            return sim
        results, errors = _run_as_ranks(3, body)
        assert not errors, errors
        assert len({tuple(sim.ran) for sim in results.values()}) == 1
        assert len({tuple(sim.saved) for sim in results.values()}) == 1
        return results[0].ran, results[0].saved

    assert run([35, 5, 500], [None, 10, 20]) == ([5, 10, 15, 20], [20])
    assert run([35, 0, 0], [15, None, None]) == ([5, 10, 15, 20], [10, 20])
    assert run([0, 500, 500], [None] * 3) == ([], [])


@pytest.mark.parametrize("differing, said", [
    (dict(time=[1.0, -1.0, 1.0]), "replica 1: time has to be a clock time of zero or more"),
    (dict(time=[1.0, 1.0, float("nan")]), "replica 2: time has to be a clock time of zero or more"),
    (dict(time=[1.0, 1.0 * unit.kelvin, 1.0]), "replica 1: time"),
    (dict(checkpointInterval=[1.0, 0.0, 1.0]), "replica 1: checkpointInterval has to be a clock time above zero"),
    (dict(checkpointFile=["0.chk", "none/1.chk", "2.chk"]), "replica 1: FileNotFoundError: checkpointFile is"),
    (dict(checkpointFile=["0.chk", None, None]), r"checkpointFile is given on some replicas and not on others "
                                                 r".not on replica 1, 2."),
    (dict(checkpointFile=["0.chk", "1.chk", "2.chk"], stateFile=[None, "1.xml", "2.xml"]),
     r"stateFile is given on some replicas and not on others .not on replica 0."),
    (dict(checkpointFile=["one.chk"] * 3), r"the checkpointFile of replica 0 and the checkpointFile of replica 1 would "
                                           r"both be written to '.*one.chk'.*Give every replica files of its own, "
                                           r"f\"replica_\{comm.rank\}.chk\""),
    (dict(checkpointFile=["one.chk", "folder/../one.chk", "2.chk"]), "would both be written to '.*one.chk'"),
    (dict(checkpointFile=["0.chk", "1.chk", "2.chk"], stateFile=["0.xml", "0.chk", "2.xml"]),
     "the checkpointFile of replica 0 and the stateFile of replica 1 would both be written to '.*0.chk'"),
    (dict(checkpointFile=["0.chk", "1.chk", "2.chk"], stateFile=["0.chk", "1.xml", "2.xml"]),
     "replica 0: checkpointFile and stateFile are the same file"),
    # A file is written as <file>.new first, which is a place that no other may have either.
    (dict(checkpointFile=["0.chk", "0.chk.new", "2.chk"]),
     "the checkpointFile of replica 0 and the checkpointFile of replica 1 would both be written to '.*0.chk.new'"),
    (dict(checkpointFile=["0.chk", "1.chk", "2.chk"], stateFile=["0.xml", "1.xml", "2.chk.new"]),
     "the checkpointFile of replica 2 and the stateFile of replica 2 would both be written to '.*2.chk.new'"),
    (dict(checkpointFile=["0.chk", "1.chk", "0.xml.new"], stateFile=["0.xml", "1.xml", "2.xml"]),
     "the stateFile of replica 0 and the checkpointFile of replica 2 would both be written to '.*0.xml.new'"),
    # What a killed job left under that name is written over, if it can be.
    (dict(checkpointFile=["0.chk", "left", "2.chk"]), "replica 1: PermissionError: checkpointFile is written as "
                                                      "'.*left.new' first, and what has that name now cannot be"),
    (dict(checkpointFile=["0.chk", "1.chk", "2.chk"], stateFile=["0.xml", "1.xml", "a_folder"]),
     "replica 2: PermissionError: stateFile is written as '.*a_folder.new' first"),
    (dict(checkpointFile=["open", "1.chk", "2.chk"]), "replica 0: checkpointFile has to be the name of a file, not an "
                                                      "open one"),
    # And what run() refuses.
    (dict(step=[0, 5, 0]), r"step counts \[0, 5, 0\]"),
    (dict(exchangeInterval=[12, 12, 12]), "replica 0: exchangeInterval .12. has to be a multiple"),
])
def test_a_run_for_clock_time_that_cannot_be_made_is_refused_by_all(tmp_path, clock, differing, said):
    def of(name, rank, default=None):
        return differing.get(name, [default] * 3)[rank]

    (tmp_path / "folder").mkdir()
    (tmp_path / "a_folder.new").mkdir()
    (tmp_path / "left.new").write_text("left")
    (tmp_path / "left.new").chmod(0o444)

    def body(comm):
        def place(name):
            file = of(name, comm.rank)
            if file == "open":
                return open(tmp_path / "opened.chk", "wb")
            return None if file is None else tmp_path / file
        sim = _Saving(step=of("step", comm.rank, 0))
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3,
                                 exchangeInterval=of("exchangeInterval", comm.rank))
        with pytest.raises(ValueError, match=said):
            remd.runForClockTime(of("time", comm.rank, 1.0), place("checkpointFile"), place("stateFile"),
                                 of("checkpointInterval", comm.rank))
        return sim

    results, errors = _run_as_ranks(3, body)
    assert not errors, errors
    assert [sim.ran for sim in results.values()] == [[]] * 3
    assert {file.name for file in tmp_path.rglob("*")} <= {"folder", "opened.chk", "a_folder.new", "left.new"}


def test_what_a_killed_job_left_is_written_over(tmp_path, clock):
    for rank in range(3):
        (tmp_path / f"replica_{rank}.chk.new").write_text("a part of a checkpoint that is longer than the new one")
    results, errors = _clock_run(tmp_path, 5 * SECOND)
    assert not errors, errors
    assert _contents(tmp_path) == {f"replica_{rank}.{kind}": f"10 {_LADDER[_PATTERN[1][rank]]}"
                                   for rank in range(3) for kind in ("chk", "xml")}


def test_a_replica_that_calls_the_other_run_is_told(tmp_path, clock):
    def body(comm):
        sim = _Saving()
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3)
        with pytest.raises(ValueError, match=r"do not agree on the run .by replica: steps to run \[None, 20, None\]"):
            remd.run(20) if comm.rank == 1 else remd.runForClockTime(1.0)
        return sim.ran

    results, errors = _run_as_ranks(3, body)
    assert not errors and list(results.values()) == [[]] * 3


def _contents(folder):
    return {file.name: file.read_text() for file in folder.iterdir() if file.name != "exchange.log"}


@pytest.mark.parametrize("error, said", [
    (OSError(errno.ENOSPC, "No space left on device"), "OSError: [Errno 28] No space left on device"),
    (mm.OpenMMException("Called getState() on a Context which is gone"),
     "OpenMMException: Called getState() on a Context which is gone")], ids=["a full disk", "OpenMM"])
@pytest.mark.parametrize("removable", [True, False])
def test_a_replica_that_cannot_write_its_file_leaves_every_file_as_it_was(tmp_path, clock, monkeypatch, error, said,
                                                                          removable):
    # The disk is full when replica 1 writes its state the second time, after its checkpoint: a part
    # of it is written. All replicas have to hear of it, and the files of the first time stay.
    written = _Stub.saveState

    def full(self, file):
        if threading.current_thread().name == "rank 1" and self.currentStep == 40:
            file.write("4")
            raise error
        written(self, file)

    monkeypatch.setattr(_Stub, "saveState", full)
    if not removable:                                           # the parts stay, and that is not what is told
        monkeypatch.setattr(os, "remove", _refuse_removal(os.remove))
    results, errors = _clock_run(tmp_path, 1000 * SECOND, checkpointInterval=15 * SECOND)
    assert not results and len(errors) == 3
    for raised in errors:
        assert isinstance(raised, OSError)
        assert str(raised) == (f"The files to continue from could not be written (replica 1: {said}). Those written "
                               f"before them are as they were.")
    held = loadExchangeLog(str(tmp_path / "exchange.log")).pHIndex[2]
    assert {name: text for name, text in _contents(tmp_path).items() if removable or not name.endswith(".new")} == {
        f"replica_{rank}.{kind}": f"20 {_LADDER[held[rank]]}" for rank in range(3) for kind in ("chk", "xml")}


def _refuse_removal(remove):
    def refused(path, **options):
        if str(path).endswith(".new"):
            raise PermissionError(errno.EACCES, "Permission denied")
        remove(path, **options)
    return refused


def test_a_log_that_cannot_be_put_on_the_disk_keeps_the_files_of_the_time_before(tmp_path, clock, monkeypatch):
    # The files would be of a round that the log may turn out not to have.
    sync, synced = os.fsync, []

    def full(handle):
        if threading.current_thread().name == "rank 0":
            synced.append(handle)
            if len(synced) == 4:                               # the log and two files at step 20, and the log at 40
                raise OSError(errno.EIO, "Input/output error")
        sync(handle)

    monkeypatch.setattr(os, "fsync", full)
    results, errors = _clock_run(tmp_path, 1000 * SECOND, checkpointInterval=15 * SECOND)
    assert not results and len(errors) == 3
    assert all("could not be written (replica 0: OSError: [Errno 5] Input/output error)" in str(e) for e in errors)
    assert len(_contents(tmp_path)) == 6 and all(text.startswith("20 ") for text in _contents(tmp_path).values())


def test_a_file_that_cannot_take_its_place_is_told_to_all(tmp_path, clock, monkeypatch):
    # Every file is complete, and replica 2's checkpoint cannot be renamed. The others' have been, so
    # its own stays beside, where the message says it is.
    rename = os.replace

    def refused(source, target):
        if str(target).endswith("replica_2.chk"):
            raise PermissionError(errno.EACCES, "Permission denied")
        rename(source, target)

    monkeypatch.setattr(os, "replace", refused)
    results, errors = _clock_run(tmp_path, 5 * SECOND)
    assert not results and len(errors) == 3
    for error in errors:
        assert isinstance(error, OSError) and "replica 2: PermissionError: [Errno 13] Permission denied" in str(error)
        assert "could not all take their places" in str(error) and "still called '<file>.new'" in str(error)
    assert set(_contents(tmp_path)) == {"replica_0.chk", "replica_0.xml", "replica_1.chk", "replica_1.xml",
                                        "replica_2.chk.new", "replica_2.xml.new"}


def test_the_files_take_their_places_when_all_are_on_the_disk(tmp_path, clock, monkeypatch):
    # In this order: the exchange log, which has to know the round, the new files, and the renaming,
    # which no replica may begin before the last one has written.
    done, sync, rename = [], os.fsync, os.replace

    def synced(handle):
        name = os.path.basename(os.readlink(f"/proc/self/fd/{handle}")) if os.path.isdir("/proc/self/fd") else "a file"
        assert os.fstat(handle).st_size > 0, "synced before its text was handed to the system"
        done.append((threading.current_thread().name, "synced", name))
        sync(handle)

    def renamed(source, target):
        done.append((threading.current_thread().name, "renamed", os.path.basename(target)))
        rename(source, target)

    monkeypatch.setattr(os, "fsync", synced)
    monkeypatch.setattr(os, "replace", renamed)
    assert not _clock_run(tmp_path, 5 * SECOND)[1]
    kinds = [what for _rank, what, _name in done]
    assert kinds == ["synced"] * 7 + ["renamed"] * 6           # the log and two files of three replicas
    first = [name for rank, _what, name in done if rank == "rank 0"][:3]
    if os.path.isdir("/proc/self/fd"):
        assert first == ["exchange.log", "replica_0.chk.new", "replica_0.xml.new"]


def test_a_run_without_files_writes_none_and_needs_none(tmp_path, clock):
    def body(comm):
        sim = _Saving()
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3)
        remd.runForClockTime(25 * SECOND, checkpointInterval=5 * SECOND)
        return sim.ran, sim.saved

    results, errors = _run_as_ranks(3, body)
    assert not errors and set(map(str, results.values())) == {"([5, 10, 15], [])"}
    assert not list(tmp_path.iterdir())


def test_replicas_whose_files_are_of_two_steps_are_refused(tmp_path, clock):
    # A job that is killed while the files take their places leaves some of them behind, here that of
    # replica 0, which reads the log. The replicas are told before they run. The log is not changed
    # by that, so that they go on from its last round when the file that was left has its name.
    assert not _clock_run(tmp_path, 25 * SECOND, checkpointInterval=15 * SECOND)[1]     # saved at 20 and 30
    path = str(tmp_path / "exchange.log")
    before = open(path).read()

    def body(steps):
        def replica(comm):
            sim = _Saving(step=steps[comm.rank])
            remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=3, exchangeLog=path, exchangeInterval=10,
                                     resume=True)
            try:
                remd.runForClockTime(5 * SECOND)
            finally:
                remd.close()                # as the end of a job does, with what is still to be written
            return remd.pHIndex
        return replica

    with pytest.warns(UserWarning, match="continue from round 2 .MD step 20."):
        errors = _run_as_ranks(3, body([20, 30, 30]))[1]
    assert len(errors) == 3 and all("step counts [20, 30, 30]" in str(error) for error in errors)
    assert open(path).read() == before
    results, errors = _run_as_ranks(3, body([30, 30, 30]))
    assert not errors, errors
    log = loadExchangeLog(path)
    assert log.steps.tolist() == [0, 10, 20, 30, 40] and log.pHIndex.tolist() == _PATTERN[:5]
    assert open(path).read().startswith(before + "# resumed after round 3 at MD step 30, ")


def test_a_job_that_is_killed_is_continued_from_its_last_files(tmp_path, clock):
    # Real simulations: two are run for a clock time and saved on the way, go on, and are "killed".
    # New ones load the files and continue at the pH of the round the files are of.
    # OpenMM's XML serializer is not safe to call from the threads that stand in for the ranks here.
    ladder, path, xml = [3.0, 4.0], str(tmp_path / "exchange.log"), threading.Lock()

    def started(comm, **options):
        sim = _replica()
        save = sim.saveState

        def saved(file):
            with xml:
                save(file)

        sim.saveState = saved
        return sim, lambda: PHReplicaExchange(sim, ladder, comm=comm, seed=7, exchangeInterval=4, exchangeLog=path,
                                              **options)

    def first(comm):
        sim, remd = started(comm)
        remd = remd()
        remd.runForClockTime(35 * SECOND, tmp_path / f"replica_{comm.rank}.chk", tmp_path / f"replica_{comm.rank}.xml")
        at = (sim.currentStep, sim.pH, sim.protonation.getStateVector(),
              sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        remd.run(20)                                           # and is killed: this is in no file
        remd.close()
        return at

    results, errors = _run_as_ranks(2, first)
    assert not errors, errors
    assert loadExchangeLog(path).steps.tolist() == [4 * r for r in range(10)]

    def second(kind):
        def body(comm):
            sim, remd = started(comm, resume=True)
            with xml:
                (sim.loadCheckpoint if kind == "chk" else sim.loadState)(str(tmp_path / f"replica_{comm.rank}.{kind}"))
            remd = remd()
            at = (sim.currentStep, sim.pH, sim.protonation.getStateVector(),
                  sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer))
            remd.runForClockTime(15 * SECOND)
            remd.close()
            return at, sim.currentStep
        return body

    for kind in ("chk", "xml"):
        with pytest.warns(UserWarning, match="continue from round 4 .MD step 16."):
            continued, errors = _run_as_ranks(2, second(kind))
        assert not errors, errors
        for rank in range(2):
            (step, pH, states, positions), end = continued[rank]
            assert (step, pH, states, end) == (16, results[rank][1], results[rank][2], 24)
            assert np.allclose(positions, results[rank][3], atol=1e-12 if kind == "chk" else 1e-9)


def test_exchange_log_agrees_with_what_the_replicas_logged(tmp_path):
    table = ReferenceEnergies({"AS4": -141.0})
    path = str(tmp_path / "exchange.log")

    def body(comm):
        system, topology, positions, sites = _vacuum_compound("AS4")
        sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites,
                            platform=REFERENCE, engine=HybridGBEngine(relaxationSteps=2),
                            referenceEnergies=table, titrationInterval=2)
        sim.context.setPositions(positions)
        sim.context.setVelocitiesToTemperature(sim.temperature)
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=99, exchangeLog=path)
        reporter = ProtonationReporter(tmp_path / f"replica_{comm.rank}.pro", 2, sync=False)
        sim.reporters.append(reporter)
        remd.run(60)
        reporter.close()
        remd.close()
        return remd

    results, errors = _run_as_ranks(len(_LADDER), body)
    assert not errors, errors
    log = loadExchangeLog(path)
    assert list(log.steps) == [2 * r for r in range(31)]
    assert log.times == pytest.approx([0.004 * r for r in range(31)])
    attempted, accepted = log.attempts()
    assert np.array_equal(attempted, results[0].numAttempted)
    assert np.array_equal(accepted, results[0].numAccepted)
    # The record of step 2c is written before the sweep and the round of that step: at the pH the
    # replica held since round c - 1.
    for r in range(len(_LADDER)):
        records = loadLog(str(tmp_path / f"replica_{r}.pro"))["records"]
        assert [rec["pH"] for rec in records] == list(log.pH[:30, r])
        assert [rec["pH"] for rec in records] == list(log.ladder[log.indexAt(
            [rec["step"] for rec in records])[:, r]])


# ---------------------------------------------------------------------------
# The run as a whole: what a replica does between two rounds, and what stops all of them
# ---------------------------------------------------------------------------

def _replica():
    """One aspartate in vacuum on the hybrid engine, with a sweep every two steps, ready to run."""
    table = ReferenceEnergies({"AS4": -141.0})
    system, topology, positions, sites = _vacuum_compound("AS4")
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        engine=HybridGBEngine(relaxationSteps=2), referenceEnergies=table,
                        titrationInterval=2)
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(sim.temperature)
    return sim


def test_a_replica_sweeps_at_its_own_cadence_and_before_the_round_of_its_step(tmp_path):
    # Between two rounds a replica runs as its simulation does, with a sweep at every multiple of
    # titrationInterval, and where a round falls on such a step the sweep is made at the pH the
    # replica held before the round.
    ladder = [2.0, 3.0, 4.0]

    def body(comm):
        sim = _replica()
        remd = PHReplicaExchange(sim, ladder, comm=comm, seed=99, exchangeInterval=4,
                                 exchangeLog=str(tmp_path / "exchange.log"))
        swept, sweep = [], sim.titration.runNCMCStage

        def recorded(*args, **kwargs):
            swept.append((int(sim.currentStep), sim.pH))
            return sweep(*args, **kwargs)

        sim.titration.runNCMCStage = recorded
        remd.run(80)
        remd.close()
        return swept

    results, errors = _run_as_ranks(len(ladder), body)
    assert not errors, errors
    exchanges = loadExchangeLog(str(tmp_path / "exchange.log"))
    assert exchanges.attempts()[1].sum() > 0                   # or the order would not show
    steps = list(range(2, 81, 2))
    held = exchanges.indexAt(steps)                            # from before the round at a step
    for rank in range(3):
        assert [step for step, _ in results[rank]] == steps    # a sweep every titrationInterval
        assert [pH for _, pH in results[rank]] == [ladder[k] for k in held[:, rank]]


@pytest.mark.parametrize("kind, by", [("protonation", "steps"), ("frames", "steps"), ("protonation", "clock time")])
def test_a_reporter_that_cannot_open_its_log_stops_every_replica_before_the_run(tmp_path, kind, by):
    # A reporter opens its log when it is first asked for its next report. Left to the run, a
    # replica whose reporter cannot would raise alone, and the others would wait for it at the
    # next round for as long as the job lasts.
    from openmm import app
    from protonica.reporters import FrameLogReporter
    (tmp_path / "there").mkdir()
    sims = {}

    def reporter(rank, folder):
        if kind == "protonation":
            return ProtonationReporter(tmp_path / folder / f"replica_{rank}.pro", 2, sync=False)
        return FrameLogReporter(app.XTCReporter(str(tmp_path / f"replica_{rank}.xtc"), 2),
                                tmp_path / folder / f"replica_{rank}.frames.pro")

    def body(comm):
        sim = sims[comm.rank] = _replica()
        remd = PHReplicaExchange(sim, _LADDER, comm=comm, seed=99)
        # Every reporter is asked, not the first alone and not the last: the one that cannot is
        # the second of three.
        sound = ProtonationReporter(tmp_path / "there" / f"sound_{comm.rank}.pro", 2, sync=False)
        after = ProtonationReporter(tmp_path / "there" / f"after_{comm.rank}.pro", 2, sync=False)
        sim.reporters += [sound, reporter(comm.rank, "not_there" if comm.rank == 1 else "there"), after]
        try:
            remd.run(4) if by == "steps" else remd.runForClockTime(1 * unit.second)
        except ValueError as error:
            refused = (str(error), sim.currentStep)
        # With a log that can be written, the replicas run: the refusal left nothing behind.
        if comm.rank == 1:
            sim.reporters[:] = [sound, reporter(comm.rank, "there"), after]
        remd.run(4)
        return refused

    results, errors = _run_as_ranks(len(_LADDER), body)
    assert not errors, errors
    for rank in range(3):
        said, step = results[rank]
        assert said.startswith("The replicas cannot run: replica 1: FileNotFoundError: ") and "not_there" in said
        assert step == 0 and sims[rank].currentStep == 4
    name = "replica_{}.pro" if kind == "protonation" else "replica_{}.frames.pro"
    for rank in range(3):
        assert [r["step"] for r in loadLog(str(tmp_path / "there" / name.format(rank)))["records"]] == [2, 4]


# ---------------------------------------------------------------------------
# What the replicas have to share: everything but the pH
# ---------------------------------------------------------------------------

def _single(res="AS4", temperature=300.0, waters=0, energy=-141.0, pKa=None, proton=None, table=True):
    """One residue in vacuum on the hybrid engine, with what the replicas are compared in."""
    system, topology, positions, sites = _vacuum_compound(res)
    for _ in range(waters):                                     # a particle more, which nothing acts on
        system.addParticle(0.0)
        [force for force in system.getForces() if isinstance(force, mm.NonbondedForce)][0].addParticle(0.0, 0.1, 0.0)
        topology.addAtom("X", None, topology.addResidue("X", topology.addChain()))
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(langevinTemperature=temperature * unit.kelvin), sites,
                        platform=REFERENCE, engine=HybridGBEngine(relaxationSteps=2),
                        referenceEnergies=ReferenceEnergies(
                            {"AS4": energy, "GL4": -140.0, "LYS": 7.0, "HIP": {"HD1": -12.0, "HE2": -9.0}}
                            if table else {}))
    if pKa is not None:
        sim.setReferencePKa(res, pKa, proton=proton)
    return sim


@pytest.mark.parametrize("other, said", [
    ({"res": "GL4"}, "titration sites, site 0: AS4 of residue index 1 and GL4 of residue index 1"),
    ({"temperature": 310.0}, "temperature, in K: 300.0 and 310.0"),
    ({"energy": -140.5}, "reference energies (kJ/mol), AS4 HD11: -141.0 and -140.5"),
    ({"pKa": 4.5}, "pKa values, AS4 HD11: 4.0 and 4.5"),
], ids=["sites", "temperature", "energy", "pKa"])
def test_replicas_that_sample_other_ensembles_are_refused_on_every_rank(tmp_path, other, said):
    path = tmp_path / "exchange.log"
    results, errors = _run_as_ranks(3, lambda comm: PHReplicaExchange(
        _single(**(other if comm.rank == 2 else {})), _LADDER, comm=comm, exchangeLog=str(path)))
    assert not results and len(errors) == 3 and all(isinstance(error, ValueError) for error in errors)
    assert {str(error).partition(". What is known")[0] for error in errors} == {
        f"Replicas 0 and 2 do not sample the same ensemble ({said})"}
    assert not path.exists()                                     # no run was begun


def test_replicas_that_were_heated_apart_do_not_swap():
    # The temperature is the integrator's, so a script may change it after the replicas were compared.
    def body(comm):
        remd = PHReplicaExchange(_single(), [3.0, 4.0], comm=comm)
        integrator = remd.simulation.compoundIntegrator.getIntegrator(0)
        remd.exchange()                                          # (an even round has a pair to try, an odd one none)
        remd.exchange()
        integrator.setTemperature((300 + 10 * comm.rank) * unit.kelvin)
        with pytest.raises(ValueError, match=r"^Replicas 0 and 1 are at different temperatures \(300\.0 and 310\.0 K\)"):
            remd.exchange()
        refused = int(remd.numAttempted.sum())                   # nothing was tried
        integrator.setTemperature(310 * unit.kelvin)             # the same on both, whatever it is
        remd.exchange()
        return refused, int(remd.numAttempted.sum())

    results, errors = _run_as_ranks(2, body)
    assert not errors and results == {0: (1, 2), 1: (1, 2)}, errors


def test_a_replica_that_was_heated_by_itself_stops_every_replica_before_the_run():
    # The hybrid engine refuses another temperature than its own in its next sweep, so this replica would
    # raise in the middle of the run, and the others would wait for it in the round.
    def body(comm):
        remd = PHReplicaExchange(_single(), _LADDER, comm=comm)
        if comm.rank == 2:
            remd.simulation.integrator.getIntegrator(0).setTemperature(310 * unit.kelvin)
        for call in (lambda: remd.run(100), lambda: remd.runForClockTime(1.0), remd.exchange):
            with pytest.raises(ValueError, match=r"^Replicas 0 and 2 are at different temperatures \(300\.0 and 310\.0 K\)"):
                call()
        return remd.simulation.currentStep, int(remd.numAttempted.sum())

    results, errors = _run_as_ranks(3, body)
    assert not errors and results == {0: (0, 0), 1: (0, 0), 2: (0, 0)}, errors


def test_the_pka_is_compared_for_each_proton():
    # A histidine has two. Asked for without the proton, a site with two values has no one answer.
    def body(comm):
        return PHReplicaExchange(_single("HIP", pKa=7.5 if comm.rank else 7.0, proton="HE2"), [3.0, 4.0], comm=comm)

    results, errors = _run_as_ranks(2, body)
    assert not results and len(errors) == 2
    assert all("(pKa values, HIP HE2: 7.0 and 7.5)" in str(error) for error in errors), errors


def test_replicas_that_differ_in_nothing_that_matters_are_taken():
    # A temperature that was computed, 25 + 273.15 say, is off in its last digits; a residue that has no
    # reference energy yet, as in a calibration, has nothing to compare.
    def body(comm):
        return PHReplicaExchange(_single(temperature=300.0 + 1e-10 * comm.rank, table=False), [3.0, 4.0], comm=comm).pH

    results, errors = _run_as_ranks(2, body)
    assert not errors and results == {0: 3.0, 1: 4.0}, errors


def test_sites_that_differ_in_their_atoms_only_are_other_sites():
    # The residues are the same, and a state of one replica would be put on other atoms of the next.
    def body(comm):
        sim = _single()
        if comm.rank == 1:
            changeAtoms(sim.titrationSites[0], lambda _state, place, atom: replace(atom, index=atom.index + (place == 0)))
        return PHReplicaExchange(sim, [3.0, 4.0], comm=comm)

    results, errors = _run_as_ranks(2, body)
    assert not results and all("the atoms and the states of the sites, as a number" in str(e) for e in errors), errors


def test_another_number_of_particles_is_said_once_and_runs(tmp_path):
    # Each replica that solvates its own structure may end with another number of waters. The exchange is
    # right all the same; it is the trajectory of one pH that cannot be put together from them.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results, errors = _run_as_ranks(3, lambda comm: PHReplicaExchange(
            _single(waters=1 if comm.rank == 1 else 0), _LADDER, comm=comm).pH)
    assert not errors and results == {0: 2.0, 1: 3.0, 2: 4.0}
    said = [str(warning.message) for warning in caught if "not the same system" in str(warning.message)]
    assert len(said) == 1 and said[0].startswith("Replicas 0 and 1 are not the same system (number of particles, in all: ")


def test_a_value_that_no_site_asks_for_is_not_compared():
    # The table of one replica has another energy for a residue that is not titrated here.
    def body(comm):
        sim = _single()
        if comm.rank == 1:
            sim.titration.referenceEnergies.setReferenceEnergy("GL4", 0.0)
            sim.titration.pKaMap["residues"]["LYS"]["default"] = 1.0
        return PHReplicaExchange(sim, [3.0, 4.0], comm=comm).pH

    results, errors = _run_as_ranks(2, body)
    assert not errors and results == {0: 3.0, 1: 4.0}, errors


# ---------------------------------------------------------------------------
# A GPU for every replica
# ---------------------------------------------------------------------------

def _gpus(count, name="CUDA"):
    return [(name, [{"DeviceIndex": str(place)} for place in range(count)])]


def _indices(everyone):
    name, devices, _remark = replica_exchange._assignDevices(everyone)
    assert name == "CUDA" and all(set(device) == {"DeviceIndex"} for device in devices)
    return [int(device["DeviceIndex"]) for device in devices]


def test_the_replicas_on_a_node_take_its_gpus_in_turn():
    # Node after node, or a rank on each in turn, as launchers do it.
    assert _indices([(node, "", _gpus(4)) for node in "aaaabbbb"]) == [0, 1, 2, 3, 0, 1, 2, 3]
    assert _indices([(node, "", _gpus(4)) for node in "abababab"]) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert _indices([(node, "", _gpus(8)) for node in "aaab"]) == [0, 1, 2, 0]         # some stay free
    # The launcher shows all of them the same part of the node.
    assert _indices([("a", "CUDA_VISIBLE_DEVICES=4,5", _gpus(2))] * 2) == [0, 1]
    # It shows each its own, one or two, of which a replica takes the first.
    assert _indices([("a", f"CUDA_VISIBLE_DEVICES={place}", _gpus(1)) for place in range(4)]) == [0, 0, 0, 0]
    assert _indices([("a", f"CUDA_VISIBLE_DEVICES={place},{place + 1}", _gpus(2)) for place in (0, 2, 4)]) == [0, 0, 0]
    # An OpenMM that does not say how many there are: in turn, as if there were enough.
    assert _indices([(node, "", [("CUDA", None)]) for node in "aabb"]) == [0, 1, 0, 1]


def test_what_picks_a_device_is_handed_on_as_openmm_gives_it():
    device = {"OpenCLPlatformIndex": "1", "DeviceIndex": "0"}
    assert replica_exchange._assignDevices([("a", "", [("OpenCL", [device]), ("CUDA", None)])]) == ("OpenCL", [device], "")


@pytest.mark.parametrize("everyone, said", [
    ([(node, "", _gpus(2)) for node in "abbb"], "3 replicas were started on node b, which shows them 2 GPUs"),
    ([("a", "", _gpus(1)), ("b", "", [])], "replica 0, on node a, on CUDA, and replica 1, on node b, on the CPU"),
    ([("a", "", []), ("b", "", _gpus(1))], "replica 0, on node a, on the CPU, and replica 1, on node b, on CUDA"),
    ([("a", "", _gpus(1)), ("b", "", _gpus(1, "OpenCL"))], "on CUDA, and replica 1, on node b, on OpenCL"),
    ([("a", "", _gpus(1)), ("b", "", "OpenMMException: no driver")], "Replica 1, on node b, cannot ask OpenMM for its GPUs: "
                                                                    "OpenMMException: no driver"),
], ids=["too few", "none on the second", "none on the first", "another platform", "an error"])
def test_replicas_that_cannot_each_have_a_gpu_are_refused(everyone, said):
    with pytest.raises(RuntimeError) as refused:
        replica_exchange._assignDevices(everyone)
    assert said in str(refused.value)


def test_replicas_that_share_the_one_gpu_of_a_node_are_told():
    everyone = [(node, "", _gpus(1)) for node in "abbb"]
    assert replica_exchange._assignDevices(everyone)[1:] == ([{"DeviceIndex": "0"}] * 4,
                                                             "The 3 replicas on node b share its one GPU")
    # One to a node, or shown one GPU each by the launcher, which may be its own: nothing to say.
    assert replica_exchange._assignDevices([(node, "", _gpus(1)) for node in "abcd"])[2] == ""
    assert replica_exchange._assignDevices([("a", "CUDA_VISIBLE_DEVICES=0", _gpus(1))] * 4)[2] == ""


class _Platform:
    """A platform of OpenMM as far as it is asked for its devices; ``devices=None``: an OpenMM before getDevices()."""

    def __init__(self, name, speed, devices=(), properties=("DeviceIndex", "DeviceName", "Precision")):
        self.getName, self.getSpeed, self.getPropertyNames = lambda: name, lambda: speed, lambda: properties
        self.asked = []
        if devices is not None:
            self.getDevices = lambda filters: self.asked.append(filters) or devices


@pytest.fixture
def platforms(monkeypatch):
    """Make OpenMM's platforms these."""
    def have(*those):
        monkeypatch.setattr(mm.Platform, "getNumPlatforms", staticmethod(lambda: len(those)))
        monkeypatch.setattr(mm.Platform, "getPlatform", staticmethod(lambda index: those[index]))
        monkeypatch.setattr(mm.Platform, "getPlatformByName",
                            staticmethod(lambda name: next(one for one in those if one.getName() == name)))
        return those
    for name in replica_exchange._VISIBLE:
        monkeypatch.delenv(name, raising=False)
    return have


def test_the_gpus_are_those_that_openmm_lists_for_the_precision(platforms, monkeypatch):
    opencl = _Platform("OpenCL", 50, [{"OpenCLPlatformIndex": "0", "DeviceIndex": "0", "DeviceName": "some GPU"}])
    cuda = _Platform("CUDA", 100, [{"DeviceIndex": "0", "DeviceName": "some GPU"}, {"DeviceIndex": "1", "DeviceName": "it"}])
    platforms(_Platform("Reference", 1, [{}], ()), _Platform("CPU", 10, [{}], ("Threads",)), opencl, cuda,
              _Platform("HIP", 200, []))                         # loaded, and no device for it here
    assert replica_exchange._gpuPlatforms("mixed") == [
        ("CUDA", [{"DeviceIndex": "0"}, {"DeviceIndex": "1"}]), ("OpenCL", [{"OpenCLPlatformIndex": "0", "DeviceIndex": "0"}])]
    assert cuda.asked == [{"Precision": "mixed"}]
    # Before OpenMM listed them, what the launcher set is all there is to go by.
    platforms(_Platform("CUDA", 100, None))
    assert replica_exchange._gpuPlatforms("mixed") == [("CUDA", None)]
    for visible, count in (("3,5", 2), ("0", 1)):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        assert replica_exchange._gpuPlatforms("mixed") == _gpus(count)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert replica_exchange._gpuPlatforms("mixed") == []


def test_each_replica_gets_its_platform_and_properties(platforms, monkeypatch):
    cuda = platforms(_Platform("CPU", 10, [{}], ("Threads",)),
                     _Platform("CUDA", 100, [{"DeviceIndex": str(place)} for place in range(3)]))[1]
    results, errors = _run_as_ranks(3, lambda comm: replicaPlatform(comm))
    assert not errors and results == {rank: (cuda, {"Precision": "mixed", "DeviceIndex": str(rank)}) for rank in range(3)}
    results, errors = _run_as_ranks(1, lambda comm: replicaPlatform(comm, precision="double"))
    assert results == {0: (cuda, {"Precision": "double", "DeviceIndex": "0"})}
    # More replicas than GPUs: refused on all of them, so that none is left waiting for the others.
    results, errors = _run_as_ranks(4, lambda comm: replicaPlatform(comm))
    assert not results and len(errors) == 4 and all(isinstance(error, RuntimeError) for error in errors)
    # An error that one meets while it asks reaches all of them.
    monkeypatch.setattr(replica_exchange, "_gpuPlatforms", lambda precision: 1 / 0)
    results, errors = _run_as_ranks(2, lambda comm: replicaPlatform(comm))
    assert {str(error) for error in errors} == {
        f"Replica 0, on node {replica_exchange.socket.gethostname()}, cannot ask OpenMM for its GPUs: "
        f"ZeroDivisionError: division by zero"} and len(errors) == 2


@pytest.mark.parametrize("variable", ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"])
def test_gpus_that_the_launcher_dealt_out_are_not_dealt_out_again(platforms, monkeypatch, variable):
    # Every rank is shown one GPU, which each sees as its number 0. That they share it is not said of
    # GPUs that were handed out.
    platforms(_Platform("CUDA", 100, [{"DeviceIndex": "0"}]))
    monkeypatch.setenv(variable, "0")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results, errors = _run_as_ranks(3, lambda comm: replicaPlatform(comm)[1]["DeviceIndex"])
    assert not errors and results == {0: "0", 1: "0", 2: "0"}, errors


def test_without_a_gpu_the_replicas_run_on_the_cpu_and_one_says_so(platforms, monkeypatch):
    monkeypatch.setattr(mm.Platform, "getPluginLoadFailures", staticmethod(lambda: ("libcuda.so.1: not found", "more")))
    cpu = platforms(_Platform("Reference", 1, [{}], ()), _Platform("CPU", 10, [{}], ("Threads",)))[1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results, errors = _run_as_ranks(3, lambda comm: replicaPlatform(comm))
    assert not errors and results == {rank: (cpu, {}) for rank in range(3)}
    said = [str(warning.message) for warning in caught if "finds no GPU" in str(warning.message)]
    assert len(said) == 1 and "(libcuda.so.1: not found)" in said[0], caught       # why, from OpenMM


def test_a_gpu_that_is_shared_is_said_once(platforms):
    platforms(_Platform("CUDA", 100, [{"DeviceIndex": "0"}]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results, errors = _run_as_ranks(3, lambda comm: replicaPlatform(comm)[1]["DeviceIndex"])
    assert not errors and results == {0: "0", 1: "0", 2: "0"}
    said = [str(warning.message) for warning in caught if "share its one GPU" in str(warning.message)]
    assert len(said) == 1 and said[0].startswith("The 3 replicas on node "), caught


@pytest.mark.parametrize("precision", ["Mixed", "half", None])
def test_a_precision_that_openmm_does_not_have_is_refused_first(precision):
    with pytest.raises(ValueError, match="precision is 'single', 'mixed' or 'double', not"):
        replicaPlatform(None, precision=precision)               # (before mpi4py is imported)

"""
Tests for pH replica exchange (protonica.replica_exchange).

The decision is checked on its own (sign, pairing, determinism), statistically (a ladder of exactly
solvable one-site replicas must sample Henderson-Hasselbalch at every pH, which a wrong sign or a
broken pairing would bias), and end to end on real CpHSimulations run as threads behind an
in-process communicator, which stands in for MPI. The exchange log is checked on stand-in simulations
whose swaps are all accepted, so the replicas move over the ladder in a pattern known beforehand, and
against the replicas' own logs on real ones.
"""
import math
import threading
import warnings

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
from protonica.tests.test_hybrid import _vacuum_compound

REFERENCE = mm.Platform.getPlatformByName("Reference")


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------

def test_log_probability_favours_protons_moving_to_low_ph():
    # Replica i at pH 2 with 3 protons, j at pH 5 with 1: the swap would put 3 protons at pH 5.
    assert exchangeLogProbability(3, 1, 2.0, 5.0) == pytest.approx(LN10 * 2 * -3.0)
    assert exchangeLogProbability(1, 3, 2.0, 5.0) > 0.0         # fewer protons at the low pH
    assert exchangeLogProbability(2, 2, 2.0, 5.0) == 0.0          # same count: always accepted


def test_pairs_alternate_and_favourable_swaps_always_happen():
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

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(size)]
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


def test_resume_takes_the_ph_assignment_parity_and_counts_from_the_log(tmp_path):
    path = str(tmp_path / "exchange.log")
    assert not _stub_run(path, 7)[1]
    with open(path, "a") as handle:                              # killed while writing round 8
        handle.write("8 40 0.08")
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


@pytest.mark.parametrize("kind", ["protonation", "frames"])
def test_a_reporter_that_cannot_open_its_log_stops_every_replica_before_the_run(tmp_path, kind):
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
            remd.run(4)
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

def _single(res="AS4", temperature=300.0, waters=0, energy=-141.0, pKa=None):
    """One residue in vacuum on the hybrid engine, with what the replicas are compared in."""
    system, topology, positions, sites = _vacuum_compound(res)
    for _ in range(waters):                                     # a particle more, which nothing acts on
        system.addParticle(0.0)
        [force for force in system.getForces() if isinstance(force, mm.NonbondedForce)][0].addParticle(0.0, 0.1, 0.0)
        topology.addAtom("X", None, topology.addResidue("X", topology.addChain()))
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(langevinTemperature=temperature * unit.kelvin), sites,
                        platform=REFERENCE, engine=HybridGBEngine(relaxationSteps=2),
                        referenceEnergies=ReferenceEnergies({"AS4": energy, "GL4": -140.0, "LYS": 7.0}))
    if pKa is not None:
        sim.setReferencePKa(res, pKa)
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


def test_sites_that_differ_in_their_atoms_only_are_other_sites():
    # The residues are the same, and a state of one replica would be put on other atoms of the next.
    def body(comm):
        sim = _single()
        if comm.rank == 1:
            for state in sim.titrationSites[0].protonationStates:
                state.atoms[0].index += 1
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


def test_without_a_gpu_the_replicas_run_on_the_cpu_and_one_says_so(platforms):
    cpu = platforms(_Platform("Reference", 1, [{}], ()), _Platform("CPU", 10, [{}], ("Threads",)))[1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results, errors = _run_as_ranks(3, lambda comm: replicaPlatform(comm))
    assert not errors and results == {rank: (cpu, {}) for rank in range(3)}
    said = [str(warning.message) for warning in caught if "finds no GPU" in str(warning.message)]
    assert len(said) == 1, caught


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

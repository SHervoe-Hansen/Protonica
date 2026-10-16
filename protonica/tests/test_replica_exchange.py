"""
Tests for pH replica exchange (protonica.replica_exchange).

The decision is checked on its own (sign, pairing, determinism), statistically (a ladder of exactly
solvable one-site replicas must sample Henderson-Hasselbalch at every pH, which a wrong sign or a
broken pairing would bias), and end to end on real CpHSimulations run as threads behind an
in-process communicator, which stands in for MPI.
"""
import math
import threading

import numpy as np
import pytest
import openmm as mm

from protonica.cphsimulation import CpHSimulation
from protonica.hybrid import HybridGBOptions
from protonica.integrator import createCpHMDIntegrator
from protonica.io import load_log
from protonica.replica_exchange import (LN10, PHReplicaExchange, attempt_exchanges,
                                        exchange_log_probability)
from protonica.tests.test_hybrid import _vacuum_compound

REFERENCE = mm.Platform.getPlatformByName("Reference")


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------

def test_log_probability_favours_protons_moving_to_low_ph():
    # Replica i at pH 2 with 3 protons, j at pH 5 with 1: the swap would put 3 protons at pH 5.
    assert exchange_log_probability(3, 1, 2.0, 5.0) == pytest.approx(LN10 * 2 * -3.0)
    assert exchange_log_probability(1, 3, 2.0, 5.0) > 0.0         # fewer protons at the low pH
    assert exchange_log_probability(2, 2, 2.0, 5.0) == 0.0          # same count: always accepted


def test_pairs_alternate_and_favourable_swaps_always_happen():
    ladder = [1.0, 2.0, 3.0, 4.0]
    rng = np.random.default_rng(0)
    # Every replica has the same count, so every attempted pair swaps.
    new, outcomes = attempt_exchanges([0, 1, 2, 3], [5, 5, 5, 5], ladder, 0, rng)
    assert [k for k, _ in outcomes] == [0, 2] and all(a for _, a in outcomes)
    assert new == [1, 0, 3, 2]
    new, outcomes = attempt_exchanges(new, [5, 5, 5, 5], ladder, 1, rng)
    assert [k for k, _ in outcomes] == [1]
    assert sorted(new) == [0, 1, 2, 3]


def test_hopeless_swap_is_rejected_and_ranks_agree_given_a_seed():
    ladder = [0.0, 10.0]
    # 10 more protons pushed to pH 10: exp(-ln10 * 100), never accepted.
    new, outcomes = attempt_exchanges([0, 1], [10, 0], ladder, 0, np.random.default_rng(1))
    assert new == [0, 1] and outcomes == [(0, False)]
    draws = [attempt_exchanges([0, 1, 2], [2, 1, 1], [3.0, 3.2, 3.4], 0,
                               np.random.default_rng(7))[0] for _ in range(2)]
    assert draws[0] == draws[1]


def test_ladder_positions_must_be_a_permutation():
    with pytest.raises(ValueError):
        attempt_exchanges([0, 0], [1, 1], [1.0, 2.0], 0, np.random.default_rng(0))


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
        index, _ = attempt_exchanges(index, states.sum(axis=1).tolist(), ladder, t % 2, rng)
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
        def __init__(self, size):
            self.size = size
            self.slots = [None] * size
            self.barrier = threading.Barrier(size)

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
    table = {"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": -141.0}}}
    ladder = [2.0, 3.0, 4.0]
    shared = _ThreadComm._Shared(len(ladder))
    results, errors = {}, []

    def replica(rank):
        try:
            system, topology, positions, sites = _vacuum_compound("AS4")
            sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites,
                                platform=REFERENCE, hybrid=HybridGBOptions(relaxation_steps=2),
                                reference_energies=table)
            sim.context.setPositions(positions)
            sim.context.setVelocitiesToTemperature(sim.temperature)
            remd = PHReplicaExchange(sim, ladder, comm=_ThreadComm(shared, rank), seed=99)
            assert remd.pH == ladder[rank]
            sim.openProtonationLog(str(tmp_path / f"replica_{rank}.pro"), overwrite=True)
            remd.run(30, 2)
            sim.closeProtonationLog()
            results[rank] = (remd.ph_index, sim.getpH(), remd.n_attempted.copy(),
                             remd.n_accepted.copy())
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

    # Every sweep is logged at the pH it ran at, and at each sweep every pH is held by one replica.
    logs = [load_log(str(tmp_path / f"replica_{r}.pro"))["records"] for r in range(len(ladder))]
    assert all(len(records) == 30 for records in logs)
    for t in range(30):
        assert sorted(records[t]["pH"] for records in logs) == ladder

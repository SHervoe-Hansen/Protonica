"""
Tests for protonica.analysis: titration curves and pKa from protonation logs.

Synthetic logs are written with the ordinary CpHMDLogWriter, with protonation states drawn from a
known Henderson-Hasselbalch curve. The analysis must recover the given pKa, from one log per pH and
from replica-exchange logs whose records change pH between sweeps.
"""
import json
import math
import os
import re
import sys
import warnings

import numpy as np
import pytest

from protonica import DATA_DIR
from protonica.analysis import (CurvePoint, SiteCurve, TitrationCurves, _average, _varianceOfMean, blockAverage, fitHill,
                                hill, main, protonatedFlags, seriesByPH)
from protonica.io import FRAME_LOG_FORMAT, CpHMDLogWriter, _expand

# For AS4, state 0 is the deprotonated carboxylate and states 1-4 are the protonated syn and anti
# microstates. For CYS, state 0 is the protonated thiol and state 1 the thiolate. This is checked
# against the force field below.
_HEADER = {
    "format": "CpHMD_protonation_states_v1", "system_name": "synthetic", "temperature_K": 298.15,
    "ionic_strength_M": 0.0,
    "residues": {"3": {"name": "AS4", "chain": "A", "resSeq": 4, "possible_states": [0, 1, 2, 3, 4]},
                 "7": {"name": "CYS", "chain": "A", "resSeq": 8, "possible_states": [0, 1]}},
}
_PKA = {"3": 4.0, "7": 8.5}


_FLAGS = protonatedFlags()                     # parse the force field once, not for every sweep


def _draw(rng, pH):
    """Draw the states of one sweep, with each site protonated at its Henderson-Hasselbalch
    probability."""
    flags = _FLAGS
    states = {}
    for rid, meta in _HEADER["residues"].items():
        protonated = rng.random() < 1.0 / (1.0 + 10.0 ** (pH - _PKA[rid]))
        choices = [s for s, f in enumerate(flags[meta["name"]]) if f == int(protonated)]
        states[rid] = int(rng.choice(choices))
    return states


def test_protonated_flags_follow_the_force_field():
    flags = protonatedFlags()
    assert flags["AS4"] == [0, 1, 1, 1, 1]          # the four syn and anti microstates are protonated
    assert sum(flags["HIP"]) == 1                    # only the doubly protonated ring
    assert flags["CYS"] == [1, 0]


def test_block_average_flags_undersampling_and_measures_the_fraction():
    stats = blockAverage([0, 1] * 500, burnin=0.0)
    assert stats["f"] == pytest.approx(0.5) and stats["n_transitions"] == 999
    assert stats["verdict"] == "equilibrated within error"
    # Ten blocks whose fractions alternate between 0.6 and 0.4. Their mean is known from these ten
    # blocks only.
    by_turns = blockAverage(([1] * 6 + [0] * 4 + [1] * 4 + [0] * 6) * 5, burnin=0.0)
    assert by_turns["f"] == 0.5 and by_turns["sem"] == pytest.approx(0.1 / math.sqrt(9))
    assert blockAverage([1] * 100)["verdict"].startswith("UNDER-SAMPLED")
    assert blockAverage([0, 1] * 14 + [1], burnin=0.0)["verdict"] == "UNDER-SAMPLED (27 transitions)"
    assert blockAverage([0, 1] * 15 + [0], burnin=0.0)["n_transitions"] == 30
    assert not blockAverage([0, 1] * 15 + [0], burnin=0.0)["verdict"].startswith("UNDER-SAMPLED")
    assert math.isnan(blockAverage([])["f"])
    single = blockAverage([1], burnin=0.0)                 # one sweep gives a fraction and no error bar
    assert single["f"] == 1.0 and math.isnan(single["sem"])


def test_equilibrated_series_is_not_reported_as_drifting():
    # The two halves of a series differ by twice the error of its mean. With a limit of three times
    # that error, one good series in six would be reported as drifting.
    rng = np.random.default_rng(7)

    def drifts(fraction):
        """Count how many of 300 series of 1000 records are reported as drifting, where each series
        has its fraction along the run."""
        flags = rng.random((300, 1000)) < fraction(np.linspace(0, 1, 1000))
        return sum(blockAverage([int(flag) for flag in series])["verdict"] == "STILL DRIFTING" for series in flags)

    assert drifts(lambda x: 0.4 + 0 * x) <= 18                        # 6 %, while 1.5 % are expected
    assert drifts(lambda x: np.where(x < 0.7, 0.3, 0.6)) >= 270       # half of the kept records differ
    assert drifts(lambda x: x) >= 270                                 # drifting the whole time


def test_drift_is_reported_above_three_standard_errors():
    def verdict(shift):
        """Ten blocks of 200 records whose fractions go up and down, where the last five contain
        fewer ones by ``shift``."""
        ones = [60, 70, 60, 70, 60] + [count - shift for count in (60, 70, 60, 70, 60)]
        flags = [flag for count in ones for flag in [1, 0] * count + [0] * (200 - 2 * count)]
        return blockAverage(flags, burnin=0.0)["verdict"]

    assert verdict(14) == "equilibrated within error"                 # 2.98 errors
    assert verdict(15) == "STILL DRIFTING"                            # 3.14 errors


def test_hill_fit_recovers_an_exact_curve():
    pH = np.arange(0.0, 9.0)
    pka, sd, n, note = fitHill(pH, hill(pH, 4.3, 0.8), [0.01] * len(pH))
    assert pka == pytest.approx(4.3, abs=1e-3) and n == pytest.approx(0.8, abs=1e-3)
    assert note == ""
    assert fitHill([1.0, 2.0], [0.9, 0.1], [0.01, 0.01])[3] == "too few pH points"


@pytest.mark.parametrize("pH, pKa, n, size", [
    (np.arange(0.0, 14.0), 4.3, 1.0, 0.24),              # most of the points are on the plateaus
    (np.arange(0.0, 14.0), 4.3, 1.0, 0.04),              # after a long run, with errors of 0.02 and less
    (np.arange(0.0, 14.0), 4.45, 2.0, 0.24),             # one or two points on the slope
    (np.arange(3.0, 5.6, 0.5), 4.2, 1.0, 0.12),
])
def test_pka_error_matches_scatter_of_repeated_runs(pH, pKa, n, size):
    # Each fraction has the error that a run would give it. It is largest at the pKa and zero where
    # a site never changes.
    rng, fraction = np.random.default_rng(5), hill(pH, pKa, n)
    error = size * np.sqrt(fraction * (1.0 - fraction))
    runs = [fitHill(pH, np.clip(fraction + rng.normal(size=pH.size) * error, 0.0, 1.0), error) for _ in range(40)]
    found, told = np.array([run[0] for run in runs]), np.array([run[1] for run in runs])
    assert np.median(told) == pytest.approx(np.std(found), rel=0.3)
    assert np.mean(abs(found - pKa) < 2.0 * told) >= 0.85
    assert np.max(told) < 0.6                            # no error is larger than that of a pKa between two pH values


def test_pka_error_grows_with_point_errors_and_scatter():
    pH = np.arange(1.0, 9.0)
    on_the_curve = hill(pH, 4.5, 1.0)
    tiny, small, large = (fitHill(pH, on_the_curve, [error] * len(pH))[1] for error in (0.003, 0.03, 0.06))
    assert large == pytest.approx(2.0 * small, rel=0.01) and small > 0.02         # although every point lies on the curve
    assert tiny == pytest.approx(0.1 * small, rel=0.35)  # a point has at most the weight of one with an error of 0.02
    off = on_the_curve + 0.2 * np.where(np.arange(len(pH)) % 2, 1.0, -1.0) * (abs(pH - 4.5) < 2)
    assert fitHill(pH, off, [0.03] * len(pH))[1] > 2.0 * small
    # After a long run the errors are small, and the scatter of only some points still matters.
    # Three points lie where the curve falls, because a curve can always pass through two.
    fine = np.arange(2.5, 6.6, 0.5)
    on_the_curve = hill(fine, 4.5, 1.0)
    near = 0.012 * np.where(np.arange(len(fine)) % 2, 1.0, -1.0) * (abs(fine - 4.5) < 0.6)
    assert np.count_nonzero(near) == 3
    exact, scattered = (fitHill(fine, points, [0.003] * len(fine))[1] for points in (on_the_curve, on_the_curve + near))
    assert scattered > 1.7 * exact


def test_pka_error_covers_correlation_between_ph_points(recwarn):
    # The replicas carry their states to the next pH. For a while the fractions are then too high at
    # every pH, or too low. The pKa is off by as much, but the error of each point says nothing
    # about the other points.
    pH, rng, found, alone, told = np.arange(2.0, 7.1, 0.5), np.random.default_rng(6), [], [], []
    for _ in range(60):
        blocks = np.array([np.clip(hill(pH, 4.5 + shift, 1.0) + rng.normal(0.0, 0.01, pH.size), 0.0, 1.0)
                           for shift in rng.normal(0.0, 0.25, size=10)]).T
        points = pH, blocks.mean(axis=1), blocks.std(axis=1, ddof=1) / math.sqrt(10)
        found.append(fitHill(*points)[0])
        alone.append(fitHill(*points)[1])
        told.append(fitHill(*points, blocks)[1])
    assert np.median(told) == pytest.approx(np.std(found), rel=0.25) and np.median(alone) < 0.6 * np.std(found)
    # The points must share the same time blocks, and a single block gives no information.
    assert fitHill(*points, [list(own) for own in blocks[:-1]] + [list(blocks[-1][:5])]) == fitHill(*points)
    assert fitHill(*points, blocks[:, :1]) == fitHill(*points) and not recwarn


def test_pka_error_covers_correlation_between_blocks():
    # The same blocks are placed in two orders, one of them with each block similar to the next. In
    # that order there are fewer independent blocks than it seems.
    pH, shifts = np.arange(2.0, 7.1, 0.5), 0.25 * np.array([-1.5, -1.0, -0.7, -0.4, -0.1, 0.1, 0.4, 0.7, 1.0, 1.5])
    def error(order):
        blocks = np.array([hill(pH, 4.5 + shift, 1.0) for shift in shifts[order]]).T
        return fitHill(pH, blocks.mean(axis=1), blocks.std(axis=1, ddof=1) / math.sqrt(10), blocks)[1]
    independent = np.std(shifts, ddof=1) / math.sqrt(10)
    assert error([0, 9, 1, 8, 2, 7, 3, 6, 4, 5]) == pytest.approx(independent, rel=0.05)
    r = np.sum(shifts[1:] * shifts[:-1]) / np.sum(shifts ** 2) + 0.1
    assert r > 0.7 and error(np.arange(10)) == pytest.approx(independent * math.sqrt((1 + r) / (1 - r)), rel=0.05)
    # Identical blocks have no error. With two blocks, their difference is the only information.
    # With a drift, it is not known where the drift ends.
    assert _varianceOfMean(np.full(10, 0.3)) == pytest.approx(0.0, abs=1e-20)
    assert _varianceOfMean(np.array([0.2, 0.6])) == pytest.approx(0.04)
    assert _varianceOfMean(np.array([0.2, 0.6] * 5)) == pytest.approx(0.04 / 9)            # not less than for independent blocks
    assert _varianceOfMean(np.arange(40.0)) == pytest.approx(np.var(np.arange(40.0), ddof=1) / 40 * 1.8 / 0.2)


def test_pka_error_from_records_matches_scatter_of_runs():
    # Five runs in which the site changes its state occasionally. The errors of the points are
    # estimated from their records.
    pH, rng, found, told = np.arange(2.0, 6.1), np.random.default_rng(8), [], []
    for _ in range(120):
        points = []
        for fraction in hill(pH, 4.2, 1.0):
            renewed = np.maximum.accumulate(np.where(rng.random(2000) < 0.18, np.arange(2000), 0))
            points.append(_average([(rng.random(2000) < fraction)[renewed].astype(int).tolist()]))
        run = fitHill(pH, *([point[name] for point in points] for name in ("f", "sem", "blocks")))
        found.append(run[0]), told.append(run[1])
    assert np.median(told) == pytest.approx(np.std(found), rel=0.3)
    assert np.mean(np.array(told) > 2.0 * np.std(found)) < 0.1                       # hardly any error is far too large
    assert 0.55 < np.mean(abs(np.array(found) - 4.2) < told) < 0.85


@pytest.mark.parametrize("exchange", [False, True], ids=["runs", "exchange"])
def test_slow_site_error_matches_scatter_of_repeated_runs(exchange):
    # Eleven runs, or an exchange of as many replicas, in which the site changes its state about
    # twenty times in total. The blocks then look alike and hide how little sampling there is. With
    # the error from the blocks alone, the true pKa would be within two errors in only 7 of 10
    # cases.
    pH, repeats, rng = np.arange(2.0, 7.1, 0.5), 150, np.random.default_rng(12)
    ratio = 10.0 ** (4.3 - pH)
    state = rng.random((repeats, pH.size)) < ratio / (1.0 + ratio)
    series, changes = np.empty((1000, *state.shape), dtype=bool), np.zeros(repeats, dtype=int)
    for record in range(1000):
        flip = rng.random(state.shape) < 0.008 * np.where(state, np.minimum(1.0, 1.0 / ratio), np.minimum(1.0, ratio))
        state ^= flip
        changes += flip.sum(axis=1)
        series[record] = state
        for low in range(record % 2, pH.size - 1, 2) if exchange else ():
            more = state[:, low + 1].astype(int) - state[:, low]                  # protons at the higher pH
            swap = rng.random(repeats) < 10.0 ** (0.5 * np.minimum(more, 0))
            state[swap, low], state[swap, low + 1] = state[swap, low + 1], state[swap, low]
    off, told = [], []
    for repeat in range(repeats):
        site = SiteCurve("3", "AS4", 4, "A", numChanges=int(changes[repeat]))
        for at, flags in zip(pH, series[:, repeat].T):
            stats = blockAverage(flags.astype(int).tolist())
            site.points.append(CurvePoint(float(at), stats["f"], stats["sem"], stats["n_transitions"], stats["n_kept"],
                                          stats["verdict"], stats["blocks"]))
        TitrationCurves([site], pH.tolist(), 11, 0.4)
        off.append(abs(site.pKa - 4.3)), told.append(site.pKaSD)
    off, told = np.array(off)[np.isfinite(told)], np.array(told)[np.isfinite(told)]
    assert 15 < np.median(changes) < 25 and off.size > 0.95 * repeats
    assert 0.6 < np.mean(off < told) < 0.92 and np.mean(off < 2.0 * told) > 0.9
    assert np.median(told) < 1.5 * math.sqrt(np.mean(off ** 2))


def test_few_state_changes_set_lower_bound_on_pka_error():
    # The points report an error of 0.01 each, and each is based on 1000 records.
    points = (2.0, 0.99, 90), (3.0, 0.91, 90), (4.0, 0.5, 90), (5.0, 0.09, 90), (6.0, 0.01, 90)
    alone, spread = _curve(*points).pKaSD, 1000 * sum(fraction * (1.0 - fraction) for _, fraction, _ in points)
    assert alone < 0.02
    # 60 % of the changes come after the burn-in. The last number is that of independent records,
    # two changes for each unit of their variance. The error is then that of this many independent
    # records.
    independent = round(2.0 * spread / 0.6)
    for changes in (6, 40, independent):
        told = _curve(*points, changes=changes)
        assert told.pKaSD == pytest.approx(math.sqrt(4.0 / (0.6 * changes) - 1.0 / spread) / math.log(10.0))
        assert told.pKaSD > alone and told.pKa == _curve(*points).pKa
    assert told.pKaSD == pytest.approx(1.0 / (math.log(10.0) * math.sqrt(spread)), rel=0.01)
    assert _curve(*points, changes=100 * independent).pKaSD == alone
    # The scatter of only a few changes measures nothing.
    few = _curve(*points, changes=5)
    assert few.pKa == told.pKa and math.isnan(few.pKaSD)
    assert few.note == "5 changes of state in all logs, too few for an error"
    assert _curve(*points, changes=1).note == "1 change of state in all logs, too few for an error"


def _exchange(folder, shares, records=2000, seed=5, jobs=1):
    """
    Write the logs of an exchange in which the replicas visit all pH values.

    At each pH, the proton of the acid is present in the fraction of records that ``shares`` gives
    for that replica and pH. A new state is drawn for every record. Every job writes one log per
    replica.
    """
    rng = np.random.default_rng(seed)
    replicas, ladder = len(shares), len(shares[0])
    for replica in range(replicas):
        at = [(replica + step // 20) % ladder for step in range(records)]
        own = [(step + 1, 2.0 + rung, {"3": int(rng.random() < shares[replica][rung]), "7": 0}) for step, rung in enumerate(at)]
        for job in range(jobs):
            _write(folder / f"job{job}_replica_{replica}.pro", own[job * records // jobs:(job + 1) * records // jobs])
    return next(site for site in TitrationCurves.fromLogs(str(folder / "*.pro"), burnin=0.0).sites if site.residueId == "3")


def test_pka_error_grows_when_replicas_differ(tmp_path):
    # In every other replica the protein has a conformation in which the acid keeps its proton more
    # strongly, by one unit, and it stays in it to the end. The acid changes its state all the time,
    # and all blocks and points lie on the same curve.
    pH = np.arange(2.0, 7.0)
    (tmp_path / "alike").mkdir(), (tmp_path / "apart").mkdir()
    alike = _exchange(tmp_path / "alike", [0.5 * (hill(pH, 3.5, 1.0) + hill(pH, 4.5, 1.0))] * 5)
    apart = _exchange(tmp_path / "apart", [hill(pH, 3.5 + replica % 2, 1.0) for replica in range(5)])
    assert alike.pKaSD < 0.05 and apart.pKaSD > 0.2
    # Two of the five values are one unit above the others, and the mean of five such values has
    # this error.
    assert apart.pKaSD == pytest.approx(math.sqrt(0.4 * 0.6 / 4), rel=0.25)
    assert alike.numChanges > 1000 and apart.numChanges > 1000 and not apart.note
    assert apart.pKa == pytest.approx(alike.pKa, abs=0.2)


def test_logs_of_all_jobs_count_as_one_replica(tmp_path, recwarn):
    # The logs of each replica are cut into four jobs. These must not be treated as four independent
    # replicas that agree, which would halve the error. With eleven replicas, the file names do not
    # sort in numerical order.
    shares = [hill(np.arange(2.0, 13.0), 6.5 + replica % 2, 1.0) for replica in range(11)]
    (tmp_path / "one").mkdir(), (tmp_path / "four").mkdir()
    one, four = _exchange(tmp_path / "one", shares), _exchange(tmp_path / "four", shares, jobs=4)
    assert one.pKaSD > 0.1 and four.pKaSD == pytest.approx(one.pKaSD)
    assert len(one._beyond) == 11 and four._beyond == pytest.approx(one._beyond) and not recwarn
    # A job that failed at once left one record for two replicas. Their replicas are unknown, so
    # each log counts on its own.
    for replica in (2, 7):
        _write(tmp_path / "four" / f"job4_replica_{replica}.pro", [(2001, 2.0 + replica, {"3": 1, "7": 0})])
    curves = TitrationCurves.fromLogs(str(tmp_path / "four" / "*.pro"), burnin=0.0)
    assert len(curves.sites[0]._beyond) == 13 and curves.sites[0].pKaSD == pytest.approx(one.pKaSD, rel=0.03)
    # The same holds for the ten logs of a job that has lost one.
    (tmp_path / "four" / "job3_replica_7.pro").unlink()
    curves = TitrationCurves.fromLogs(str(tmp_path / "four" / "*.pro"), burnin=0.0)
    assert len(curves.sites[0]._beyond) == 11 + 10 + 2 and 0.7 < curves.sites[0].pKaSD / one.pKaSD < 0.95


def test_replica_spread_error_follows_excess_proton_counts():
    site = SiteCurve("3", "AS4", 4, "A", [CurvePoint(4.0, 0.5, 0.01, 90, 1000, ""), CurvePoint(5.0, 0.2, 0.01, 90, 500, ""),
                                         CurvePoint(6.0, math.nan, math.nan, 0, 0, "")])
    assert site._spreadError() == 0.0                                                    # not read from logs
    site._beyond = [30.0, -20.0, -10.0]
    assert site._spreadError() == pytest.approx(math.sqrt(1.5 * 1400.0) / (math.log(10.0) * (250.0 + 80.0)))
    site._beyond = [30.0]
    assert site._spreadError() == 0.0


def test_log_entirely_within_burn_in_is_not_a_replica(tmp_path):
    # Three replicas and one log that ends before the burn-in does.
    rng = np.random.default_rng(8)
    for replica in range(3):
        _write(tmp_path / f"replica_{replica}.pro",
               [(step, 3.0 + (replica + step) % 3, {"3": int(rng.random() < (0.9, 0.5, 0.1)[(replica + step) % 3]), "7": 0})
                for step in range(20, 1000)])
    before = TitrationCurves.fromLogs(str(tmp_path / "*.pro"), burnin=0.4).sites[0]
    _write(tmp_path / "replica_9.pro", [(step, 3.0 + step % 3, {"3": 1, "7": 0}) for step in range(1, 20)])
    after = TitrationCurves.fromLogs(str(tmp_path / "*.pro"), burnin=0.4).sites[0]
    assert len(before._beyond) == len(after._beyond) == 3


def test_agreeing_blocks_do_not_give_zero_error():
    assert blockAverage([0, 1, 1, 0], burnin=0.0)["sem"] == pytest.approx(0.25)          # not 0
    assert blockAverage([0, 1] * 60, burnin=0.0)["sem"] == pytest.approx(0.5 * math.sqrt(1 / 119 - 1 / 120))
    assert blockAverage([1] * 60, burnin=0.0)["sem"] == 0.0                              # all or nothing has no error
    # Halves of 30 and 31 records cannot agree exactly, and this is not a drift.
    assert blockAverage([0, 1] * 30 + [0], burnin=0.0)["verdict"] == "equilibrated within error"
    # The curve must not simply pass through the middle point and report a pKa of 4.000 +- 0.001.
    stats = [_average([records]) for records in ([1, 1, 1, 1], [1, 1, 0, 1], [0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0])]
    assert fitHill(range(2, 7), [own["f"] for own in stats], [own["sem"] for own in stats])[1] > 0.15


def test_hill_far_from_pka_is_finite_without_warning(recwarn):
    assert hill([7.0, -400.0], -200.0, 5.0) == pytest.approx([0.0, 1.0], abs=1e-12) and not recwarn


def test_plateau_point_does_not_dominate_pka_error():
    # The site left the plateau once in its whole run, so the error of that point is as small as its
    # fraction. The curve misses the point by many times this error, although only slightly.
    pH, errors = [2.0, 3.0, 4.0, 5.0, 6.0], [0.003, 0.0124, 0.0274, 0.0177]
    never = fitHill(pH, [0.9955, 0.9205, 0.5925, 0.179, 0.0], [*errors, 0.0])
    once = fitHill(pH, [0.9955, 0.9205, 0.5925, 0.179, 0.0005], [*errors, 0.0005])
    assert once[0] == pytest.approx(never[0], abs=0.01) and once[1] == pytest.approx(never[1], rel=0.2) and once[1] < 0.1
    far = fitHill(pH, [0.9955, 0.9205, 0.5925, 0.179, 0.15], [*errors, 0.0005])
    assert far[1] > 3.0 * once[1]                                    # a point far from the curve is a different case


def test_plateau_points_do_not_hide_scatter():
    def error(pH):
        fraction = hill(pH, 4.5, 1.0) + 0.07 * np.where(pH % 2, 1.0, -1.0) * (abs(pH - 4.5) < 2)
        return fitHill(pH, np.clip(fraction, 0.0, 1.0), np.where(abs(pH - 4.5) < 2, 0.01, 0.0))[1]
    assert error(np.arange(-4.0, 14.0)) == pytest.approx(error(np.arange(2.0, 8.0)), rel=0.1)


@pytest.mark.parametrize("fractions, errors, width", [
    ([1.0, 1.0, 0.9, 0.0, 0.0], [0.0, 0.0, 0.03, 0.0, 0.0], 1.0),     # pKa 4.2 if n is 5, and 4.95 if it is 1
    ([1.0, 1.0, 0.95, 0.04, 0.0], [0.0, 0.0, 0.2, 0.01, 0.0], 1.0),
    ([1.0, 1.0, 0.6, 0.0, 0.0], [0.0, 0.0, 0.1, 0.0, 0.0], 2.0),      # the pKa may be on either side of the single point
    ([1.0, 1.0, 0.4, 0.0, 0.0], [0.0, 0.0, 0.1, 0.0, 0.0], 2.0),
])
def test_pka_error_in_a_gap_matches_uniform_width(fractions, errors, width):
    pKa, error, n, note = fitHill([2.0, 3.0, 4.0, 5.0, 6.0], fractions, errors)
    assert 3.9 < pKa < 5.0 and n > 2.5 and note == ""
    assert error == pytest.approx(width / math.sqrt(12.0))            # the pKa is uniformly distributed over this interval


def test_pka_outside_sampled_ph_is_noted_as_extrapolated():
    # One point is below one half by chance, and the other points are not. This holds whatever the
    # points do.
    pH = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    pKa, _, _, note = fitHill(pH, [1.0, 1.0, 1.0, 1.0, 1.0, 0.95, 0.48, 0.75], [0.05] * 8)
    assert pKa > 8.0 and note == "pKa outside sampled pH (extrapolated)"
    pKa, _, _, note = fitHill(pH, [1.0, 1.0, 1.0, 0.98, 0.93, 0.85, 0.6, 0.52], [0.05] * 8)
    assert 7.0 < pKa < 8.0 and note == ""


@pytest.mark.parametrize("at, stuck", [(4.0, 1.0), (4.0, 0.0), (5.0, 0.0)])
def test_stuck_point_raises_pka_error(at, stuck):
    # A point with a fraction of all or nothing has no error of its own. Without care it would get
    # the largest weight of all points.
    pH = np.arange(2.0, 7.1, 0.5)
    fraction, error = hill(pH, 4.5, 1.0), np.full(pH.size, 0.01)
    good = fitHill(pH, fraction, error)[1]
    pKa, told, _, _ = fitHill(pH, np.where(pH == at, stuck, fraction), np.where(pH == at, 0.0, error))
    assert abs(pKa - 4.5) > 3.0 * good and told > 0.4 * abs(pKa - 4.5)


def test_a_narrow_scan_around_the_pka_is_enough():
    pH = np.array([4.25, 4.4, 4.6, 4.75])                             # the curve falls by 0.25 between these points
    pKa, error, n, note = fitHill(pH, hill(pH, 4.5, 0.9), [0.01] * 4)
    assert (pKa, n) == (pytest.approx(4.5, abs=0.01), pytest.approx(0.9, abs=0.01)) and 0.0 < error < 0.1 and note == ""
    # A curve that is this flat over many pH values is not a titration curve.
    assert fitHill(np.arange(1.0, 9.0), np.linspace(0.62, 0.42, 8), [0.01] * 8)[3] == "barely titrates in range"


def test_pka_error_is_nan_when_data_do_not_determine_it():
    # This site is protonated at every pH that was run. Any pKa above these values fits equally
    # well.
    pKa, error, _, note = fitHill([1.0, 2.0, 3.0, 4.0], [1.0] * 4, [0.0] * 4)
    assert pKa > 4.0 and math.isnan(error) and note == "barely titrates in range"
    # An extrapolated pKa has at best the error of the Hill curve, and the data do not show that the
    # curve is a Hill curve.
    pKa, error, _, note = fitHill([1.0, 2.0, 3.0, 4.0], [1.0, 0.95, 0.8, 0.6], [0.01] * 4)
    assert pKa > 4.0 and math.isnan(error) and note == "pKa outside sampled pH (extrapolated)"
    # All points are all or nothing, so no error can be derived from them. The gap between them
    # gives a better estimate.
    assert fitHill([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 0.0, 0.0], [0.0] * 4)[1] == pytest.approx(1.0 / math.sqrt(12.0))
    # A short run whose blocks happen to agree has no error either, and a pKa must not be reported
    # without an error.
    _, error, n, _ = fitHill([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 0.9, 0.5, 0.1, 0.0], [0.0] * 5)
    assert 0.8 < n < 1.2 and error == pytest.approx(2.0 / math.sqrt(12.0))


def _write(path, sweeps, **header):
    with CpHMDLogWriter.create(str(path), {**_HEADER, **header}, overwrite=True, sync=False) as log:
        for step, pH, states in sweeps:
            log.append(step=step, time=step * 0.002, pH=pH, states=states)


def test_one_log_per_ph_recovers_the_pka(tmp_path):
    rng = np.random.default_rng(1)
    for pH in np.arange(1.0, 12.0):
        _write(tmp_path / f"pH_{pH:g}.pro",
               [(250 * (k + 1), float(pH), _draw(rng, pH)) for k in range(3000)])
    curves = TitrationCurves.fromLogs(str(tmp_path / "*.pro"), burnin=0.0)
    fitted = {s.resname: s for s in curves.sites}
    assert curves.numLogs == 11 and curves.pHValues == list(np.arange(1.0, 12.0))
    assert fitted["AS4"].pKa == pytest.approx(4.0, abs=0.1)
    assert fitted["CYS"].pKa == pytest.approx(8.5, abs=0.1)
    assert fitted["AS4"].hillN == pytest.approx(1.0, abs=0.15)


def test_replica_logs_are_regrouped_by_the_ph_of_each_record(tmp_path):
    # Two replicas on a ladder with two pH values swap pH every other sweep. Each log contains both
    # pH values, and at every step the two pH values belong to different replicas.
    ladder = [3.0, 6.0]
    a, b = [], []
    for k in range(40):
        swapped = (k // 2) % 2
        step = 100 * (k + 1)
        a.append((step, ladder[swapped], {"3": k % 5, "7": 0}))
        b.append((step, ladder[1 - swapped], {"3": 0, "7": k % 2}))
    _write(tmp_path / "replica_0.pro", a)
    _write(tmp_path / "replica_1.pro", b)
    residues, series = seriesByPH(str(tmp_path / "replica_*.pro"))
    assert set(residues) == {"3", "7"}
    assert sorted(series) == ladder and all(len(v) == 40 for v in series.values())
    # The series at pH 3 takes the record of replica 0 at the steps where it was at pH 3, and that
    # of replica 1 otherwise.
    expected = [(a if (k // 2) % 2 == 0 else b)[k][2] for k in range(40)]
    assert series[3.0] == expected


def _acid(flags, first=1, every=1):
    """Return the records of one run at pH 4 whose acid is protonated as given by ``flags``."""
    return [(every * (first + k), 4.0, {"3": flag, "7": 0}) for k, flag in enumerate(flags)]


def _order(folder, pH=4.0):
    """Return the states of the acid at a pH, one run after the other."""
    return [states["3"] for states in seriesByPH(str(folder / "*.pro"))[1][pH]]


def _acidAt4(tmp_path, **options):
    return next(site for site in TitrationCurves.fromLogs(str(tmp_path / "*.pro"), **options).sites
                if site.residueId == "3").points[0]


def test_replicates_are_separate_runs(tmp_path, recwarn):
    # Two runs at one pH are each stuck in one state. Records merged by step would change state at
    # every step. That would give many transitions, a tiny error and a clean verdict although
    # nothing was sampled.
    _write(tmp_path / "one.pro", _acid([1] * 100))
    _write(tmp_path / "two.pro", _acid([0] * 100))
    residues, series = seriesByPH(str(tmp_path / "*.pro"))
    assert [states["3"] for states in series[4.0]] == [1] * 100 + [0] * 100
    point = _acidAt4(tmp_path, burnin=0.0)
    assert (point.fraction, point.numTransitions, point.numSamples) == (0.5, 0, 200)
    assert point.sem > 0.1 and point.verdict == "UNDER-SAMPLED (0 transitions)"
    # The same is done at a second pH. The assignment of these logs to those of the first pH does
    # not matter, and no warning is raised.
    for name, flag in (("x_6", 1), ("y_6", 0)):
        _write(tmp_path / f"{name}.pro", [(step, 6.0, {"3": flag, "7": 0}) for step in range(1, 101)])
    assert _order(tmp_path) == _order(tmp_path, pH=6.0) == [1] * 100 + [0] * 100 and not recwarn


def test_burn_in_is_removed_from_every_run(tmp_path, recwarn):
    # The first 40 % of each run is its starting state and is protonated here. One run is three
    # times as long as the other.
    _write(tmp_path / "one.pro", _acid([1] * 40 + [0] * 60))
    _write(tmp_path / "two.pro", _acid([2] * 120 + [0] * 180))
    assert _acidAt4(tmp_path).fraction == 0.0 and _acidAt4(tmp_path).numSamples == 60 + 180
    assert _acidAt4(tmp_path, burnin=0.0).fraction == 0.4 and _acidAt4(tmp_path, burnin=0.0).numSamples == 400
    # No more than that is left out.
    _write(tmp_path / "one.pro", _acid([1] * 41 + [0] * 59))
    assert _acidAt4(tmp_path).fraction == pytest.approx(1 / (60 + 180))
    _write(tmp_path / "two.pro", _acid([2] * 121 + [0] * 179))
    assert _acidAt4(tmp_path).fraction == pytest.approx(2 / (60 + 180)) and not recwarn


def test_continued_jobs_count_as_one_run(tmp_path, recwarn):
    # The result does not depend on the files that the runs wrote.
    started, ran = [1] * 40, [0] * 60
    _write(tmp_path / "b_first.pro", _acid(started[:20]))
    _write(tmp_path / "a_second.pro", _acid(started[20:] + ran, first=21))
    assert _acidAt4(tmp_path).fraction == 0.0 and _acidAt4(tmp_path).numSamples == 60
    # The log in between is missing. 40 % of the time from the first to the last step is step 120.
    _write(tmp_path / "b_first.pro", _acid([1] * 99 + [0]))
    _write(tmp_path / "a_second.pro", _acid([0] * 100, first=201))
    assert _acidAt4(tmp_path).fraction == 0.0 and not recwarn


@pytest.mark.parametrize("jobs, end", [(((1, 100), (10, 90)), 400), (((10, 10), (1, 100)), 135)])
def test_burn_in_is_a_fraction_of_records_and_of_time(tmp_path, jobs, end):
    # Jobs given as (interval, records), after 5000 steps without a log. In the first run, 40 % of
    # the records come from the first 76 of the 1000 steps. In the second, 40 % of the steps contain
    # 8 of the 110 records.
    steps = [5000]
    for interval, records in jobs:
        steps += [steps[-1] + interval * (k + 1) for k in range(records)]
    del steps[0]
    for last, fraction in ((end - 1, 0.0), (end, 1 / sum(step >= 5000 + end for step in steps))):
        _write(tmp_path / "run.pro", [(step, 4.0, {"3": int(step <= 5000 + last), "7": 0}) for step in steps])
        assert _acidAt4(tmp_path).fraction == pytest.approx(fraction)


@pytest.mark.parametrize("files", ["one", "each"])
def test_job_overlapping_the_previous_one_continues_run(tmp_path, files):
    # Three jobs of 100 records, each continued from files that were 10 records old when the job was
    # killed. The run leaves its starting state (protonated) after 35 % of the whole run, which is
    # after the first 40 % of the first job.
    whole = [1] * 100 + [0] * 180
    jobs = [_acid(whole[first:first + 100], first=first + 1) for first in (0, 90, 180)]
    if files == "one":                                       # all jobs wrote to one log, whose steps go back
        _write(tmp_path / "run.pro", [record for job in jobs for record in job])
    else:
        for number, job in enumerate(jobs):
            _write(tmp_path / f"job{number}.pro", job)
    point = _acidAt4(tmp_path)
    assert (point.fraction, point.numTransitions, point.numSamples) == (0.0, 0, 78 + 100)        # from step 113
    # Both records of a step written by two jobs are kept, and there is no transition between them.
    residues, series = seriesByPH(str(tmp_path / "*.pro"))
    assert [states["3"] for states in series[4.0]] == whole[:100] + whole[90:190] + whole[180:]
    point = _acidAt4(tmp_path, burnin=0.0)
    assert (point.numTransitions, point.numSamples) == (1, 300)


@pytest.mark.parametrize("files", ["one", "each"])
def test_job_that_dies_at_once_is_not_a_separate_run(tmp_path, files, recwarn):
    # The second job wrote three records, and the third job started where the second one had
    # started. The run leaves its starting state after one third.
    whole = [1] * 70 + [0] * 120
    jobs = [_acid(whole[:100]), _acid(whole[90:93], first=91), _acid(whole[90:], first=91)]
    if files == "one":
        _write(tmp_path / "run.pro", [record for job in jobs for record in job])
    else:
        for number, job in enumerate(jobs):
            _write(tmp_path / f"job{number}.pro", job)
    point = _acidAt4(tmp_path)
    assert (point.fraction, point.numTransitions, point.numSamples) == (0.0, 0, 24 + 3 + 100)    # from step 77
    assert _order(tmp_path) == whole[:100] + whole[90:93] + whole[90:] and not recwarn


@pytest.mark.parametrize("name", ["replica{replica}", "job{job}_replica{replica}", "replica{replica}_job{job}"])
@pytest.mark.parametrize("jobs, silent", [
    (((1, 40), (36, 38), (36, 200)), 0),                     # the second job failed after three rounds
    (((1, 40), (36, 36), (36, 200)), 2),                     # or in the first round, when two replicas had not written yet
    (((1, 42), (41, 200)), 2)])                              # a job is killed within a round, shortly after a checkpoint
def test_exchange_burn_in_spans_all_its_jobs(tmp_path, recwarn, name, jobs, silent):
    ladder = [3.0, 4.0, 5.0, 6.0]

    def write(start):
        """The run leaves its starting state after some steps. Until then the state of the acid is
        the number of the job."""
        logs = {}
        for number, (first, last) in enumerate(jobs, 1):
            for replica in range(4):
                left_out = number == len(jobs) - 1 and replica < silent
                logs.setdefault(name.format(job=number, replica=replica), []).append(
                    [(step, ladder[(replica + number * step) % 4], {"3": number if step <= start else 0, "7": 0})
                     for step in range(first, last + 1 - left_out)])
        for log, parts in logs.items():
            _write(tmp_path / f"{log}.pro", [record for part in parts for record in part])
        return [record for parts in logs.values() for part in parts for record in part]

    records = write(79)                          # of 200 steps, and a step written by two jobs can count twice in one log
    acid = TitrationCurves.fromLogs(str(tmp_path / "*.pro")).sites[0]
    assert [(point.pH, point.fraction) for point in acid.points] == [(pH, 0.0) for pH in ladder]
    assert sum(len(_order(tmp_path, pH)) for pH in ladder) == len(records) and not recwarn
    if "job" in name or not silent:                          # otherwise one record is assigned to the next job
        for pH in ladder:
            states = [states["3"] for _, at, states in records if at == pH]
            assert _order(tmp_path, pH) == sorted(filter(None, states)) + [0] * states.count(0)
    write(81)                                                # the first step after the burn-in
    assert all(p.fraction > 0 for p in TitrationCurves.fromLogs(str(tmp_path / "*.pro")).sites[0].points)


def _writeAll(folder, **logs):
    """Write these logs and remove all others."""
    for path in folder.glob("*.pro"):
        path.unlink()
    for name, records in logs.items():
        _write(folder / f"{name}.pro", records)


def test_records_of_one_log_count_as_one_run(tmp_path, recwarn):
    # The second replicate went back to step 30, where the first one stopped, but it continued in
    # its own log.
    started, ran = [1] * 40, [0] * 60
    _writeAll(tmp_path, a=_acid([0] * 30), b=_acid([1] * 50) + _acid([2] * 60, first=31))
    assert _order(tmp_path) == [0] * 30 + [1] * 50 + [2] * 60
    assert _acidAt4(tmp_path, burnin=0.5).fraction == (5 + 45) / (15 + 5 + 45)          # from step 16, and from step 46
    # A run that was restarted from its first step has a burn-in each time, however far it got
    # before.
    _writeAll(tmp_path, a=_acid(started + ran) + _acid(started + ran) + _acid(started[:20]))
    assert _acidAt4(tmp_path).fraction == 0.0 and _acidAt4(tmp_path).numSamples == 120
    # This holds at every pH that the run was at.
    _writeAll(tmp_path, a=_acid(started + ran) + [(step, 6.0, {"3": 0, "7": 0}) for step in range(51, 101)])
    assert sorted(seriesByPH(tmp_path / "a.pro")[1]) == [4.0, 6.0] and _acidAt4(tmp_path).fraction == 0.0
    # The next job of a run can have a log of its own.
    _writeAll(tmp_path, a=_acid([1] * 30) + _acid([1] * 80 + [0] * 20), b=_acid([0] * 100, first=101))
    assert _acidAt4(tmp_path).fraction == 0.0 and not recwarn


@pytest.mark.parametrize("jobs", [
    ((1, 200, 1), (201, 400, 1), (401, 600, 1), (201, 1600, 1)),     # the last job continues from the files of the first
    ((2, 200, 2), (202, 430, 2), (201, 1200, 1)),                    # or it began its records before a job that failed
    ((1, 200, 1), (201, 1000, 1), (201, 250, 1)),                    # or it has only just started
    ((1, 1000, 1), (101, 390, 1), (51, 250, 1))])                    # the first job got furthest
def test_job_may_continue_from_older_files(tmp_path, recwarn, jobs):
    end = 1 + 0.4 * (max(last for _, last, _ in jobs) - 1)
    for ladder in ([4.0], [4.0, 5.0, 6.0]):                          # one run, or the replicas of an exchange
        _writeAll(tmp_path, **{
            f"job{number}_{replica}": [(step, ladder[(replica + step * number) % len(ladder)],
                                        {"3": int(step < end - 2), "7": 0}) for step in range(first, last + 1, every)]
            for number, (first, last, every) in enumerate(jobs) for replica in range(len(ladder))})
        curves = TitrationCurves.fromLogs(str(tmp_path / "*.pro"))
        assert [point.fraction for point in curves.sites[0].points] == [0.0] * len(ladder) and not recwarn


def test_replica_log_may_end_before_the_others(tmp_path):
    # The logs could for example have been copied while the exchange was running. The states in the
    # first 40 % of the run are protonated.
    ladder = [4.0, 5.0]
    logs = [[(step, ladder[(replica + step // 50) % 2], {"3": int(step < 400), "7": 0}) for step in range(1, 1001)]
            for replica in (0, 1)]
    _writeAll(tmp_path, a=logs[0], b=logs[1][:500])
    assert [point.fraction for point in TitrationCurves.fromLogs(str(tmp_path / "*.pro")).sites[0].points] == [0.0, 0.0]


@pytest.mark.parametrize("other", ["next job", "first step", "more replicates"])
def test_runs_at_another_ph_do_not_change_burn_in(tmp_path, recwarn, other):
    # Three replicates at pH 4 start at the same step, each with its own log. 600 records of the
    # long one count, and 180 of each of the others.
    short = {name: _acid([1] * 300) for name in "bc"}
    at6 = {"next job": dict(x=range(1, 501), y=range(501, 1001)), "first step": dict(x=range(20, 1500)),
           "more replicates": dict(x=range(1, 3001), y=range(1, 2001), z=range(1, 101))}[other]
    logs = {name: [(step, 6.0, {"3": 0, "7": 0}) for step in steps] for name, steps in at6.items()}
    _writeAll(tmp_path, a=_acid([0] * 1000), **short, **logs)
    point = _acidAt4(tmp_path)
    assert (point.fraction, point.numSamples) == (360 / 960, 960) and not recwarn
    # One run at pH 4 whose second job continued from older files. 60 records of the first job
    # count, and all 40 of the second.
    _writeAll(tmp_path, a=_acid([1] * 40 + [0] * 60), b=_acid([1] * 40, first=51), **logs)
    assert _acidAt4(tmp_path).fraction == 40 / 100 and not recwarn


def test_ambiguous_continuation_of_replicates_warns(tmp_path, recwarn):
    # Two replicates, one three times as long as the other, where every job wrote its own log.
    _writeAll(tmp_path, a1=_acid([1] * 40 + [0] * 10), a2=_acid([0] * 50, first=51),
              b1=_acid([1] * 120 + [0] * 30), b2=_acid([0] * 160, first=141))
    with pytest.warns(UserWarning, match=r"^Several runs begin at step 1, and a later job may have continued any of them \(.*a2\.pro and 1 "
                                         r"more\)\. The shorter ones therefore lose more") as said:
        point = _acidAt4(tmp_path)
    assert len(said) == 1 and said[0].filename == __file__                  # it points to the line that passed the logs
    assert (point.fraction, point.numSamples) == (0.0, 30 + 160)               # from step 121, with no burn-in records
    # Such a log is named once, although it contains two jobs. The short replicate has one log and
    # loses all of it.
    _writeAll(tmp_path, a=_acid([1] * 90), b1=_acid([1] * 100 + [0] * 50),
              b2=_acid([0] * 60, first=141) + _acid([0] * 60, first=191))
    # At another pH one run also has a later job. It is not named, because there the assignment is
    # known.
    at6 = [(step, 6.0, {"3": 0, "7": 0}) for step in range(1, 31)]
    _write(tmp_path / "c1.pro", at6[:10])
    _write(tmp_path / "c2.pro", at6[10:])
    with pytest.warns(UserWarning, match=r"any of them \(\S*b2\.pro\)\. ") as said:
        assert _acidAt4(tmp_path).fraction == 0.0
    assert len(said) == 1
    # A first job that failed and was restarted looks the same. Its records do not count.
    _writeAll(tmp_path, job1=_acid([1] * 30), job2=_acid([1] * 80 + [0] * 20), job3=_acid([0] * 100, first=101))
    with pytest.warns(UserWarning, match="If the first job at a pH failed and was started again, leave out the log of"):
        assert _acidAt4(tmp_path).fraction == 0.0
    # The same holds for a log that was started by a later job and also contains the run from its
    # beginning.
    _writeAll(tmp_path, job1=_acid([1] * 50), rest=_acid([1] * 30 + [0] * 20, first=51) + _acid([1] * 80 + [0] * 120))
    with pytest.warns(UserWarning, match=r"any of them \(\S*rest\.pro\)"):
        assert _acidAt4(tmp_path).fraction == 0.0


def test_no_transition_is_counted_where_steps_go_back(tmp_path):
    _write(tmp_path / "one.pro", _acid([1] * 10) + _acid([0] * 10, first=8))
    point = _acidAt4(tmp_path, burnin=0.0)
    assert (point.fraction, point.numTransitions, point.numSamples) == (0.5, 0, 20)
    assert TitrationCurves.fromLogs(tmp_path / "one.pro").sites[0].numChanges == 0


def test_ph_scan_removes_burn_in_at_each_ph(tmp_path):
    # One simulation and one log, with 100 steps at pH 4 and 300 at pH 5.
    for more in (0, 1):                                      # protonated until the burn-in is over, or one record longer
        _write(tmp_path / "scan.pro", [(step, 4.0, {"3": int(step <= 40 + more), "7": 0}) for step in range(1, 101)]
               + [(100 + step, 5.0, {"3": int(step <= 120 + more), "7": 0}) for step in range(1, 301)])
        points = TitrationCurves.fromLogs(tmp_path / "scan.pro").sites[0].points
        assert [(point.pH, point.fraction) for point in points] == [(4.0, more / 60), (5.0, more / 180)]


def test_records_with_one_step_stay_in_one_run(tmp_path):
    # With sweeps but no dynamics between them, every record has the same step as the previous one.
    _write(tmp_path / "one.pro", _acid([k % 2 for k in range(100)], every=0))
    residues, series = seriesByPH(tmp_path / "one.pro")
    assert [states["3"] for states in series[4.0]] == [k % 2 for k in range(100)]
    assert _acidAt4(tmp_path).numTransitions == 59
    assert TitrationCurves.fromLogs(tmp_path / "one.pro").sites[0].numChanges == 99       # from the first record on


def test_repeated_replica_exchange_runs_are_kept_apart(tmp_path):
    # Two replicas on two pH values are run twice. The first run is continued from files that are
    # older than its last record.
    ladder = [3.0, 6.0]

    def replicas(run, steps, swaps):
        """Return the records of both replicas, where the state gives the run, so the series shows
        where each record is from."""
        return [[(step, ladder[(replica + swaps(step)) % 2], {"3": run, "7": replica}) for step in steps]
                for replica in (0, 1)]

    first = replicas(0, range(1, 11), lambda step: step % 2)
    tail = replicas(1, range(8, 15), lambda step: (step + (step != 9)) % 2)     # different swaps than before, except for one
    second = replicas(2, range(1, 11), lambda step: step // 3 % 2)
    for replica in (0, 1):
        _write(tmp_path / f"a_{replica}.pro", first[replica] + tail[replica])
        _write(tmp_path / f"b_{replica}.pro", second[replica])
    residues, series = seriesByPH(str(tmp_path / "*.pro"))
    for pH in ladder:
        assert [states["3"] for states in series[pH]] == [0] * 10 + [2] * 10 + [1] * 7
    # The same case, but each job wrote its own logs and the second run is longer than the first.
    tail = replicas(1, range(8, 31), lambda step: (step + (step != 9)) % 2)
    for replica in (0, 1):
        _write(tmp_path / f"f1_{replica}.pro", first[replica])
        _write(tmp_path / f"f2_{replica}.pro", tail[replica])
    residues, series = seriesByPH(str(tmp_path / "f*.pro"))
    for pH in ladder:
        assert [states["3"] for states in series[pH]] == [0] * 10 + [1] * 23
    # One job failed at once and one was run again to its end, in logs that contain all jobs. The
    # records of both replicas must come before those of the next job, whatever their pH.
    for replica in (0, 1):
        jobs = [[(step, ladder[(replica + swap) % 2], {"3": job, "7": 0}) for step in steps] for job, steps, swap in
                ((0, range(1, 11), 0), (1, range(8, 10), 0), (2, range(8, 15), 0), (3, range(8, 15), 1))]
        _write(tmp_path / f"e_{replica}.pro", [record for job in jobs for record in job])
    residues, series = seriesByPH(str(tmp_path / "e_*.pro"))
    for pH in ladder:
        assert [states["3"] for states in series[pH]] == [0] * 10 + [1] * 2 + [2] * 7 + [3] * 7


def test_logs_sorted_by_ph_raise_a_warning(tmp_path):
    # In a sorted log another replica can be at the pH in the next record. A site that never changed
    # its state then appears to change it and gets a pKa like any other.
    for pH, flags in ((3.0, [1, 1]), (4.0, [1, 0]), (5.0, [0, 0])):
        _write(tmp_path / f"pH_{pH:g}.pro", [(k + 1, pH, {"3": flags[k % 2], "7": 0}) for k in range(200)], sortedByPH=True)
    with pytest.warns(UserWarning, match=r"^These logs were sorted by pH \(protonica demux\)\..*Pass the logs that the replicas wrote instead\.$") as said:
        curves = TitrationCurves.fromLogs(str(tmp_path / "*.pro"))
    assert len(said) == 1 and said[0].filename == __file__
    assert [site.numChanges for site in curves.sites] == [None, None] and curves.sites[0].pKa == pytest.approx(4.0)
    curves.writeJSON(str(tmp_path / "pka.json"))
    assert json.loads((tmp_path / "pka.json").read_text())["sites"][0]["n_changes"] is None
    # Together with the logs they were made from, every record would count twice.
    _write(tmp_path / "replica_0.pro", _acid([1, 0] * 100))
    with pytest.raises(ValueError, match=r"^pH_3\.pro was sorted by pH \(protonica demux\) and replica_0\.pro was not\."):
        TitrationCurves.fromLogs(str(tmp_path / "*.pro"))


def test_frame_logs_among_protonation_logs_are_left_out(tmp_path, capsys):
    # "replica_*.pro" also matches the frame logs written next to the trajectories. They have one
    # record per saved frame, a subset in time of the protonation logs. Counting them too would
    # weight those times twice.
    sweeps = [(100 * (k + 1), 4.0, {"3": k % 2, "7": 0}) for k in range(20)]
    _write(tmp_path / "replica_0.pro", sweeps)
    _write(tmp_path / "replica_0.frames.pro", sweeps[4::5], format=FRAME_LOG_FORMAT)
    with pytest.warns(UserWarning, match=r"1 frame log left out \(replica_0.frames.pro\)"):
        residues, series = seriesByPH(str(tmp_path / "replica_*.pro"))
    assert len(series[4.0]) == 20
    with pytest.warns(UserWarning, match="frame log left out"):
        curves = TitrationCurves.fromLogs(str(tmp_path / "replica_*.pro"), burnin=0.0)
    assert curves.numLogs == 1
    # The command line reports this in its output and not as a warning, because this pattern is the
    # usual one there.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert main([str(tmp_path / "replica_*.pro")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("1 frame log left out (replica_0.frames.pro), because the curves are")
    assert "\n1 logs, pH 4, " in printed

    # Frame logs alone are analyzed like any log and give the states of the saved frames. A record
    # that marks a frame with unknown states has no pH to be counted at.
    _write(tmp_path / "replica_0.frames.pro",
           sweeps[4::5] + [(-1, math.nan, {"3": 0, "7": 0})], format=FRAME_LOG_FORMAT)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        residues, series = seriesByPH(str(tmp_path / "replica_*.frames.pro"))
        curves = TitrationCurves.fromLogs(str(tmp_path / "replica_*.frames.pro"), burnin=0.0)
    assert list(series) == [4.0] and len(series[4.0]) == 4 and curves.numLogs == 1


def test_logs_of_different_systems_are_refused(tmp_path):
    _write(tmp_path / "one.pro", [(1, 4.0, {"3": 0, "7": 0})])
    other = dict(_HEADER, residues={"3": _HEADER["residues"]["3"]})
    with CpHMDLogWriter.create(str(tmp_path / "two.pro"), other, overwrite=True, sync=False) as log:
        log.append(step=1, time=0.0, pH=5.0, states={"3": 1})
    with pytest.raises(ValueError, match="does not have the same titratable residues"):
        seriesByPH(str(tmp_path / "*.pro"))
    CpHMDLogWriter.create(str(tmp_path / "two.pro"), other, overwrite=True, sync=False).close()
    assert len(seriesByPH(str(tmp_path / "*.pro"))[1][4.0]) == 1                    # an empty log is left out
    with pytest.raises(FileNotFoundError):
        seriesByPH(str(tmp_path / "nothing_*.pro"))


def test_missing_log_is_refused(tmp_path):
    # One of several paths is missing. The curves must not silently be made without that pH.
    for pH in (3.0, 4.0):
        _write(tmp_path / f"pH_{pH:g}.pro", [(k, pH, {"3": k % 2, "7": 0}) for k in range(20)])
    there = [str(tmp_path / "pH_3.pro"), tmp_path / "pH_4.pro"]
    assert TitrationCurves.fromLogs(there).pHValues == [3.0, 4.0]
    for missing in (str(tmp_path / "pH_5.pro"), tmp_path / "pH_5*.pro"):
        for read in (seriesByPH, TitrationCurves.fromLogs):
            with pytest.raises(FileNotFoundError, match="No file matches '.*pH_5"):
                read([*there, missing])
    with pytest.raises(ValueError, match="No protonation logs were given"):
        TitrationCurves.fromLogs([])


def test_existing_file_name_is_not_read_as_pattern(tmp_path):
    # Read as a pattern, "run[1].pro" matches run1.pro. When both files exist, the named file must
    # be read and not the other run.
    _write(tmp_path / "run[1].pro", [(k, 4.0, {"3": k % 2, "7": 0}) for k in range(20)])
    _write(tmp_path / "run1.pro", [(k, 6.0, {"3": k % 2, "7": 0}) for k in range(20)])
    assert TitrationCurves.fromLogs(tmp_path / "run[1].pro").pHValues == [4.0]
    assert TitrationCurves.fromLogs([str(tmp_path / "run[1].pro"), tmp_path / "run1.pro"]).pHValues == [4.0, 6.0]
    assert TitrationCurves.fromLogs(str(tmp_path / "run[12].pro")).pHValues == [6.0]      # no file has this name, so it is a pattern


def test_log_found_under_two_names_counts_once(tmp_path, monkeypatch):
    # A script keeps "latest.pro" as a link to the log of its last job, and "*.pro" matches both.
    _write(tmp_path / "run1.pro", [(k, 6.0, {"3": k % 2, "7": 0}) for k in range(20)])
    monkeypatch.chdir(tmp_path)
    for link in (os.symlink, os.link):
        link("run1.pro", "latest.pro")
        for given in ("*.pro", ["run1.pro", "latest.pro"], ["run1.pro", "./run1.pro", tmp_path / "run1.pro"]):
            assert TitrationCurves.fromLogs(given, burnin=0.0).sites[0].points[0].numSamples == 20
        assert _expand("*.pro") == ["latest.pro"]            # whatever order the directory lists them in
        os.remove("latest.pro")


@pytest.mark.parametrize("burnin", [1.0, 40, -0.1, float("nan")])
def test_burn_in_outside_zero_to_one_is_refused(tmp_path, burnin):
    _write(tmp_path / "pH_4.pro", [(k, 4.0, {"3": k % 2, "7": 0}) for k in range(20)])
    with pytest.raises(ValueError, match=f"burnin is the fraction .* not {burnin:g}"):
        TitrationCurves.fromLogs(str(tmp_path / "pH_4.pro"), burnin=burnin)


def _curve(*points, resname="AS4", chain="A", changes=None):
    """Return the fitted curve of one site from ``(pH, fraction, transitions[, verdict])`` points."""
    site = SiteCurve("3", resname, 52, chain, [
        CurvePoint(pH, fraction, 0.01, transitions, 1000, verdict[0] if verdict else
                   f"UNDER-SAMPLED ({transitions} transitions)" if transitions < 30 else "equilibrated within error")
        for pH, fraction, transitions, *verdict in points], **({} if changes is None else {"numChanges": changes}))
    return TitrationCurves([site], [p.pH for p in site.points], len(site.points), 0.4).sites[0]


def _titrated(number, pKa=4.5, n=1.0, pH=tuple(range(1, 9))):
    """Return the curves of ``number`` sites that titrate as expected."""
    sites = [SiteCurve(str(k), "AS4", 10 + k, "A", [CurvePoint(float(at), float(hill(at, pKa, n)), 0.02, 40, 1000,
                                                              "equilibrated within error") for at in pH])
             for k in range(number)]
    return TitrationCurves(sites, [float(at) for at in pH], len(pH), 0.4)


@pytest.mark.parametrize("number, rows, columns", [(1, 1, 1), (2, 1, 2), (3, 1, 3), (4, 1, 4), (6, 2, 4)])
def test_figure_has_one_panel_per_site_with_shared_limits(number, rows, columns):
    pytest.importorskip("matplotlib")
    figure = _titrated(number)._figure({10: 4.0}, "My protein", 4)
    figure.draw_without_rendering()
    drawn = [panel for panel in figure.axes if panel.axison]
    assert len(drawn) == number and len(figure.axes) == rows * columns        # no row or column is without a site
    assert [panel.get_title("left") for panel in drawn] == [f"AS4 {10 + k} (A)" for k in range(number)]
    assert all(re.search(r" 4\.50 ± 0\.0[1-9]$", panel.get_title("right")) for panel in drawn)
    assert {(panel.get_xlim(), panel.get_ylim()) for panel in drawn} == {((0.5, 8.5), (-0.08, 1.08))}
    # The axes are labeled and numbered where they can be read, below each column and left of each
    # row.
    below = [k for k, panel in enumerate(figure.axes) if panel.get_xlabel() == "pH"]
    assert below == [k for k in range(number) if k + columns >= number]
    assert [k for k, panel in enumerate(drawn) if panel.xaxis.get_ticklabels()] == below     # it lists those that are shown
    assert [panel.get_ylabel() for panel in drawn] == ["protonated fraction" if k % columns == 0 else "" for k in range(number)]
    legend, = figure.legends
    assert legend.get_title().get_text() == "My protein" and len(legend.get_texts()) == 4
    assert len(_titrated(number)._figure(None, "", 4).legends[0].get_texts()) == 3           # no reference to explain
    # Nothing is drawn over the panel titles.
    top = max(panel.get_tightbbox().y1 for panel in drawn)
    assert legend.get_window_extent().y0 >= top - 1.0 and legend.get_window_extent().x1 <= figure.bbox.width


def test_unsampled_pka_is_not_drawn_or_labeled():
    pytest.importorskip("matplotlib")
    curves = _sampledAtTheEdge()
    figure = curves._figure(None, "", 5)
    assert [panel.get_title("right") for panel in figure.axes][1:] == [
        "barely titrates in range", "pKa outside sampled pH", "pKa outside sampled pH", "barely titrates in range"]
    assert {panel.get_xlim() for panel in figure.axes} == {(0.5, 8.5)}                       # and it does not stretch any axis
    marked = [len([c for c in panel.collections if len(c.get_paths()) == 1]) for panel in figure.axes]
    assert [marked[0] - count for count in marked] == [0, 1, 1, 1, 1]                        # the line of the fitted pKa


def test_figure_curves_cover_only_the_sampled_ph():
    pytest.importorskip("matplotlib")
    curves = _titrated(2)
    curves.sites[1].points = curves.sites[1].points[2:6]                                     # this one at pH 3 to 6
    figure = curves._figure({10: 0.6, 11: 8.6}, "", 5)
    drawn = [max(panel.lines, key=lambda line: len(line.get_xdata())).get_xdata() for panel in figure.axes]
    assert [(line[0], line[-1]) for line in drawn] == [(1.0, 8.0), (3.0, 6.0)]
    assert {panel.get_xlim() for panel in figure.axes} == {(0.5, 8.5)}


def test_figure_title_gives_ph_interval_of_step_curve():
    pytest.importorskip("matplotlib")
    points = [CurvePoint(pH, fraction, 0.0, 40, 1000, "equilibrated within error")
              for pH, fraction in ((3.0, 1.0), (4.0, 1.0), (5.0, 0.0), (6.0, 0.0))]
    name = SiteCurve("3", "AS4", 52, "A", points), SiteCurve("4", "AS4", 1052, "heavy chain", points, insertionCode="B")
    figure = TitrationCurves([name[0]], [3.0, 4.0, 5.0, 6.0], 4, 0.4)._figure({52: 4.5}, "", 4)
    panel, = figure.axes
    assert panel.get_title("right").endswith(" 4 to 5") and "\n" not in panel.get_title("left")
    assert not [line for line in panel.collections if len(line.get_paths()) == 1]             # no line of a fitted pKa
    assert [line.get_xdata() for line in panel.lines if len(line.get_xdata()) == 2] == [[4.5, 4.5]]      # and the reference
    # If a title is long, the result moves below it, because both would not fit on one line of the
    # panel.
    figure = TitrationCurves(list(name), [3.0, 4.0, 5.0, 6.0], 4, 0.4)._figure(None, "", 4)
    figure.draw_without_rendering()
    assert [panel.get_title("left") for panel in figure.axes] == ["AS4 52 (A)\n", "AS4 1052B (heavy chain)\n"]


def _sampledAtTheEdge():
    """Return the curves of one site that titrates as expected and of four whose pKa the points do
    not bracket."""
    curves = _titrated(5)
    for site, fractions in zip(curves.sites[1:], [
            [1.0] * 7 + [0.98],                                             # it hardly begins to fall
            [1.0] * 5 + [0.95, 0.8, 0.6],                                   # less than half of the fall is seen
            [1.0] * 7 + [0.7],                                              # also for the steepest curve that the fit allows
            [0.62, 0.6, 0.58, 0.55, 0.5, 0.48, 0.45, 0.42]]):               # half protonated at pH 5 and hardly falling
        for point, fraction in zip(site.points, fractions):
            point.fraction, point.sem = fraction, 0.01
    curves = TitrationCurves(curves.sites, curves.pHValues, 8, 0.4)
    assert [site.pKa > 8.0 for site in curves.sites] == [False, True, True, True, False]
    return curves


def test_table_and_json_agree_on_which_pka_have_errors(tmp_path, capsys):
    curves = _sampledAtTheEdge()
    assert curves.sites[3].note == "pKa outside sampled pH (extrapolated), Hill n at its bound"
    curves.printTable()
    curves.writeJSON(str(tmp_path / "pka.json"))
    printed = [line for line in capsys.readouterr().out.splitlines() if "AS4" in line]
    written = json.loads((tmp_path / "pka.json").read_text())["sites"]
    for site, line, entry in zip(curves.sites, printed, written):
        assert ("±" in line) == (entry["pka_sd"] is not None) == math.isfinite(site.pKaSD)
        assert f"{site.pKa:.2f}" in line and entry["pka_fit"] == round(site.pKa, 2)
    assert [math.isfinite(site.pKaSD) for site in curves.sites] == [True, False, False, False, False]


def test_comparison_leaves_out_and_names_unsampled_sites(tmp_path, capsys):
    curves = _sampledAtTheEdge()
    reference = {10: 4.0, 11: 9.0, 12: 8.5, 14: 5.0, 15: None, 99: 3.0}      # 13 has none, and 99 does not exist
    stats = curves.compare(reference)
    assert stats["n"] == 1 and stats["mae"] == stats["rmse"] == pytest.approx(0.5, abs=0.01)
    assert stats["leftOut"] == ["AS4 11 (A)", "AS4 12 (A)", "AS4 14 (A)"]
    curves.printTable(reference)
    printed = capsys.readouterr().out
    assert "compared with the reference for 1 sites:  MAE 0.50, RMSE 0.50" in printed
    assert "not compared, because their error is not known:  AS4 11 (A), AS4 12 (A), AS4 14 (A)\n" in printed
    assert [("+" in line.split("note")[0].split("barely")[0]) for line in printed.splitlines() if line.startswith("  AS4")] == \
        [True, False, False, False, False]
    curves.writeJSON(str(tmp_path / "pka.json"), reference)
    written = json.loads((tmp_path / "pka.json").read_text())["sites"]
    assert [entry["delta"] for entry in written] == [0.5, None, None, None, None]
    assert [entry["pka_ref"] for entry in written] == [4.0, 9.0, 8.5, None, 5.0]
    # One of the two lines is printed, when no site can be compared or when all can.
    assert curves.compare({11: 9.0}) == {"n": 0, "mae": pytest.approx(math.nan, nan_ok=True),
                                         "rmse": pytest.approx(math.nan, nan_ok=True), "leftOut": ["AS4 11 (A)"]}
    curves.printTable({11: 9.0})
    assert "compared with the reference" not in capsys.readouterr().out
    curves.printTable({10: 4.0})
    assert "not compared" not in capsys.readouterr().out


def test_comparison_leaves_out_rarely_changing_site():
    # Such a pKa was off by one to two units when all replicas started with the proton.
    curves = _titrated(3)
    for site, changes in zip(curves.sites, (5, 6, None)):
        site.numChanges = changes
    curves = TitrationCurves(curves.sites, curves.pHValues, 8, 0.4)
    assert [math.isfinite(site.pKa) for site in curves.sites] == [True] * 3
    assert curves.compare({10: 2.5, 11: 4.0, 12: 4.0}) == {"n": 2, "mae": pytest.approx(0.5), "rmse": pytest.approx(0.5),
                                                           "leftOut": ["AS4 10 (A)"]}
    pytest.importorskip("matplotlib")
    titles = [panel.get_title(loc="right") for panel in curves._figure(None, "", 3).axes]
    assert titles[0].endswith(" 4.50 ± ?") and not any(title.endswith("?") for title in titles[1:])


def test_plotting_does_not_change_pyplot_session(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    from matplotlib import pyplot
    before = matplotlib.get_backend()
    try:
        pyplot.switch_backend("svg")                      # like the backend of a notebook or a window
        pyplot.figure()
        shown = pyplot.get_fignums()
        assert _titrated(1).plot(str(tmp_path / "curves.png")) is True
        assert matplotlib.get_backend() == "svg" and pyplot.get_fignums() == shown
    finally:
        pyplot.close("all")
        pyplot.switch_backend(before)
    with open(tmp_path / "curves.png", "rb") as written:
        assert written.read(8) == b"\x89PNG\r\n\x1a\n"


def test_missing_matplotlib_warns_and_writes_no_figure(tmp_path, monkeypatch):
    for name in ("matplotlib", "matplotlib.figure", "matplotlib.lines"):
        monkeypatch.setitem(sys.modules, name, None)      # the import fails
    with pytest.warns(UserWarning, match="matplotlib is not installed") as caught:
        assert _titrated(1).plot(str(tmp_path / "curves.png")) is False
    assert caught[0].filename == __file__ and not (tmp_path / "curves.png").exists()


def test_all_or_nothing_pka_is_reported_as_interval(tmp_path, capsys):
    # Each of the four runs reached its state during the burn-in and stayed there.
    site = _curve((3.2, 1.0, 0), (3.6, 1.0, 0), (4.4, 0.0, 0), (4.8, 0.0, 0), changes=4)
    assert 3.6 < site.pKa < 4.4 and math.isnan(site.pKaSD) and math.isnan(site.hillN)
    assert site.note == ("all or nothing at every pH, so the pKa is between 3.6 and 4.4, "
                         "4 changes of state in all logs, too few for an error")
    curves = TitrationCurves([site], [3.2, 3.6, 4.4, 4.8], 4, 0.4)
    curves.printTable()
    assert capsys.readouterr().out.splitlines()[-1].split()[:6] == ["AS4", "52", "(A)", "4.00", "--", "all"]
    curves.writeJSON(str(tmp_path / "pka.json"))
    written = json.loads((tmp_path / "pka.json").read_text())["sites"][0]
    assert written["hill_n"] is None and written["note"] == site.note and written["n_changes"] == 4
    curves.plot(str(tmp_path / "curves.png"))                 # a pKa without a curve through the points
    # The two points next to the pKa are named if they have few transitions. The points further out
    # are not checked.
    site = _curve((3.0, 0.99, 12), (4.0, 0.985, 40), (5.0, 0.01, 8), (6.0, 0.0, 0))
    assert site.note == "all or nothing at every pH, so the pKa is between 4 and 5, under-sampled at pH 5"
    assert 4.0 < site.pKa < 5.0 and math.isnan(site.pKaSD) and math.isnan(site.hillN)      # no number that the fit gives them means anything
    # Three records out of a hundred in the other state count for something.
    assert _curve((3.0, 1.0, 40), (4.0, 0.97, 40), (5.0, 0.0, 40), (6.0, 0.0, 40)).note == "Hill n at its bound"
    # Stuck runs need not be in the expected order.
    site = _curve((3.0, 1.0, 40), (4.0, 0.0, 40), (5.0, 1.0, 40), (6.0, 0.0, 40))
    assert site.note == "all or nothing at every pH, so the pKa is between 3 and 6"


def test_site_without_state_change_has_no_pka():
    # The fractions are those of the starting states of the runs. Runs that start in the state
    # favored by their pH give a curve before the first step.
    site = _curve((3.2, 1.0, 0), (3.6, 1.0, 0), (4.4, 0.0, 0), (4.8, 0.0, 0), changes=0)
    assert all(math.isnan(value) for value in (site.pKa, site.pKaSD, site.hillN))
    assert site.note == "no change of state in any log"
    site = _curve((3.0, 1.0, 0), (4.0, 1.0, 0), (5.0, 1.0, 0), changes=0)
    assert math.isnan(site.pKa) and site.note == "barely titrates in range, no change of state in any log"


def test_few_state_changes_are_noted_despite_transitions():
    # The replicas of an exchange carry their states along, so a point can show hundreds of
    # transitions of a site that itself changed its state seven times.
    points = (2.0, 0.99, 300), (3.0, 0.9, 300), (4.0, 0.5, 300), (5.0, 0.1, 300), (6.0, 0.01, 300)
    site = _curve(*points, changes=7)
    assert site.note == "under-sampled, only 7 changes of state in all logs" and math.isfinite(site.pKaSD)
    assert _curve(*points, changes=700).note == ""


@pytest.mark.parametrize("changes", [0, 4])
def test_exchanges_do_not_count_as_state_changes(tmp_path, changes):
    # Four replicas on four pH values, where neighbors swap at every other record, and two replicas
    # are protonated from start to end. At one pH the state changes as replicas come and go, and the
    # result looks like a curve.
    ladder, at, logs = [3.0, 4.0, 5.0, 6.0], [0, 1, 2, 3], [[] for _ in range(4)]
    rng = np.random.default_rng(3)
    for step in range(1, 2001):
        for replica, rung in enumerate(at):
            flag = int(replica < 2 and not (changes and replica == 0 and step in (500, 502)))
            logs[replica].append((step, ladder[rung], {"3": flag, "7": 0}))
        for low in range(step % 2, 3, 2):
            a, b = at.index(low), at.index(low + 1)
            if rng.random() < (0.05 if a < 2 <= b else 1.0):           # the protonated replicas stay at low pH
                at[a], at[b] = low + 1, low
    for replica, records in enumerate(logs):
        _write(tmp_path / f"replica_{replica}.pro", records)
    site = TitrationCurves.fromLogs(str(tmp_path / "*.pro")).sites[0]
    assert site.numChanges == changes
    assert all(point.numTransitions > 30 for point in site.points[1:3])
    if changes == 0:
        assert math.isnan(site.pKa) and site.note == "no change of state in any log"
    else:
        assert math.isfinite(site.pKa) and math.isnan(site.pKaSD)
        assert site.note.startswith("4 changes of state in all logs, too few for an error")


def test_note_names_undersampled_points_that_set_pka():
    drifting = "STILL DRIFTING"
    # The outer points also have few transitions, as they do in a good run.
    good = _curve((2.0, 0.99, 4), (3.0, 0.85, 20), (4.0, 0.5, 900), (5.0, 0.15, 20), (6.0, 0.01, 4), changes=2000)
    assert good.note == "" and good.pKa == pytest.approx(4.0, abs=0.05) and good.hillN == pytest.approx(0.8, abs=0.1)
    site = _curve((2.0, 0.99, 4), (3.0, 0.78, 12), (4.0, 0.5, 900, drifting), (5.0, 0.22, 9), (6.0, 0.01, 4))
    assert site.note == "under-sampled at pH 3 and 5, still drifting at pH 4"
    # A run that was stuck where the curve falls is all or nothing and pulls the pKa to its side.
    site = _curve((3.0, 0.91, 400), (3.5, 0.76, 400), (4.0, 1.0, 0), (4.5, 0.24, 400), (5.0, 0.09, 400))
    assert site.pKa > 4.3 and site.note == "under-sampled at pH 4"
    # A curve that falls outside the points is judged from the last point, or from the first.
    assert _curve((2.0, 0.99, 0), (4.0, 0.95, 40), (6.0, 0.81, 5)).note == \
        "barely titrates in range, under-sampled at pH 6"
    assert _curve((2.0, 0.19, 5), (4.0, 0.05, 40), (6.0, 0.01, 0)).note == \
        "barely titrates in range, under-sampled at pH 2"
    # At the steepest curve that the fit allows, the points do not determine the steepness, and the
    # pKa can be anywhere between two points.
    steep = _curve((3.0, 1.0, 900), (4.0, 0.95, 900), (4.4, 0.05, 900), (5.0, 0.0, 900))
    assert steep.hillN == 5.0 and steep.note == "Hill n at its bound"
    assert steep.pKaSD == pytest.approx(0.4 / math.sqrt(12.0))


def test_label_omits_blank_chain_name():
    assert _curve((3.0, 0.9, 99), (4.0, 0.5, 99), (5.0, 0.1, 99), chain=" ").label == "AS4 52"
    assert _curve((3.0, 0.9, 99), (4.0, 0.5, 99), (5.0, 0.1, 99), chain="B").label == "AS4 52 (B)"


def test_residues_with_same_number_are_distinguished(tmp_path, capsys):
    # The residue numbers of an antibody, 52 and 52A in chain H, and two chains without a name that
    # both have a residue 52.
    acid = {"name": "AS4", "chain": "H", "resSeq": 52, "possible_states": [0, 1, 2, 3, 4]}
    residues = {"10": {**acid, "insertionCode": "A"}, "9": acid, "200": {**acid, "chain": ""}, "100": {**acid, "chain": ""}}
    for pH in (3.0, 4.0, 5.0):
        states = [{key: int(k % 100 < 100 * hill(pH, pKa, 1.0)) for key, pKa in zip(residues, (3.6, 3.8, 4.2, 4.4))}
                  for k in range(1000)]
        _write(tmp_path / f"pH_{pH:g}.pro", [(k + 1, pH, own) for k, own in enumerate(states)], residues=residues)
    curves = TitrationCurves.fromLogs(str(tmp_path / "*.pro"))
    assert [site.label for site in curves.sites] == ["AS4 52 (index 200)", "AS4 52 (index 100)", "AS4 52 (H)", "AS4 52A (H)"]
    assert [round(site.pKa, 1) for site in curves.sites] == [4.2, 4.4, 3.8, 3.6]
    # A number applies to that residue in every chain that has no entry of its own.
    reference = {52: 4.0, ("H", 52): 3.0, ("H", "52A"): 2.0, "52A": 9.0}
    curves.writeJSON(str(tmp_path / "pka.json"), reference)
    written = json.loads((tmp_path / "pka.json").read_text())["sites"]
    assert [entry["pka_ref"] for entry in written] == [4.0, 4.0, 3.0, 2.0]
    assert [entry["insertionCode"] for entry in written] == ["", "", "", "A"]
    assert curves.compare({("H", 52): 3.0, ("L", 52): 1.0})["n"] == 1 and curves.compare({"52A": 3.6})["n"] == 1
    assert curves.compare({"52": 4.0})["n"] == curves.compare({52: 4.0})["n"] == 3        # a number given as a string
    curves.writeCSV(str(tmp_path / "titration.csv"))
    rows = [line.split(",") for line in (tmp_path / "titration.csv").read_text().splitlines()]
    assert rows[0][:5] == ["residue", "resname", "resSeq", "insertionCode", "chain"] and rows[-1][:5] == [
        "AS4 52A (H)", "AS4", "52", "A", "H"]
    # The same names in a file, for the command line.
    (tmp_path / "reference.json").write_text('{"52": 4.0, "H:52": 3.0, "H:52A": 2.0, "-3": null}')
    assert main([str(tmp_path / "*.pro"), "--reference", str(tmp_path / "reference.json"), "--out-prefix",
                 str(tmp_path / "out")]) == 0
    assert "AS4 52A (H)" in capsys.readouterr().out
    assert [entry["pka_ref"] for entry in json.loads((tmp_path / "out_pka.json").read_text())["sites"]] == [4.0, 4.0, 3.0, 2.0]


def test_command_line_prints_fractions_below_three_ph(tmp_path, capsys):
    # The log of a typical first run. It gives no pKa, but it gives a fraction.
    log = tmp_path / "output.pro"
    _write(log, _acid([k % 2 for k in range(200)]))
    assert main([str(log), "--out-prefix", str(tmp_path / "out")]) == 0
    printed = capsys.readouterr().out
    rows = [line.split() for line in printed.splitlines()]
    assert ["AS4", "4", "(A)", "4", "0.500", "±0.004", "119", "equilibrated", "within", "error"] in rows
    assert ["CYS", "8", "(A)", "4", "1.000", "±0.000", "0", "UNDER-SAMPLED", "(0", "transitions)"] in rows
    assert "A pKa needs the fractions at three or more pH values." in printed and "Hill" not in printed
    points = [site["curve"][0] for site in json.loads((tmp_path / "out_pka.json").read_text())["sites"]]
    assert [point["verdict"] for point in points] == ["equilibrated within error", "UNDER-SAMPLED (0 transitions)"]
    # One record gives a fraction without an error.
    _write(log, _acid([1]))
    assert main([str(log)]) == 0
    assert ["AS4", "4", "(A)", "4", "1.000", "0", "UNDER-SAMPLED", "(0", "transitions)"] in [
        line.split() for line in capsys.readouterr().out.splitlines()]
    # Three records give the table of pKa values.
    for pH in (3.0, 5.0):
        _write(tmp_path / f"pH_{pH:g}.pro", [(k, pH, {"3": k % 2, "7": 0}) for k in range(20)])
    assert main([str(tmp_path / "*.pro")]) == 0
    printed = capsys.readouterr().out
    assert "Hill n" in printed and "A pKa needs" not in printed


def test_command_line_writes_the_tables(tmp_path, capsys):
    rng = np.random.default_rng(2)
    for pH in np.arange(1.0, 12.0, 2.0):
        _write(tmp_path / f"pH_{pH:g}.pro",
               [(k, float(pH), _draw(rng, pH)) for k in range(200)])
    reference = tmp_path / "ref.json"
    reference.write_text(json.dumps({"4": 4.0, "8": 8.5}))
    assert main([str(tmp_path / "pH_*.pro"), "--out-prefix", str(tmp_path / "out"),
                 "--reference", str(reference)]) == 0
    printed = capsys.readouterr().out
    assert "AS4 4 (A)" in printed and "RMSE" in printed
    data = json.loads((tmp_path / "out_pka.json").read_text())
    assert {s["resname"] for s in data["sites"]} == {"AS4", "CYS"}
    assert (tmp_path / "out_titration.csv").read_text().count("\n") == 1 + 2 * 6


def test_command_line_reports_unusable_input(tmp_path, capsys):
    log = tmp_path / "pH_4.pro"
    _write(log, [(k, 4.0, {"3": k % 2, "7": 0}) for k in range(20)])
    _write(tmp_path / "begun.pro", [])

    def fails_with(argv, *messages):
        assert main([str(item) for item in argv]) == 1
        printed = capsys.readouterr()
        assert printed.err.startswith("error: ") and printed.err.count("\n") == 1 and printed.out == ""
        assert all(message in printed.err for message in messages), printed.err

    reference = tmp_path / "reference.json"
    for text, why in (("[3.9, 8.5]", "'list'"), ('{"ASP52": 3.7}', "'ASP52'"), ('{"3": "acid"}', "'acid'"),
                      ('{"A 52": 3.7}', "'A 52' is not a residue number"), ('{"52AB": 3.7}', "'52AB'"), ('{"A:": 3.7}', "'A:'"),
                      ('{"3": [3.9]}', "'list'"), ("no JSON", "Expecting value")):
        reference.write_text(text)
        fails_with([log, "--reference", reference],
                   "reference.json must contain a JSON object with pKa values by residue number", why)
    fails_with([log, "--reference", tmp_path / "none.json"], "none.json")
    fails_with([log, tmp_path / "pH_5.pro"], "No file matches")
    fails_with([tmp_path / "begun.pro"], "no records in ")
    fails_with([log, "--burnin", "40"], "burnin is the fraction")
    fails_with([log, "--forcefield", "none.xml"], "none.xml")
    (tmp_path / "README.md").write_text("# No force field")
    fails_with([log, "--forcefield", tmp_path / "README.md"], "README.md cannot be read as a force field (")
    # A residue without a reference value is given as null, and the table has no deviation for it.
    reference.write_text('{"4": null, "8": 8.5}')
    assert main([str(log), "--reference", str(reference)]) == 0


def test_command_line_reads_the_logs_of_another_force_field(tmp_path, capsys):
    header = dict(_HEADER, residues={"1": {"name": "NALA", "chain": "A", "resSeq": 1, "possible_states": [0, 1]}})
    path = str(tmp_path / "pH_8.pro")
    with CpHMDLogWriter.create(path, header, sync=False) as log:
        for step in range(20):
            log.append(step=step, time=0.0, pH=8.0, states={"1": step % 2})
    with pytest.warns(UserWarning, match=r"no protonation states for the logged residues \['NALA'\].*--forcefield"):
        assert main([path]) == 0
    assert "0 sites" in capsys.readouterr().out
    assert main([path, "--forcefield", "ff19SB-constph.xml"]) == 0
    printed = capsys.readouterr().out
    assert "1 sites" in printed and "NALA 1 (A)" in printed


def _titratedLogs(folder, residue, held, pKa, pHs=(6.0, 7.0, 8.0, 9.0), name="pH"):
    """Write logs of one site that is in the first state of ``held`` as often as a site with this
    pKa is protonated.

    Otherwise it is in the other state of ``held``."""
    generator, header = np.random.default_rng(5), dict(_HEADER, residues={"1": {"chain": "A", "resSeq": 1, **residue}})
    for pH in pHs:
        with CpHMDLogWriter.create(str(folder / f"{name}_{pH:g}.pro"), header, sync=False) as log:
            for step in range(800):
                log.append(step=step, time=0.0, pH=pH, states=[held[int(generator.random() > 1.0 / (1.0 + 10.0 ** (pH - pKa)))]])
    return str(folder / f"{name}_*.pro")


def test_log_with_proton_counts_needs_no_force_field(tmp_path, capsys, recwarn):
    # A residue that Protonica does not know, with states in an order unlike that of any known
    # residue. The state with two protons is the last one.
    residue = {"name": "XYZ", "possible_states": [0, 1, 2], "protonCounts": [1, 1, 2]}
    logs = _titratedLogs(tmp_path, residue, (2, 0), 7.5)
    site, = TitrationCurves.fromLogs(logs).sites
    assert abs(site.pKa - 7.5) < 0.1 and site.resname == "XYZ" and [point.fraction > 0.5 for point in site.points] == [True, True, False, False]
    assert main([logs]) == 0 and "XYZ 1 (A)" in capsys.readouterr().out and not recwarn.list
    # The force field that is given applies only to logs that do not record their protons.
    assert TitrationCurves.fromLogs(logs, forcefieldXML="none.xml").sites[0].pKa == site.pKa


def test_logs_without_proton_counts_combine_with_newer(tmp_path, recwarn):
    residue = {"name": "CYS", "possible_states": [0, 1]}
    _titratedLogs(tmp_path, residue, (0, 1), 7.5, pHs=(6.0, 7.0))
    logs = _titratedLogs(tmp_path, {**residue, "protonCounts": [1, 0]}, (0, 1), 7.5, pHs=(8.0, 9.0))
    site, = TitrationCurves.fromLogs(logs).sites
    assert len(site.points) == 4 and abs(site.pKa - 7.5) < 0.1 and not recwarn.list
    assert seriesByPH(logs)[0]["1"]["protonCounts"] == [1, 0]
    _titratedLogs(tmp_path, {**residue, "protonCounts": [2, 1]}, (0, 1), 7.5, pHs=(9.5,))
    with pytest.raises(ValueError, match=r"pH_9\.5\.pro does not have the same titratable residues as the other logs"):
        TitrationCurves.fromLogs(logs)


def test_added_force_field_file_is_read_with_base_file(tmp_path, capsys):
    # for a log that does not record its protons
    template = re.search(r'<Residue name="CYS">.*?</Residue>', (DATA_DIR / "amber10-constph.xml").read_text(), re.S).group(0)
    own = tmp_path / "xyz.xml"
    own.write_text(f"<ForceField><Residues>{template.replace('CYS', 'XYZ')}</Residues></ForceField>")
    logs = _titratedLogs(tmp_path, {"name": "XYZ", "possible_states": [0, 1]}, (0, 1), 7.5)
    with pytest.raises(ValueError, match=r"xyz\.xml cannot be read as a force field \(KeyError.*A file that extends another one must come after it"):
        TitrationCurves.fromLogs(logs, forcefieldXML=str(own))
    assert abs(TitrationCurves.fromLogs(logs, forcefieldXML=["amber10-constph.xml", str(own)]).sites[0].pKa - 7.5) < 0.1
    assert main([logs, "--forcefield", "amber10-constph.xml", "--forcefield", str(own)]) == 0 and "XYZ 1 (A)" in capsys.readouterr().out


def test_from_logs_refuses_states_unknown_to_force_field(tmp_path):
    # A log whose states outrun the force field's state list (another force field, or a corrupt
    # header) is refused with a message, not an IndexError deep in the averaging.
    from protonica.io import CpHMDLogWriter, PROTONATION_LOG_FORMAT
    from protonica.analysis import TitrationCurves
    header = {"format": PROTONATION_LOG_FORMAT, "system_name": "x", "temperature_K": 300.0, "ionic_strength_M": 0.0,
              "residues": {"1": {"name": "AS4", "chain": "A", "resSeq": 1, "possible_states": list(range(6))}}}
    path = str(tmp_path / "a.pro")
    with CpHMDLogWriter.create(path, header, sync=False) as writer:
        for step in range(10):
            writer.append(step=step, time=float(step), pH=4.0, states=[step % 6])
    with pytest.raises(ValueError, match="defines 5"):
        TitrationCurves.fromLogs(path)


# ---------------------------------------------------------------------------
# The box of a protein, which contains less water than the calibration boxes
# ---------------------------------------------------------------------------

def _runsTooHigh(folder, offset, pHs=range(2, 13), records=600, say=True, name="pH", seed=3):
    """
    Write runs at every pH whose results are too high by ``offset``.

    ``offset`` is a number, or a function of pH and record. At pH x the two sites behave as they
    would at x minus the offset. ``say`` sets whether the records contain the offset.
    """
    rng = np.random.default_rng(seed)
    for pH in pHs:
        with CpHMDLogWriter.create(str(folder / f"{name}_{pH}.pro"), _HEADER, sync=False) as log:
            for record in range(records):
                own = offset(pH, record) if callable(offset) else offset
                log.append(step=250 * (record + 1), time=0.0, pH=float(pH), states=_draw(rng, pH - own),
                           **({"boxOffset": own} if say else {}))
    return str(folder / "*.pro")


def test_the_pka_is_corrected_for_the_box(tmp_path, capsys):
    files = _runsTooHigh(tmp_path, 1.13)
    curves, asRun = TitrationCurves.fromLogs(files), TitrationCurves.fromLogs(files, boxOffset=0)
    assert curves.boxOffset == pytest.approx(1.13) and asRun.boxOffset == 0.0
    assert curves.pHValues == asRun.pHValues == [float(pH) for pH in range(2, 13)]
    for site, plain, pKa in zip(curves.sites, asRun.sites, (4.0, 8.5)):
        assert site.pKa == pytest.approx(pKa, abs=0.12) and plain.pKa == pytest.approx(site.pKa + 1.13, abs=1e-4)
        assert site.pKaSD == pytest.approx(plain.pKaSD, rel=1e-3) and site.hillN == pytest.approx(plain.hillN, rel=1e-3)
        # The pH of a point is that of its run. The fraction belongs to a lower pH.
        assert [p.pH for p in site.points] == [p.pH for p in plain.points] == curves.pHValues
        assert [p.correctedPH for p in site.points] == pytest.approx([pH - 1.13 for pH in curves.pHValues])
        assert [p.correctedPH for p in plain.points] == curves.pHValues
    curves.printTable()
    assert "Corrected for the simulation box, in which a run at pH x samples the protein at x - 1.13." in capsys.readouterr().out
    curves.printFractions()                                                      # these are at the pH of the runs
    printed = capsys.readouterr().out
    assert re.search(r"pH +corrected +fraction", printed) and re.search(r"AS4 4 \(A\) +2 +0\.87 +(0\.99|1\.00)", printed)
    assert "The table contains the pH of the runs. The fractions belong to the corrected pH" in printed and "samples the protein at x - 1.13." in printed
    curves.writeCSV(str(tmp_path / "curves.csv"))
    head, first = [line.split(",") for line in (tmp_path / "curves.csv").read_text().splitlines()[:2]]
    row = dict(zip(head, first))
    assert row["pH"] == "2" and row["pH_corrected"] == "0.87"
    curves.writeJSON(str(tmp_path / "pka.json"))
    written = json.loads((tmp_path / "pka.json").read_text())
    assert written["box_offset"] == pytest.approx(1.13) and written["pH_values"] == curves.pHValues
    assert [written["sites"][0]["curve"][0][key] for key in ("pH", "pH_corrected")] == [2.0, 0.87]
    asRun.printTable()
    assert "box" not in capsys.readouterr().out
    pytest.importorskip("matplotlib")
    figures = [made._figure(None, "", 2).axes[0] for made in (curves, asRun)]
    assert [panel.get_xlabel() for panel in figures] == ["pH, corrected for the box", "pH"]
    assert [panel.get_xlim() for panel in figures] == [pytest.approx((0.37, 11.37)), pytest.approx((1.5, 12.5))]


def test_box_offset_uses_kept_records_of_each_run(tmp_path, capsys):
    # The density settles during the burn-in (the first 40 %), and every run has its own box.
    files = _runsTooHigh(tmp_path, lambda pH, record: 2.5 if record < 200 else 1.3 - 0.05 * pH)
    curves = TitrationCurves.fromLogs(files)
    for site, pKa in zip(curves.sites, (4.0, 8.5)):
        assert [p.boxOffset for p in site.points] == pytest.approx([1.3 - 0.05 * pH for pH in range(2, 13)])
        assert site.pKa == pytest.approx(pKa, abs=0.15)
    assert curves.boxOffset == pytest.approx(0.95)
    curves.printTable()
    assert "samples the protein at x - 1.20 to x - 0.70." in capsys.readouterr().out


@pytest.mark.parametrize("offset, said", [(-0.2, "the protein at x + 0.20."), (lambda pH, record: 0.02 * (7 - pH), "the protein at x - 0.10 to x + 0.10.")])
def test_box_offset_of_other_water_content_is_reported(tmp_path, capsys, offset, said):
    # As for a small compound with much water around it. The mean of the second kind of offset is
    # zero, but its runs are still off.
    files = _runsTooHigh(tmp_path, offset)
    curves = TitrationCurves.fromLogs(files)
    for printed in (curves.printTable, curves.printFractions):
        printed()
        assert said in capsys.readouterr().out
    assert curves.sites[0].points[-1].correctedPH == pytest.approx(12.2 if offset == -0.2 else 12.1)
    pytest.importorskip("matplotlib")
    assert curves._figure(None, "", 2).axes[0].get_xlabel() == "pH, corrected for the box"


def test_logs_without_box_offset_are_reported_uncorrected(tmp_path, capsys):
    files = _runsTooHigh(tmp_path, 1.13, say=False)
    curves = TitrationCurves.fromLogs(files)
    assert curves.boxOffset is None and [p.correctedPH for p in curves.sites[0].points] == curves.pHValues
    for printed in (curves.printTable, curves.printFractions):
        printed()
        said = capsys.readouterr().out
        assert "Not corrected for the simulation box, because these logs do not contain its offset." in said and "It is 0 for the hybrid engine." in said
    curves.writeJSON(str(tmp_path / "pka.json"))
    assert json.loads((tmp_path / "pka.json").read_text())["box_offset"] is None
    # A single number applies to all records, also on the command line.
    for given in (1.13, np.float32(1.13), np.array(1.13)):
        byHand = TitrationCurves.fromLogs(files, boxOffset=given)
        assert byHand.boxOffset == pytest.approx(1.13) and byHand.sites[0].pKa == pytest.approx(curves.sites[0].pKa - 1.13, abs=1e-4)
        byHand.writeJSON(str(tmp_path / "pka.json"))
        assert json.loads((tmp_path / "pka.json").read_text())["box_offset"] == pytest.approx(1.13)
    assert main([files, "--box-offset", "1.13"]) == 0
    assert "samples the protein at x - 1.13." in capsys.readouterr().out
    for wrong in (math.nan, math.inf):
        with pytest.raises(ValueError, match="boxOffset must be a number in pH units"):
            TitrationCurves.fromLogs(files, boxOffset=wrong)


def test_zero_box_offset_is_not_mentioned(tmp_path, capsys):
    curves = TitrationCurves.fromLogs(_runsTooHigh(tmp_path, 0.0))
    assert curves.boxOffset == 0.0
    for printed in (curves.printTable, curves.printFractions):
        printed()
        said = capsys.readouterr().out
        assert "box" not in said and "corrected" not in said


def test_mixing_logs_with_and_without_offset_is_refused(tmp_path):
    files = _runsTooHigh(tmp_path, 1.1, pHs=range(2, 8), records=50)
    _runsTooHigh(tmp_path, 1.1, pHs=range(8, 10), records=50, say=False)
    with pytest.raises(ValueError, match="Some of these records contain the pKa offset of.*0 for no correction, and for runs with the hybrid"):
        TitrationCurves.fromLogs(files)
    assert TitrationCurves.fromLogs(files, boxOffset=1.1).boxOffset == pytest.approx(1.1)


@pytest.mark.parametrize("settings", [{}, {"boxOffset": 1.1}, {"boxOffset": 0.0}])
def test_logs_without_known_sites_omit_box_messages(tmp_path, capsys, settings):
    header = {**_HEADER, "residues": {"1": {"name": "XYZ", "chain": "A", "resSeq": 1, "possible_states": [0, 1]}}}
    with CpHMDLogWriter.create(str(tmp_path / "a.pro"), header, sync=False) as log:
        for step in range(20):
            log.append(step=step, time=0.0, pH=4.0, states=[step % 2], boxOffset=1.1)
    with pytest.warns(UserWarning, match="XYZ"):
        curves = TitrationCurves.fromLogs(str(tmp_path / "a.pro"), **settings)
    for printed in (curves.printTable, curves.printFractions):
        printed()
        assert curves.sites == [] and "box" not in capsys.readouterr().out


@pytest.mark.parametrize("other, said", [(lambda pH: 1.05, []), (lambda pH: 0.7 if pH == 4 else 1.1, [""]),
                                         (lambda pH: 0.9 if pH > 5 else 0.7 if pH == 4 else 1.1, [" (and at 2 more values)"])])
def test_replicates_in_different_boxes_warn(tmp_path, recwarn, other, said):
    _runsTooHigh(tmp_path, 1.1, pHs=range(2, 8), records=100)
    files = _runsTooHigh(tmp_path, lambda pH, record: other(pH), pHs=range(2, 8), records=100, name="again", seed=4)
    curves = TitrationCurves.fromLogs(files)
    assert curves.boxOffset == pytest.approx(np.mean([(1.1 + other(pH)) / 2 for pH in range(2, 8)]))
    assert [str(warning.message).split(". The pH")[0] for warning in recwarn.list if "used boxes" in str(warning.message)] == \
        [f"The runs at pH 4{more} used boxes with offsets from 0.70 to 1.10" for more in said]


@pytest.mark.parametrize("replicas, records, offsets, said", [(4, 400, (0.5, 0.5), 0), (40, 8, (0.5, 0.5), 0), (4, 400, (0.5, 0.8), 1)])
def test_box_size_warning_ignores_volume_fluctuations(tmp_path, recwarn, replicas, records, offsets, said):
    # The volume of a small box fluctuates by 0.11 pH units between records. A replica with a single
    # record at a pH has a mean there that is far from that of another, although their boxes have
    # the same size. In the last case the sizes differ.
    rng = np.random.default_rng(1)
    for replica in range(replicas):
        with CpHMDLogWriter.create(str(tmp_path / f"replica_{replica}.pro"), _HEADER, sync=False) as log:
            for record in range(records):
                pH = 4.0 + (replica if record % 100 else replica + 1 + record // 100) % 4
                own = offsets[replica % 2] + 0.11 * rng.standard_normal()
                log.append(step=250 * (record + 1), time=0.0, pH=pH, states=_draw(rng, pH - own), boxOffset=own)
    curves = TitrationCurves.fromLogs(str(tmp_path / "*.pro"), burnin=0.0)
    assert curves.boxOffset == pytest.approx(np.mean(offsets), abs=0.03)
    assert len([warning for warning in recwarn.list if "used boxes" in str(warning.message)]) == said


def test_notes_use_run_ph_for_points_and_corrected_pka():
    def curve(*points):
        site = SiteCurve("3", "AS4", 52, "A", [
            CurvePoint(pH, fraction, 0.01, transitions, 1000, f"UNDER-SAMPLED ({transitions} transitions)" if transitions < 30
                       else "equilibrated within error", boxOffset=1.1) for pH, fraction, transitions in points])
        return TitrationCurves([site], [point[0] for point in points], len(points), 0.4, 1.1)
    assert curve((3.0, 0.95, 40), (4.0, 0.7, 12), (5.0, 0.2, 40), (6.0, 0.05, 40)).sites[0].note == "under-sampled at pH 4"
    steep = curve((3.0, 1.0, 40), (3.6, 1.0, 40), (4.4, 0.0, 40), (5.0, 0.0, 40))
    assert steep.sites[0].note == "all or nothing at every pH, so the pKa is between 2.5 and 3.3"
    pytest.importorskip("matplotlib")
    assert steep._figure(None, "", 1).axes[0].get_title(loc="right").endswith(" 2.5 to 3.3")

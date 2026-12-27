"""
Tests for protonica.analysis: titration curves and pKa from protonation logs.

Synthetic logs are written through the ordinary CpHMDLogWriter, with protonation states drawn from
a known Henderson-Hasselbalch curve, so the analysis must recover the pKa it was given -- from one
log per pH, and from replica-exchange logs whose records switch pH from sweep to sweep.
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

# AS4: state 0 is the deprotonated carboxylate, states 1-4 the protonated syn/anti microstates;
# CYS: state 0 protonated thiol, state 1 thiolate. Checked against the force field below.
_HEADER = {
    "format": "CpHMD_protonation_states_v1", "system_name": "synthetic", "temperature_K": 298.15,
    "ionic_strength_M": 0.0,
    "residues": {"3": {"name": "AS4", "chain": "A", "resSeq": 4, "possible_states": [0, 1, 2, 3, 4]},
                 "7": {"name": "CYS", "chain": "A", "resSeq": 8, "possible_states": [0, 1]}},
}
_PKA = {"3": 4.0, "7": 8.5}


_FLAGS = protonatedFlags()                     # parsing the force field once, not per sweep


def _draw(rng, pH):
    """One sweep's states: each site protonated with its Henderson-Hasselbalch probability."""
    flags = _FLAGS
    states = {}
    for rid, meta in _HEADER["residues"].items():
        protonated = rng.random() < 1.0 / (1.0 + 10.0 ** (pH - _PKA[rid]))
        choices = [s for s, f in enumerate(flags[meta["name"]]) if f == int(protonated)]
        states[rid] = int(rng.choice(choices))
    return states


def test_protonated_flags_follow_the_force_field():
    flags = protonatedFlags()
    assert flags["AS4"] == [0, 1, 1, 1, 1]          # the four syn/anti microstates are protonated
    assert sum(flags["HIP"]) == 1                    # only the doubly protonated ring
    assert flags["CYS"] == [1, 0]


def test_block_average_flags_undersampling_and_measures_the_fraction():
    stats = blockAverage([0, 1] * 500, burnin=0.0)
    assert stats["f"] == pytest.approx(0.5) and stats["n_transitions"] == 999
    assert stats["verdict"] == "equilibrated within error"
    # Ten blocks whose fractions are 0.6 and 0.4 by turns, about a mean that is known from these ten only.
    by_turns = blockAverage(([1] * 6 + [0] * 4 + [1] * 4 + [0] * 6) * 5, burnin=0.0)
    assert by_turns["f"] == 0.5 and by_turns["sem"] == pytest.approx(0.1 / math.sqrt(9))
    assert blockAverage([1] * 100)["verdict"].startswith("UNDER-SAMPLED")
    assert blockAverage([0, 1] * 14 + [1], burnin=0.0)["verdict"] == "UNDER-SAMPLED (27 transitions)"
    assert blockAverage([0, 1] * 15 + [0], burnin=0.0)["n_transitions"] == 30
    assert not blockAverage([0, 1] * 15 + [0], burnin=0.0)["verdict"].startswith("UNDER-SAMPLED")
    assert math.isnan(blockAverage([])["f"])
    single = blockAverage([1], burnin=0.0)                 # one sweep: a fraction, no error bar
    assert single["f"] == 1.0 and math.isnan(single["sem"])


def test_an_equilibrated_series_is_not_said_to_drift():
    # The two halves of a series differ by twice the error of its mean. Held against three times that error itself,
    # one good series in six was said to drift.
    rng = np.random.default_rng(7)

    def drifts(fraction):
        """How many of 300 series of 1000 records, each with its fraction along the run, are said to drift."""
        flags = rng.random((300, 1000)) < fraction(np.linspace(0, 1, 1000))
        return sum(blockAverage([int(flag) for flag in series])["verdict"] == "STILL DRIFTING" for series in flags)

    assert drifts(lambda x: 0.4 + 0 * x) <= 18                        # 6 %; 1.5 % are expected
    assert drifts(lambda x: np.where(x < 0.7, 0.3, 0.6)) >= 270       # half of what is kept is something else
    assert drifts(lambda x: x) >= 270                                 # on its way all the time


def test_a_series_drifts_where_its_halves_differ_by_three_times_the_error_of_that():
    def verdict(shift):
        """Of ten blocks of 200 records whose fractions go to and fro, the last five with fewer ones by a shift."""
        ones = [60, 70, 60, 70, 60] + [count - shift for count in (60, 70, 60, 70, 60)]
        flags = [flag for count in ones for flag in [1, 0] * count + [0] * (200 - 2 * count)]
        return blockAverage(flags, burnin=0.0)["verdict"]

    assert verdict(14) == "equilibrated within error"                 # 2.98 errors
    assert verdict(15) == "STILL DRIFTING"                            # 3.14


def test_hill_fit_recovers_an_exact_curve():
    pH = np.arange(0.0, 9.0)
    pka, sd, n, note = fitHill(pH, hill(pH, 4.3, 0.8), [0.01] * len(pH))
    assert pka == pytest.approx(4.3, abs=1e-3) and n == pytest.approx(0.8, abs=1e-3)
    assert note == ""
    assert fitHill([1.0, 2.0], [0.9, 0.1], [0.01, 0.01])[3] == "too few pH points"


@pytest.mark.stochastic
@pytest.mark.parametrize("pH, pKa, n, size", [
    (np.arange(0.0, 14.0), 4.3, 1.0, 0.24),              # most of the points are on the plateaus
    (np.arange(0.0, 14.0), 4.3, 1.0, 0.04),              # after a long run: errors of 0.02 and less
    (np.arange(0.0, 14.0), 4.45, 2.0, 0.24),             # one or two of them on the slope
    (np.arange(3.0, 5.6, 0.5), 4.2, 1.0, 0.12),
])
def test_the_error_of_a_pka_is_the_scatter_of_repeated_runs(pH, pKa, n, size):
    # A fraction has the error that a run gives it: the largest at the pKa, and none where a site never changes.
    rng, fraction = np.random.default_rng(5), hill(pH, pKa, n)
    error = size * np.sqrt(fraction * (1.0 - fraction))
    runs = [fitHill(pH, np.clip(fraction + rng.normal(size=pH.size) * error, 0.0, 1.0), error) for _ in range(40)]
    found, told = np.array([run[0] for run in runs]), np.array([run[1] for run in runs])
    assert np.median(told) == pytest.approx(np.std(found), rel=0.3)
    assert np.mean(abs(found - pKa) < 2.0 * told) >= 0.85
    assert np.max(told) < 0.6                            # none is more than that of a pKa between two pH values


def test_the_error_of_a_pka_grows_with_the_error_of_the_points_and_with_their_scatter():
    pH = np.arange(1.0, 9.0)
    on_the_curve = hill(pH, 4.5, 1.0)
    tiny, small, large = (fitHill(pH, on_the_curve, [error] * len(pH))[1] for error in (0.003, 0.03, 0.06))
    assert large == pytest.approx(2.0 * small, rel=0.01) and small > 0.02         # though every point is on it
    assert tiny == pytest.approx(0.1 * small, rel=0.35)  # (a point weighs no more than one with an error of 0.02)
    off = on_the_curve + 0.2 * np.where(np.arange(len(pH)) % 2, 1.0, -1.0) * (abs(pH - 4.5) < 2)
    assert fitHill(pH, off, [0.03] * len(pH))[1] > 2.0 * small
    # After a long run the errors are small, and a scatter of some of them is as telling. (With three points where
    # the curve falls: two are on a curve wherever they are.)
    fine = np.arange(2.5, 6.6, 0.5)
    on_the_curve = hill(fine, 4.5, 1.0)
    near = 0.012 * np.where(np.arange(len(fine)) % 2, 1.0, -1.0) * (abs(fine - 4.5) < 0.6)
    assert np.count_nonzero(near) == 3
    exact, scattered = (fitHill(fine, points, [0.003] * len(fine))[1] for points in (on_the_curve, on_the_curve + near))
    assert scattered > 1.7 * exact


@pytest.mark.stochastic
def test_the_error_of_a_pka_knows_that_the_points_of_an_exchange_move_together(recwarn):
    # The replicas take their states along to the next pH. For a while the fractions are too high at every pH, or too
    # low, and the pKa is off by as much as they are, while the error of each point says nothing of the others.
    pH, rng, found, alone, told = np.arange(2.0, 7.1, 0.5), np.random.default_rng(6), [], [], []
    for _ in range(60):
        blocks = np.array([np.clip(hill(pH, 4.5 + shift, 1.0) + rng.normal(0.0, 0.01, pH.size), 0.0, 1.0)
                           for shift in rng.normal(0.0, 0.25, size=10)]).T
        points = pH, blocks.mean(axis=1), blocks.std(axis=1, ddof=1) / math.sqrt(10)
        found.append(fitHill(*points)[0])
        alone.append(fitHill(*points)[1])
        told.append(fitHill(*points, blocks)[1])
    assert np.median(told) == pytest.approx(np.std(found), rel=0.25) and np.median(alone) < 0.6 * np.std(found)
    # The points have to share the stretches of time, and one stretch tells nothing.
    assert fitHill(*points, [list(own) for own in blocks[:-1]] + [list(blocks[-1][:5])]) == fitHill(*points)
    assert fitHill(*points, blocks[:, :1]) == fitHill(*points) and not recwarn


def test_the_error_of_a_pka_knows_that_a_slow_site_stays_as_it_is_for_a_while():
    # The same blocks one after another, and in an order in which each is like the next: there are fewer of these than
    # there seem to be.
    pH, shifts = np.arange(2.0, 7.1, 0.5), 0.25 * np.array([-1.5, -1.0, -0.7, -0.4, -0.1, 0.1, 0.4, 0.7, 1.0, 1.5])
    def error(order):
        blocks = np.array([hill(pH, 4.5 + shift, 1.0) for shift in shifts[order]]).T
        return fitHill(pH, blocks.mean(axis=1), blocks.std(axis=1, ddof=1) / math.sqrt(10), blocks)[1]
    independent = np.std(shifts, ddof=1) / math.sqrt(10)
    assert error([0, 9, 1, 8, 2, 7, 3, 6, 4, 5]) == pytest.approx(independent, rel=0.05)
    r = np.sum(shifts[1:] * shifts[:-1]) / np.sum(shifts ** 2) + 0.1
    assert r > 0.7 and error(np.arange(10)) == pytest.approx(independent * math.sqrt((1 + r) / (1 - r)), rel=0.05)
    # Blocks that agree have no error, two tell no more than their difference, and of a drift nobody knows the end.
    assert _varianceOfMean(np.full(10, 0.3)) == pytest.approx(0.0, abs=1e-20)
    assert _varianceOfMean(np.array([0.2, 0.6])) == pytest.approx(0.04)
    assert _varianceOfMean(np.array([0.2, 0.6] * 5)) == pytest.approx(0.04 / 9)            # (no less than of independent ones)
    assert _varianceOfMean(np.arange(40.0)) == pytest.approx(np.var(np.arange(40.0), ddof=1) / 40 * 1.8 / 0.2)


@pytest.mark.stochastic
def test_the_error_of_a_pka_from_records_is_the_scatter_of_repeated_runs():
    # Of five runs whose site changes its state now and then: the errors of the points are found from their records.
    pH, rng, found, told = np.arange(2.0, 6.1), np.random.default_rng(8), [], []
    for _ in range(120):
        points = []
        for fraction in hill(pH, 4.2, 1.0):
            renewed = np.maximum.accumulate(np.where(rng.random(2000) < 0.18, np.arange(2000), 0))
            points.append(_average([(rng.random(2000) < fraction)[renewed].astype(int).tolist()]))
        run = fitHill(pH, *([point[name] for point in points] for name in ("f", "sem", "blocks")))
        found.append(run[0]), told.append(run[1])
    assert np.median(told) == pytest.approx(np.std(found), rel=0.3)
    assert np.mean(np.array(told) > 2.0 * np.std(found)) < 0.1                       # hardly one is far too large
    assert 0.55 < np.mean(abs(np.array(found) - 4.2) < told) < 0.85


@pytest.mark.stochastic
@pytest.mark.parametrize("exchange", [False, True], ids=["runs", "exchange"])
def test_the_error_of_a_slow_site_is_the_scatter_of_repeated_runs(exchange):
    # Of eleven runs, or of an exchange of as many replicas, in which the site changes its state some twenty times in all.
    # The blocks look alike then, and do not show how little that is: the true pKa was within two errors in 7 of 10 only.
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


def test_the_error_of_a_pka_is_no_smaller_than_the_number_of_changes_allows():
    # The points say 0.01 each, and there are 1000 records behind each of them.
    points = (2.0, 0.99, 90), (3.0, 0.91, 90), (4.0, 0.5, 90), (5.0, 0.09, 90), (6.0, 0.01, 90)
    alone, spread = _curve(*points).pKaSD, 1000 * sum(fraction * (1.0 - fraction) for _, fraction, _ in points)
    assert alone < 0.02
    # 60 % of the changes are after the burn-in. The last number is the one of independent records: two for each unit
    # of their variance, and the error is that of so many of them.
    independent = round(2.0 * spread / 0.6)
    for changes in (6, 40, independent):
        told = _curve(*points, changes=changes)
        assert told.pKaSD == pytest.approx(math.sqrt(4.0 / (0.6 * changes) - 1.0 / spread) / math.log(10.0))
        assert told.pKaSD > alone and told.pKa == _curve(*points).pKa
    assert told.pKaSD == pytest.approx(1.0 / (math.log(10.0) * math.sqrt(spread)), rel=0.01)
    assert _curve(*points, changes=100 * independent).pKaSD == alone
    # The scatter of a handful is no measure of anything.
    few = _curve(*points, changes=5)
    assert few.pKa == told.pKa and math.isnan(few.pKaSD)
    assert few.note == "5 changes of state in all logs, too few for an error"
    assert _curve(*points, changes=1).note == "1 change of state in all logs, too few for an error"


def _exchange(folder, shares, records=2000, seed=5, jobs=1):
    """
    The logs of an exchange whose replicas go through all pH values, and at each of them hold the proton of the acid
    in the share of the records that ``shares`` has for that replica and that pH. A new state is drawn for every record.
    Every job writes a log for each replica.
    """
    rng = np.random.default_rng(seed)
    replicas, ladder = len(shares), len(shares[0])
    for replica in range(replicas):
        at = [(replica + step // 20) % ladder for step in range(records)]
        own = [(step + 1, 2.0 + rung, {"3": int(rng.random() < shares[replica][rung]), "7": 0}) for step, rung in enumerate(at)]
        for job in range(jobs):
            _write(folder / f"job{job}_replica_{replica}.pro", own[job * records // jobs:(job + 1) * records // jobs])
    return next(site for site in TitrationCurves.fromLogs(str(folder / "*.pro"), burnin=0.0).sites if site.residueId == "3")


def test_the_error_of_a_pka_knows_that_the_replicas_differ(tmp_path):
    # The protein of every other replica has a shape in which the acid holds its proton better, by one unit, and keeps
    # it to the end. The acid changes its state all the time, and all blocks and points lie on the same curve.
    pH = np.arange(2.0, 7.0)
    (tmp_path / "alike").mkdir(), (tmp_path / "apart").mkdir()
    alike = _exchange(tmp_path / "alike", [0.5 * (hill(pH, 3.5, 1.0) + hill(pH, 4.5, 1.0))] * 5)
    apart = _exchange(tmp_path / "apart", [hill(pH, 3.5 + replica % 2, 1.0) for replica in range(5)])
    assert alike.pKaSD < 0.05 and apart.pKaSD > 0.2
    # Two of the five are one unit above the others: the mean of five such values has this error.
    assert apart.pKaSD == pytest.approx(math.sqrt(0.4 * 0.6 / 4), rel=0.25)
    assert alike.numChanges > 1000 and apart.numChanges > 1000 and not apart.note
    assert apart.pKa == pytest.approx(alike.pKa, abs=0.2)


def test_the_logs_of_all_jobs_of_a_replica_are_one_replica(tmp_path, recwarn):
    # Cut into four jobs, the logs of a replica looked like four that happen to be alike, and the error was half as large.
    # (With eleven replicas the names are not in the order of the numbers.)
    shares = [hill(np.arange(2.0, 13.0), 6.5 + replica % 2, 1.0) for replica in range(11)]
    (tmp_path / "one").mkdir(), (tmp_path / "four").mkdir()
    one, four = _exchange(tmp_path / "one", shares), _exchange(tmp_path / "four", shares, jobs=4)
    assert one.pKaSD > 0.1 and four.pKaSD == pytest.approx(one.pKaSD)
    assert len(one._beyond) == 11 and four._beyond == pytest.approx(one._beyond) and not recwarn
    # A job that died at once left one record of two replicas. Which ones is not known, so each counts for itself.
    for replica in (2, 7):
        _write(tmp_path / "four" / f"job4_replica_{replica}.pro", [(2001, 2.0 + replica, {"3": 1, "7": 0})])
    curves = TitrationCurves.fromLogs(str(tmp_path / "four" / "*.pro"), burnin=0.0)
    assert len(curves.sites[0]._beyond) == 13 and curves.sites[0].pKaSD == pytest.approx(one.pKaSD, rel=0.03)
    # The same for the ten logs of a job that has lost one.
    (tmp_path / "four" / "job3_replica_7.pro").unlink()
    curves = TitrationCurves.fromLogs(str(tmp_path / "four" / "*.pro"), burnin=0.0)
    assert len(curves.sites[0]._beyond) == 11 + 10 + 2 and 0.7 < curves.sites[0].pKaSD / one.pKaSD < 0.95


def test_the_error_from_the_replicas_is_that_of_the_sum_of_what_each_has_more():
    site = SiteCurve("3", "AS4", 4, "A", [CurvePoint(4.0, 0.5, 0.01, 90, 1000, ""), CurvePoint(5.0, 0.2, 0.01, 90, 500, ""),
                                         CurvePoint(6.0, math.nan, math.nan, 0, 0, "")])
    assert site._spreadError() == 0.0                                                    # (not from logs)
    site._beyond = [30.0, -20.0, -10.0]
    assert site._spreadError() == pytest.approx(math.sqrt(1.5 * 1400.0) / (math.log(10.0) * (250.0 + 80.0)))
    site._beyond = [30.0]
    assert site._spreadError() == 0.0


def test_a_log_whose_records_are_all_in_the_burn_in_is_no_replica(tmp_path):
    # Three replicas, and a log that ends before the burn-in does.
    rng = np.random.default_rng(8)
    for replica in range(3):
        _write(tmp_path / f"replica_{replica}.pro",
               [(step, 3.0 + (replica + step) % 3, {"3": int(rng.random() < (0.9, 0.5, 0.1)[(replica + step) % 3]), "7": 0})
                for step in range(20, 1000)])
    before = TitrationCurves.fromLogs(str(tmp_path / "*.pro"), burnin=0.4).sites[0]
    _write(tmp_path / "replica_9.pro", [(step, 3.0 + step % 3, {"3": 1, "7": 0}) for step in range(1, 20)])
    after = TitrationCurves.fromLogs(str(tmp_path / "*.pro"), burnin=0.4).sites[0]
    assert len(before._beyond) == len(after._beyond) == 3


def test_blocks_that_agree_by_chance_do_not_make_a_point_exact():
    assert blockAverage([0, 1, 1, 0], burnin=0.0)["sem"] == pytest.approx(0.25)          # 0 before
    assert blockAverage([0, 1] * 60, burnin=0.0)["sem"] == pytest.approx(0.5 * math.sqrt(1 / 119 - 1 / 120))
    assert blockAverage([1] * 60, burnin=0.0)["sem"] == 0.0                              # (all or nothing has none)
    # Two halves of 30 and 31 records cannot agree, which is no drift.
    assert blockAverage([0, 1] * 30 + [0], burnin=0.0)["verdict"] == "equilibrated within error"
    # The curve went through the point in the middle, and the pKa was 4.000 +- 0.001.
    stats = [_average([records]) for records in ([1, 1, 1, 1], [1, 1, 0, 1], [0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0])]
    assert fitHill(range(2, 7), [own["f"] for own in stats], [own["sem"] for own in stats])[1] > 0.15


def test_the_curve_far_from_its_pka_is_a_number_without_a_warning(recwarn):
    assert hill([7.0, -400.0], -200.0, 5.0) == pytest.approx([0.0, 1.0], abs=1e-12) and not recwarn


def test_a_point_on_a_plateau_does_not_make_the_error():
    # The site left the plateau once in all its run, so the error of that point is as small as its fraction. The curve
    # passes the point at many times this error, and close by.
    pH, errors = [2.0, 3.0, 4.0, 5.0, 6.0], [0.003, 0.0124, 0.0274, 0.0177]
    never = fitHill(pH, [0.9955, 0.9205, 0.5925, 0.179, 0.0], [*errors, 0.0])
    once = fitHill(pH, [0.9955, 0.9205, 0.5925, 0.179, 0.0005], [*errors, 0.0005])
    assert once[0] == pytest.approx(never[0], abs=0.01) and once[1] == pytest.approx(never[1], rel=0.2) and once[1] < 0.1
    far = fitHill(pH, [0.9955, 0.9205, 0.5925, 0.179, 0.15], [*errors, 0.0005])
    assert far[1] > 3.0 * once[1]                                    # one that is far from it is something else


def test_the_points_on_the_plateaus_do_not_hide_the_scatter_of_the_others():
    def error(pH):
        fraction = hill(pH, 4.5, 1.0) + 0.07 * np.where(pH % 2, 1.0, -1.0) * (abs(pH - 4.5) < 2)
        return fitHill(pH, np.clip(fraction, 0.0, 1.0), np.where(abs(pH - 4.5) < 2, 0.01, 0.0))[1]
    assert error(np.arange(-4.0, 14.0)) == pytest.approx(error(np.arange(2.0, 8.0)), rel=0.1)


@pytest.mark.parametrize("fractions, errors, width", [
    ([1.0, 1.0, 0.9, 0.0, 0.0], [0.0, 0.0, 0.03, 0.0, 0.0], 1.0),     # pKa 4.2 if n is 5, and 4.95 if it is 1
    ([1.0, 1.0, 0.95, 0.04, 0.0], [0.0, 0.0, 0.2, 0.01, 0.0], 1.0),
    ([1.0, 1.0, 0.6, 0.0, 0.0], [0.0, 0.0, 0.1, 0.0, 0.0], 2.0),      # the one point may be on either side of it
    ([1.0, 1.0, 0.4, 0.0, 0.0], [0.0, 0.0, 0.1, 0.0, 0.0], 2.0),
])
def test_the_error_of_a_pka_is_no_larger_than_the_gap_it_is_in(fractions, errors, width):
    pKa, error, n, note = fitHill([2.0, 3.0, 4.0, 5.0, 6.0], fractions, errors)
    assert 3.9 < pKa < 5.0 and n > 2.5 and note == ""
    assert error == pytest.approx(width / math.sqrt(12.0))            # anywhere in it with the same probability


def test_a_pka_is_extrapolated_where_it_is_outside_the_sampled_ph():
    # Whatever the points do: one of these is below one half by chance, and none of those is.
    pH = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    pKa, _, _, note = fitHill(pH, [1.0, 1.0, 1.0, 1.0, 1.0, 0.95, 0.48, 0.75], [0.05] * 8)
    assert pKa > 8.0 and note == "pKa outside sampled pH (extrapolated)"
    pKa, _, _, note = fitHill(pH, [1.0, 1.0, 1.0, 0.98, 0.93, 0.85, 0.6, 0.52], [0.05] * 8)
    assert 7.0 < pKa < 8.0 and note == ""


@pytest.mark.parametrize("at, stuck", [(4.0, 1.0), (4.0, 0.0), (5.0, 0.0)])
def test_a_run_that_was_stuck_is_as_far_off_as_it_is_from_the_curve(at, stuck):
    # Its fraction is all or nothing, and has no error of its own: it would be the best of all points.
    pH = np.arange(2.0, 7.1, 0.5)
    fraction, error = hill(pH, 4.5, 1.0), np.full(pH.size, 0.01)
    good = fitHill(pH, fraction, error)[1]
    pKa, told, _, _ = fitHill(pH, np.where(pH == at, stuck, fraction), np.where(pH == at, 0.0, error))
    assert abs(pKa - 4.5) > 3.0 * good and told > 0.4 * abs(pKa - 4.5)


def test_a_narrow_scan_around_the_pka_is_enough():
    pH = np.array([4.25, 4.4, 4.6, 4.75])                             # the curve falls by 0.25 between them
    pKa, error, n, note = fitHill(pH, hill(pH, 4.5, 0.9), [0.01] * 4)
    assert (pKa, n) == (pytest.approx(4.5, abs=0.01), pytest.approx(0.9, abs=0.01)) and 0.0 < error < 0.1 and note == ""
    # One that is as flat over many pH values is no curve.
    assert fitHill(np.arange(1.0, 9.0), np.linspace(0.62, 0.42, 8), [0.01] * 8)[3] == "barely titrates in range"


def test_no_error_is_given_where_the_points_do_not_tell_it():
    # A site that is protonated at every pH that was run: the pKa of the fit is as good as any other above them.
    pKa, error, _, note = fitHill([1.0, 2.0, 3.0, 4.0], [1.0] * 4, [0.0] * 4)
    assert pKa > 4.0 and math.isnan(error) and note == "barely titrates in range"
    # What is extrapolated has the error of the Hill curve at best, and nobody saw that the curve is one.
    pKa, error, _, note = fitHill([1.0, 2.0, 3.0, 4.0], [1.0, 0.95, 0.8, 0.6], [0.01] * 4)
    assert pKa > 4.0 and math.isnan(error) and note == "pKa outside sampled pH (extrapolated)"
    # Each is all or nothing, and none has an error to make one of. (The gap they are around tells more.)
    assert fitHill([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 0.0, 0.0], [0.0] * 4)[1] == pytest.approx(1.0 / math.sqrt(12.0))
    # Nor has any of a short run whose blocks happen to agree, and that is no pKa without an error.
    _, error, n, _ = fitHill([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 0.9, 0.5, 0.1, 0.0], [0.0] * 5)
    assert 0.8 < n < 1.2 and error == pytest.approx(2.0 / math.sqrt(12.0))


def _write(path, sweeps, **header):
    with CpHMDLogWriter.create(str(path), {**_HEADER, **header}, overwrite=True, sync=False) as log:
        for step, pH, states in sweeps:
            log.append(step=step, time=step * 0.002, pH=pH, states=states)


@pytest.mark.stochastic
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
    # Two replicas on a two-rung ladder that swap pH every other sweep: each log mixes both pH, and
    # at every step the two pH are held by different replicas.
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
    # The pH-3 series takes replica 0's record at the steps it held pH 3, replica 1's otherwise.
    expected = [(a if (k // 2) % 2 == 0 else b)[k][2] for k in range(40)]
    assert series[3.0] == expected


def _acid(flags, first=1, every=1):
    """The records of one run at pH 4 whose acid is protonated where ``flags`` says so."""
    return [(every * (first + k), 4.0, {"3": flag, "7": 0}) for k, flag in enumerate(flags)]


def _order(folder, pH=4.0):
    """The acid's states at a pH, one run after the other."""
    return [states["3"] for states in seriesByPH(str(folder / "*.pro"))[1][pH]]


def _acidAt4(tmp_path, **options):
    return next(site for site in TitrationCurves.fromLogs(str(tmp_path / "*.pro"), **options).sites
                if site.residueId == "3").points[0]


def test_replicates_are_runs_of_their_own(tmp_path, recwarn):
    # Two runs at one pH, stuck in one state each. Their records mixed by step would change state at every
    # step: many transitions, a tiny error and a clean verdict, where nothing was sampled at all.
    _write(tmp_path / "one.pro", _acid([1] * 100))
    _write(tmp_path / "two.pro", _acid([0] * 100))
    residues, series = seriesByPH(str(tmp_path / "*.pro"))
    assert [states["3"] for states in series[4.0]] == [1] * 100 + [0] * 100
    point = _acidAt4(tmp_path, burnin=0.0)
    assert (point.fraction, point.numTransitions, point.numSamples) == (0.5, 0, 200)
    assert point.sem > 0.1 and point.verdict == "UNDER-SAMPLED (0 transitions)"
    # The same at a second pH. Which log goes with which of the first pH makes no difference, and nothing is said.
    for name, flag in (("x_6", 1), ("y_6", 0)):
        _write(tmp_path / f"{name}.pro", [(step, 6.0, {"3": flag, "7": 0}) for step in range(1, 101)])
    assert _order(tmp_path) == _order(tmp_path, pH=6.0) == [1] * 100 + [0] * 100 and not recwarn


def test_the_burn_in_is_taken_from_the_start_of_every_run(tmp_path, recwarn):
    # The first 40 % of each run is what it started from, and is protonated here. One run is three times the other.
    _write(tmp_path / "one.pro", _acid([1] * 40 + [0] * 60))
    _write(tmp_path / "two.pro", _acid([2] * 120 + [0] * 180))
    assert _acidAt4(tmp_path).fraction == 0.0 and _acidAt4(tmp_path).numSamples == 60 + 180
    assert _acidAt4(tmp_path, burnin=0.0).fraction == 0.4 and _acidAt4(tmp_path, burnin=0.0).numSamples == 400
    # No more than that is left out.
    _write(tmp_path / "one.pro", _acid([1] * 41 + [0] * 59))
    assert _acidAt4(tmp_path).fraction == pytest.approx(1 / (60 + 180))
    _write(tmp_path / "two.pro", _acid([2] * 121 + [0] * 179))
    assert _acidAt4(tmp_path).fraction == pytest.approx(2 / (60 + 180)) and not recwarn


def test_jobs_that_continue_one_another_are_one_run(tmp_path, recwarn):
    # Whatever file each of them wrote.
    started, ran = [1] * 40, [0] * 60
    _write(tmp_path / "b_first.pro", _acid(started[:20]))
    _write(tmp_path / "a_second.pro", _acid(started[20:] + ran, first=21))
    assert _acidAt4(tmp_path).fraction == 0.0 and _acidAt4(tmp_path).numSamples == 60
    # The log of one between them is missing: 40 % of the time from the first step to the last is step 120.
    _write(tmp_path / "b_first.pro", _acid([1] * 99 + [0]))
    _write(tmp_path / "a_second.pro", _acid([0] * 100, first=201))
    assert _acidAt4(tmp_path).fraction == 0.0 and not recwarn


@pytest.mark.parametrize("jobs, end", [(((1, 100), (10, 90)), 400), (((10, 10), (1, 100)), 135)])
def test_the_burn_in_is_a_share_of_the_records_and_of_the_time(tmp_path, jobs, end):
    # Jobs of (interval, records), after 5000 steps without a log. In the first run 40 % of the records are from the
    # first 76 of the 1000 steps. In the second 40 % of the steps hold 8 of the 110 records.
    steps = [5000]
    for interval, records in jobs:
        steps += [steps[-1] + interval * (k + 1) for k in range(records)]
    del steps[0]
    for last, fraction in ((end - 1, 0.0), (end, 1 / sum(step >= 5000 + end for step in steps))):
        _write(tmp_path / "run.pro", [(step, 4.0, {"3": int(step <= 5000 + last), "7": 0}) for step in steps])
        assert _acidAt4(tmp_path).fraction == pytest.approx(fraction)


@pytest.mark.parametrize("files", ["one", "each"])
def test_a_job_that_repeats_the_end_of_the_one_before_continues_its_run(tmp_path, files):
    # Three jobs of 100 records, each continued from files that were 10 records old when the job was killed. The
    # run has left its start (protonated) after 35 % of the whole, which is past the first 40 % of the first job.
    whole = [1] * 100 + [0] * 180
    jobs = [_acid(whole[first:first + 100], first=first + 1) for first in (0, 90, 180)]
    if files == "one":                                       # all of them wrote into one log, whose steps go back
        _write(tmp_path / "run.pro", [record for job in jobs for record in job])
    else:
        for number, job in enumerate(jobs):
            _write(tmp_path / f"job{number}.pro", job)
    point = _acidAt4(tmp_path)
    assert (point.fraction, point.numTransitions, point.numSamples) == (0.0, 0, 78 + 100)        # from step 113
    # The records that two jobs made of one step are both there, and what lies between them is no transition.
    residues, series = seriesByPH(str(tmp_path / "*.pro"))
    assert [states["3"] for states in series[4.0]] == whole[:100] + whole[90:190] + whole[180:]
    point = _acidAt4(tmp_path, burnin=0.0)
    assert (point.numTransitions, point.numSamples) == (1, 300)


@pytest.mark.parametrize("files", ["one", "each"])
def test_a_job_that_dies_at_once_is_no_run_of_its_own(tmp_path, files, recwarn):
    # The second job made three records, and the third began where it had. The run leaves its start after a third.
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
    (((1, 40), (36, 38), (36, 200)), 0),                     # the second job died after three rounds,
    (((1, 40), (36, 36), (36, 200)), 2),                     # or in the first, when two replicas had not written yet
    (((1, 42), (41, 200)), 2)])                              # a job is killed inside a round, soon after a checkpoint
def test_the_burn_in_of_an_exchange_is_that_of_all_its_jobs(tmp_path, recwarn, name, jobs, silent):
    ladder = [3.0, 4.0, 5.0, 6.0]

    def write(start):
        """The run leaves its start after some steps. Until then the acid's state is the number of the job."""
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

    records = write(79)                          # (of 200 steps; one that two jobs made can count twice in one log)
    acid = TitrationCurves.fromLogs(str(tmp_path / "*.pro")).sites[0]
    assert [(point.pH, point.fraction) for point in acid.points] == [(pH, 0.0) for pH in ladder]
    assert sum(len(_order(tmp_path, pH)) for pH in ladder) == len(records) and not recwarn
    if "job" in name or not silent:                          # (else one record is said to be of the next job)
        for pH in ladder:
            states = [states["3"] for _, at, states in records if at == pH]
            assert _order(tmp_path, pH) == sorted(filter(None, states)) + [0] * states.count(0)
    write(81)                                                # the first step after the burn-in
    assert all(p.fraction > 0 for p in TitrationCurves.fromLogs(str(tmp_path / "*.pro")).sites[0].points)


def _writeAll(folder, **logs):
    """These logs, and no other."""
    for path in folder.glob("*.pro"):
        path.unlink()
    for name, records in logs.items():
        _write(folder / f"{name}.pro", records)


def test_what_a_log_holds_is_one_run(tmp_path, recwarn):
    # The second replicate went back to step 30, where the first one has stopped, but wrote on in its own log.
    started, ran = [1] * 40, [0] * 60
    _writeAll(tmp_path, a=_acid([0] * 30), b=_acid([1] * 50) + _acid([2] * 60, first=31))
    assert _order(tmp_path) == [0] * 30 + [1] * 50 + [2] * 60
    assert _acidAt4(tmp_path, burnin=0.5).fraction == (5 + 45) / (15 + 5 + 45)          # from step 16, and from 46
    # A run that was started from its first step again has a burn-in every time, however far it got the last time.
    _writeAll(tmp_path, a=_acid(started + ran) + _acid(started + ran) + _acid(started[:20]))
    assert _acidAt4(tmp_path).fraction == 0.0 and _acidAt4(tmp_path).numSamples == 120
    # At every pH that it was at.
    _writeAll(tmp_path, a=_acid(started + ran) + [(step, 6.0, {"3": 0, "7": 0}) for step in range(51, 101)])
    assert sorted(seriesByPH(tmp_path / "a.pro")[1]) == [4.0, 6.0] and _acidAt4(tmp_path).fraction == 0.0
    # Its next job may have a log of its own.
    _writeAll(tmp_path, a=_acid([1] * 30) + _acid([1] * 80 + [0] * 20), b=_acid([0] * 100, first=101))
    assert _acidAt4(tmp_path).fraction == 0.0 and not recwarn


@pytest.mark.parametrize("jobs", [
    ((1, 200, 1), (201, 400, 1), (401, 600, 1), (201, 1600, 1)),     # the last goes on from the files of the first,
    ((2, 200, 2), (202, 430, 2), (201, 1200, 1)),                    # or began its records before a job that failed
    ((1, 200, 1), (201, 1000, 1), (201, 250, 1)),                    # or has only just begun;
    ((1, 1000, 1), (101, 390, 1), (51, 250, 1))])                    # the first job got the furthest
def test_a_job_may_go_on_from_older_files_than_the_one_before(tmp_path, recwarn, jobs):
    end = 1 + 0.4 * (max(last for _, last, _ in jobs) - 1)
    for ladder in ([4.0], [4.0, 5.0, 6.0]):                          # one run; the replicas of an exchange
        _writeAll(tmp_path, **{
            f"job{number}_{replica}": [(step, ladder[(replica + step * number) % len(ladder)],
                                        {"3": int(step < end - 2), "7": 0}) for step in range(first, last + 1, every)]
            for number, (first, last, every) in enumerate(jobs) for replica in range(len(ladder))})
        curves = TitrationCurves.fromLogs(str(tmp_path / "*.pro"))
        assert [point.fraction for point in curves.sites[0].points] == [0.0] * len(ladder) and not recwarn


def test_the_log_of_one_replica_may_end_before_the_others(tmp_path):
    # It was copied while the exchange was running, say. The states of the first 40 % of the run are protonated.
    ladder = [4.0, 5.0]
    logs = [[(step, ladder[(replica + step // 50) % 2], {"3": int(step < 400), "7": 0}) for step in range(1, 1001)]
            for replica in (0, 1)]
    _writeAll(tmp_path, a=logs[0], b=logs[1][:500])
    assert [point.fraction for point in TitrationCurves.fromLogs(str(tmp_path / "*.pro")).sites[0].points] == [0.0, 0.0]


@pytest.mark.parametrize("other", ["next job", "first step", "more replicates"])
def test_runs_at_another_ph_have_no_part_in_the_burn_in(tmp_path, recwarn, other):
    # Three replicates at pH 4 that begin at one step, with a log each: 600 records of the long one count, and 180 of
    # each of the others.
    short = {name: _acid([1] * 300) for name in "bc"}
    at6 = {"next job": dict(x=range(1, 501), y=range(501, 1001)), "first step": dict(x=range(20, 1500)),
           "more replicates": dict(x=range(1, 3001), y=range(1, 2001), z=range(1, 101))}[other]
    logs = {name: [(step, 6.0, {"3": 0, "7": 0}) for step in steps] for name, steps in at6.items()}
    _writeAll(tmp_path, a=_acid([0] * 1000), **short, **logs)
    point = _acidAt4(tmp_path)
    assert (point.fraction, point.numSamples) == (360 / 960, 960) and not recwarn
    # One run at pH 4, whose second job went on from older files: 60 records of the first, and all 40 of the second.
    _writeAll(tmp_path, a=_acid([1] * 40 + [0] * 60), b=_acid([1] * 40, first=51), **logs)
    assert _acidAt4(tmp_path).fraction == 40 / 100 and not recwarn


def test_which_replicate_a_later_job_continued_is_not_known(tmp_path, recwarn):
    # Two replicates, three times as long the one as the other, and every job wrote a log of its own.
    _writeAll(tmp_path, a1=_acid([1] * 40 + [0] * 10), a2=_acid([0] * 50, first=51),
              b1=_acid([1] * 120 + [0] * 30), b2=_acid([0] * 160, first=141))
    with pytest.warns(UserWarning, match=r"^Several runs begin at step 1, and a later job may have gone on with any of "
                                         r"them \(\S*a2\.pro and 1 more\)\. The shorter ones lose more ") as said:
        point = _acidAt4(tmp_path)
    assert len(said) == 1 and said[0].filename == __file__                  # the line that gave the logs
    assert (point.fraction, point.numSamples) == (0.0, 30 + 160)               # from step 121: nothing of a burn-in
    # One such log is named once, though it holds two jobs. The short replicate has one log, and loses all of it.
    _writeAll(tmp_path, a=_acid([1] * 90), b1=_acid([1] * 100 + [0] * 50),
              b2=_acid([0] * 60, first=141) + _acid([0] * 60, first=191))
    # (At another pH one run has a later job too, which is not named: there it is known.)
    at6 = [(step, 6.0, {"3": 0, "7": 0}) for step in range(1, 31)]
    _write(tmp_path / "c1.pro", at6[:10])
    _write(tmp_path / "c2.pro", at6[10:])
    with pytest.warns(UserWarning, match=r"any of them \(\S*b2\.pro\)\. ") as said:
        assert _acidAt4(tmp_path).fraction == 0.0
    assert len(said) == 1
    # A first job that failed and was started again looks the same. What it wrote counts for nothing.
    _writeAll(tmp_path, job1=_acid([1] * 30), job2=_acid([1] * 80 + [0] * 20), job3=_acid([0] * 100, first=101))
    with pytest.warns(UserWarning, match="If the first job at a pH failed and was started again, leave out what"):
        assert _acidAt4(tmp_path).fraction == 0.0
    # So does a log that was begun by a later job, and has the run from its beginning as well.
    _writeAll(tmp_path, job1=_acid([1] * 50), rest=_acid([1] * 30 + [0] * 20, first=51) + _acid([1] * 80 + [0] * 120))
    with pytest.warns(UserWarning, match=r"any of them \(\S*rest\.pro\)"):
        assert _acidAt4(tmp_path).fraction == 0.0


def test_where_the_steps_go_back_no_transition_is_counted(tmp_path):
    _write(tmp_path / "one.pro", _acid([1] * 10) + _acid([0] * 10, first=8))
    point = _acidAt4(tmp_path, burnin=0.0)
    assert (point.fraction, point.numTransitions, point.numSamples) == (0.5, 0, 20)
    assert TitrationCurves.fromLogs(tmp_path / "one.pro").sites[0].numChanges == 0


def test_a_run_that_was_taken_from_ph_to_ph_loses_a_burn_in_at_each(tmp_path):
    # One simulation, one log: a hundred steps at pH 4 and three hundred at pH 5.
    for more in (0, 1):                                      # protonated until the burn-in is over, or a record longer
        _write(tmp_path / "scan.pro", [(step, 4.0, {"3": int(step <= 40 + more), "7": 0}) for step in range(1, 101)]
               + [(100 + step, 5.0, {"3": int(step <= 120 + more), "7": 0}) for step in range(1, 301)])
        points = TitrationCurves.fromLogs(tmp_path / "scan.pro").sites[0].points
        assert [(point.pH, point.fraction) for point in points] == [(4.0, more / 60), (5.0, more / 180)]


def test_sweeps_of_one_step_are_records_of_one_run(tmp_path):
    # Sweeps without dynamics between them: every record has the step of the one before.
    _write(tmp_path / "one.pro", _acid([k % 2 for k in range(100)], every=0))
    residues, series = seriesByPH(tmp_path / "one.pro")
    assert [states["3"] for states in series[4.0]] == [k % 2 for k in range(100)]
    assert _acidAt4(tmp_path).numTransitions == 59
    assert TitrationCurves.fromLogs(tmp_path / "one.pro").sites[0].numChanges == 99       # from the first record on


def test_the_runs_of_a_replica_exchange_are_kept_apart(tmp_path):
    # Two replicas on two rungs, run twice, and the first run continued from files older than its last record.
    ladder = [3.0, 6.0]

    def replicas(run, steps, swaps):
        """The records of both replicas; a state names the run, so the series tells where it is from."""
        return [[(step, ladder[(replica + swaps(step)) % 2], {"3": run, "7": replica}) for step in steps]
                for replica in (0, 1)]

    first = replicas(0, range(1, 11), lambda step: step % 2)
    tail = replicas(1, range(8, 15), lambda step: (step + (step != 9)) % 2)     # other swaps than before, but for one
    second = replicas(2, range(1, 11), lambda step: step // 3 % 2)
    for replica in (0, 1):
        _write(tmp_path / f"a_{replica}.pro", first[replica] + tail[replica])
        _write(tmp_path / f"b_{replica}.pro", second[replica])
    residues, series = seriesByPH(str(tmp_path / "*.pro"))
    for pH in ladder:
        assert [states["3"] for states in series[pH]] == [0] * 10 + [2] * 10 + [1] * 7
    # The same, had each job written logs of its own, and the second one been longer than the first.
    tail = replicas(1, range(8, 31), lambda step: (step + (step != 9)) % 2)
    for replica in (0, 1):
        _write(tmp_path / f"f1_{replica}.pro", first[replica])
        _write(tmp_path / f"f2_{replica}.pro", tail[replica])
    residues, series = seriesByPH(str(tmp_path / "f*.pro"))
    for pH in ladder:
        assert [states["3"] for states in series[pH]] == [0] * 10 + [1] * 23
    # A job that died at once, and one that was made again to its end, in logs that hold every job. The records of
    # both replicas come before those of the next job, whatever pH they were at.
    for replica in (0, 1):
        jobs = [[(step, ladder[(replica + swap) % 2], {"3": job, "7": 0}) for step in steps] for job, steps, swap in
                ((0, range(1, 11), 0), (1, range(8, 10), 0), (2, range(8, 15), 0), (3, range(8, 15), 1))]
        _write(tmp_path / f"e_{replica}.pro", [record for job in jobs for record in job])
    residues, series = seriesByPH(str(tmp_path / "e_*.pro"))
    for pH in ladder:
        assert [states["3"] for states in series[pH]] == [0] * 10 + [1] * 2 + [2] * 7 + [3] * 7


def test_logs_that_were_sorted_by_ph_are_told_from_those_of_the_replicas(tmp_path):
    # In a sorted log another replica may hold the pH at the next record, so a site that never changed its state
    # changes it there, and has a pKa like any other.
    for pH, flags in ((3.0, [1, 1]), (4.0, [1, 0]), (5.0, [0, 0])):
        _write(tmp_path / f"pH_{pH:g}.pro", [(k + 1, pH, {"3": flags[k % 2], "7": 0}) for k in range(200)], sortedByPH=True)
    with pytest.warns(UserWarning, match=r"^These logs were sorted by pH \(protonica demux\)\..* Give the logs that the "
                                         r"replicas wrote\.$") as said:
        curves = TitrationCurves.fromLogs(str(tmp_path / "*.pro"))
    assert len(said) == 1 and said[0].filename == __file__
    assert [site.numChanges for site in curves.sites] == [None, None] and curves.sites[0].pKa == pytest.approx(4.0)
    curves.writeJSON(str(tmp_path / "pka.json"))
    assert json.loads((tmp_path / "pka.json").read_text())["sites"][0]["n_changes"] is None
    # With the logs that they were made of, every record would count twice.
    _write(tmp_path / "replica_0.pro", _acid([1, 0] * 100))
    with pytest.raises(ValueError, match=r"^pH_3\.pro was sorted by pH \(protonica demux\) and replica_0\.pro was not\."):
        TitrationCurves.fromLogs(str(tmp_path / "*.pro"))


def test_frame_logs_among_protonation_logs_are_left_out(tmp_path, capsys):
    # "replica_*.pro" also matches the frame logs written beside the trajectories. Their records
    # are one per saved frame, a subset in time of what the protonation logs hold; counting them
    # too would weight those moments twice.
    sweeps = [(100 * (k + 1), 4.0, {"3": k % 2, "7": 0}) for k in range(20)]
    _write(tmp_path / "replica_0.pro", sweeps)
    _write(tmp_path / "replica_0.frames.pro", sweeps[4::5], format=FRAME_LOG_FORMAT)
    with pytest.warns(UserWarning, match=r"1 frame log left out \(replica_0.frames.pro\)"):
        residues, series = seriesByPH(str(tmp_path / "replica_*.pro"))
    assert len(series[4.0]) == 20
    with pytest.warns(UserWarning, match="frame log left out"):
        curves = TitrationCurves.fromLogs(str(tmp_path / "replica_*.pro"), burnin=0.0)
    assert curves.numLogs == 1
    # The command line says so in a line of its output, since there the pattern is the usual one.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert main([str(tmp_path / "replica_*.pro")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("1 frame log left out (replica_0.frames.pro): the curves are")
    assert "\n1 logs · pH 4 · " in printed

    # Frame logs on their own are analyzed like any log: the states of the saved frames. A record
    # that marks a frame nothing is known about has no pH to be counted at.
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
    with pytest.raises(ValueError, match="other residues"):
        seriesByPH(str(tmp_path / "*.pro"))
    CpHMDLogWriter.create(str(tmp_path / "two.pro"), other, overwrite=True, sync=False).close()
    assert len(seriesByPH(str(tmp_path / "*.pro"))[1][4.0]) == 1                    # one that holds nothing is left out
    with pytest.raises(FileNotFoundError):
        seriesByPH(str(tmp_path / "nothing_*.pro"))


def test_a_log_that_is_not_there_is_not_passed_over(tmp_path):
    # One of several, which used to give the curves without its pH and say nothing.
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


def test_the_name_of_a_file_is_that_file_and_no_pattern(tmp_path):
    # As a pattern, "run[1].pro" is run1.pro: with both there, the other run's log used to be read.
    _write(tmp_path / "run[1].pro", [(k, 4.0, {"3": k % 2, "7": 0}) for k in range(20)])
    _write(tmp_path / "run1.pro", [(k, 6.0, {"3": k % 2, "7": 0}) for k in range(20)])
    assert TitrationCurves.fromLogs(tmp_path / "run[1].pro").pHValues == [4.0]
    assert TitrationCurves.fromLogs([str(tmp_path / "run[1].pro"), tmp_path / "run1.pro"]).pHValues == [4.0, 6.0]
    assert TitrationCurves.fromLogs(str(tmp_path / "run[12].pro")).pHValues == [6.0]      # no such file: a pattern


def test_a_log_that_is_found_under_two_names_counts_once(tmp_path, monkeypatch):
    # "latest.pro" is a link that a script keeps to the log of its last job, and "*.pro" matches both.
    _write(tmp_path / "run1.pro", [(k, 6.0, {"3": k % 2, "7": 0}) for k in range(20)])
    monkeypatch.chdir(tmp_path)
    for link in (os.symlink, os.link):
        link("run1.pro", "latest.pro")
        for given in ("*.pro", ["run1.pro", "latest.pro"], ["run1.pro", "./run1.pro", tmp_path / "run1.pro"]):
            assert TitrationCurves.fromLogs(given, burnin=0.0).sites[0].points[0].numSamples == 20
        assert _expand("*.pro") == ["latest.pro"]            # whichever way the directory lists them
        os.remove("latest.pro")


@pytest.mark.parametrize("burnin", [1.0, 40, -0.1, float("nan")])
def test_a_burn_in_is_a_fraction(tmp_path, burnin):
    _write(tmp_path / "pH_4.pro", [(k, 4.0, {"3": k % 2, "7": 0}) for k in range(20)])
    with pytest.raises(ValueError, match=f"burnin is the fraction .* not {burnin:g}"):
        TitrationCurves.fromLogs(str(tmp_path / "pH_4.pro"), burnin=burnin)


def _curve(*points, resname="AS4", chain="A", changes=None):
    """The fitted curve of one site, from ``(pH, fraction, transitions[, verdict])`` points."""
    site = SiteCurve("3", resname, 52, chain, [
        CurvePoint(pH, fraction, 0.01, transitions, 1000, verdict[0] if verdict else
                   f"UNDER-SAMPLED ({transitions} transitions)" if transitions < 30 else "equilibrated within error")
        for pH, fraction, transitions, *verdict in points], **({} if changes is None else {"numChanges": changes}))
    return TitrationCurves([site], [p.pH for p in site.points], len(site.points), 0.4).sites[0]


def _titrated(number, pKa=4.5, n=1.0, pH=tuple(range(1, 9))):
    """The curves of ``number`` sites that titrate as they should."""
    sites = [SiteCurve(str(k), "AS4", 10 + k, "A", [CurvePoint(float(at), float(hill(at, pKa, n)), 0.02, 40, 1000,
                                                              "equilibrated within error") for at in pH])
             for k in range(number)]
    return TitrationCurves(sites, [float(at) for at in pH], len(pH), 0.4)


@pytest.mark.parametrize("number, rows, columns", [(1, 1, 1), (2, 1, 2), (3, 1, 3), (4, 1, 4), (6, 2, 4)])
def test_the_figure_has_one_panel_for_each_site_on_the_same_axes(number, rows, columns):
    pytest.importorskip("matplotlib")
    figure = _titrated(number)._figure({10: 4.0}, "My protein", 4)
    figure.draw_without_rendering()
    drawn = [panel for panel in figure.axes if panel.axison]
    assert len(drawn) == number and len(figure.axes) == rows * columns        # no row or column without a site
    assert [panel.get_title("left") for panel in drawn] == [f"AS4 {10 + k} (A)" for k in range(number)]
    assert all(re.search(r" 4\.50 ± 0\.0[1-9]$", panel.get_title("right")) for panel in drawn)
    assert {(panel.get_xlim(), panel.get_ylim()) for panel in drawn} == {((0.5, 8.5), (-0.08, 1.08))}
    # The axes are named and numbered where they can be read off: below each column, and left of each row.
    below = [k for k, panel in enumerate(figure.axes) if panel.get_xlabel() == "pH"]
    assert below == [k for k in range(number) if k + columns >= number]
    assert [k for k, panel in enumerate(drawn) if panel.xaxis.get_ticklabels()] == below     # (it lists those that are shown)
    assert [panel.get_ylabel() for panel in drawn] == ["protonated fraction" if k % columns == 0 else "" for k in range(number)]
    legend, = figure.legends
    assert legend.get_title().get_text() == "My protein" and len(legend.get_texts()) == 4
    assert len(_titrated(number)._figure(None, "", 4).legends[0].get_texts()) == 3           # no reference to explain
    # Nothing is drawn over the names of the panels.
    top = max(panel.get_tightbbox().y1 for panel in drawn)
    assert legend.get_window_extent().y0 >= top - 1.0 and legend.get_window_extent().x1 <= figure.bbox.width


def test_a_pka_that_was_not_sampled_is_neither_drawn_nor_named():
    pytest.importorskip("matplotlib")
    curves = _sampledAtTheEdge()
    figure = curves._figure(None, "", 5)
    assert [panel.get_title("right") for panel in figure.axes][1:] == [
        "barely titrates in range", "pKa outside sampled pH", "pKa outside sampled pH", "barely titrates in range"]
    assert {panel.get_xlim() for panel in figure.axes} == {(0.5, 8.5)}                       # and stretches no axis
    marked = [len([c for c in panel.collections if len(c.get_paths()) == 1]) for panel in figure.axes]
    assert [marked[0] - count for count in marked] == [0, 1, 1, 1, 1]                        # the line of the fitted pKa


def test_the_figure_draws_no_curve_where_nothing_was_sampled():
    pytest.importorskip("matplotlib")
    curves = _titrated(2)
    curves.sites[1].points = curves.sites[1].points[2:6]                                     # this one at pH 3 to 6
    figure = curves._figure({10: 0.6, 11: 8.6}, "", 5)
    drawn = [max(panel.lines, key=lambda line: len(line.get_xdata())).get_xdata() for panel in figure.axes]
    assert [(line[0], line[-1]) for line in drawn] == [(1.0, 8.0), (3.0, 6.0)]
    assert {panel.get_xlim() for panel in figure.axes} == {(0.5, 8.5)}


def test_the_figure_says_between_which_ph_an_all_or_nothing_curve_falls():
    pytest.importorskip("matplotlib")
    points = [CurvePoint(pH, fraction, 0.0, 40, 1000, "equilibrated within error")
              for pH, fraction in ((3.0, 1.0), (4.0, 1.0), (5.0, 0.0), (6.0, 0.0))]
    name = SiteCurve("3", "AS4", 52, "A", points), SiteCurve("4", "AS4", 1052, "heavy chain", points, insertionCode="B")
    figure = TitrationCurves([name[0]], [3.0, 4.0, 5.0, 6.0], 4, 0.4)._figure({52: 4.5}, "", 4)
    panel, = figure.axes
    assert panel.get_title("right").endswith(" 4 to 5") and "\n" not in panel.get_title("left")
    assert not [line for line in panel.collections if len(line.get_paths()) == 1]             # no line of a fitted pKa,
    assert [line.get_xdata() for line in panel.lines if len(line.get_xdata()) == 2] == [[4.5, 4.5]]      # and the reference
    # What was found moves below the names where one of them is long: the two have one line of the panel.
    figure = TitrationCurves(list(name), [3.0, 4.0, 5.0, 6.0], 4, 0.4)._figure(None, "", 4)
    figure.draw_without_rendering()
    assert [panel.get_title("left") for panel in figure.axes] == ["AS4 52 (A)\n", "AS4 1052B (heavy chain)\n"]


def _sampledAtTheEdge():
    """The curves of a site that titrates as it should and of four whose pKa the points do not bracket."""
    curves = _titrated(5)
    for site, fractions in zip(curves.sites[1:], [
            [1.0] * 7 + [0.98],                                             # it hardly begins to fall
            [1.0] * 5 + [0.95, 0.8, 0.6],                                   # not half of it is seen
            [1.0] * 7 + [0.7],                                              # nor of one as steep as the fit goes
            [0.62, 0.6, 0.58, 0.55, 0.5, 0.48, 0.45, 0.42]]):               # half way at pH 5, and hardly falls
        for point, fraction in zip(site.points, fractions):
            point.fraction, point.sem = fraction, 0.01
    curves = TitrationCurves(curves.sites, curves.pHValues, 8, 0.4)
    assert [site.pKa > 8.0 for site in curves.sites] == [False, True, True, True, False]
    return curves


def test_the_table_the_file_and_the_figure_give_the_same_errors(tmp_path, capsys):
    curves = _sampledAtTheEdge()
    assert curves.sites[3].note == "pKa outside sampled pH (extrapolated); Hill n at its bound"
    curves.printTable()
    curves.writeJSON(str(tmp_path / "pka.json"))
    printed = [line for line in capsys.readouterr().out.splitlines() if "AS4" in line]
    written = json.loads((tmp_path / "pka.json").read_text())["sites"]
    for site, line, entry in zip(curves.sites, printed, written):
        assert ("±" in line) == (entry["pka_sd"] is not None) == math.isfinite(site.pKaSD)
        assert f"{site.pKa:.2f}" in line and entry["pka_fit"] == round(site.pKa, 2)
    assert [math.isfinite(site.pKaSD) for site in curves.sites] == [True, False, False, False, False]


def test_a_comparison_leaves_out_and_names_what_was_not_sampled(tmp_path, capsys):
    curves = _sampledAtTheEdge()
    reference = {10: 4.0, 11: 9.0, 12: 8.5, 14: 5.0, 15: None, 99: 3.0}      # (13 has none, and 99 is not there)
    stats = curves.compare(reference)
    assert stats["n"] == 1 and stats["mae"] == stats["rmse"] == pytest.approx(0.5, abs=0.01)
    assert stats["leftOut"] == ["AS4 11 (A)", "AS4 12 (A)", "AS4 14 (A)"]
    curves.printTable(reference)
    printed = capsys.readouterr().out
    assert "vs reference over 1 sites:  MAE 0.50" in printed
    assert "not compared, since nothing tells how far off they are:  AS4 11 (A), AS4 12 (A), AS4 14 (A)\n" in printed
    assert [("+" in line.split("note")[0].split("barely")[0]) for line in printed.splitlines() if line.startswith("  AS4")] == \
        [True, False, False, False, False]
    curves.writeJSON(str(tmp_path / "pka.json"), reference)
    written = json.loads((tmp_path / "pka.json").read_text())["sites"]
    assert [entry["delta"] for entry in written] == [0.5, None, None, None, None]
    assert [entry["pka_ref"] for entry in written] == [4.0, 9.0, 8.5, None, 5.0]
    # None of them can be compared, or all can: one of the two lines.
    assert curves.compare({11: 9.0}) == {"n": 0, "mae": pytest.approx(math.nan, nan_ok=True),
                                         "rmse": pytest.approx(math.nan, nan_ok=True), "leftOut": ["AS4 11 (A)"]}
    curves.printTable({11: 9.0})
    assert "vs reference" not in capsys.readouterr().out
    curves.printTable({10: 4.0})
    assert "not compared" not in capsys.readouterr().out


def test_a_comparison_leaves_out_a_site_that_hardly_ever_changed_its_state():
    # Such a pKa was off by one to two units where all replicas had begun with the proton.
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


def test_drawing_leaves_the_plots_of_the_session_alone(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    from matplotlib import pyplot
    before = matplotlib.get_backend()
    try:
        pyplot.switch_backend("svg")                      # (as the one of a notebook, or a window, would be)
        pyplot.figure()
        shown = pyplot.get_fignums()
        assert _titrated(1).plot(str(tmp_path / "curves.png")) is True
        assert matplotlib.get_backend() == "svg" and pyplot.get_fignums() == shown
    finally:
        pyplot.close("all")
        pyplot.switch_backend(before)
    with open(tmp_path / "curves.png", "rb") as written:
        assert written.read(8) == b"\x89PNG\r\n\x1a\n"


def test_without_matplotlib_no_figure_is_written_and_a_warning_says_why(tmp_path, monkeypatch):
    for name in ("matplotlib", "matplotlib.figure", "matplotlib.lines"):
        monkeypatch.setitem(sys.modules, name, None)      # its import fails
    with pytest.warns(UserWarning, match="matplotlib is not installed") as caught:
        assert _titrated(1).plot(str(tmp_path / "curves.png")) is False
    assert caught[0].filename == __file__ and not (tmp_path / "curves.png").exists()


def test_a_pka_that_no_point_decides_is_said_to_lie_between_two(tmp_path, capsys):
    # Each of the four runs came to its state in the burn-in, and stayed.
    site = _curve((3.2, 1.0, 0), (3.6, 1.0, 0), (4.4, 0.0, 0), (4.8, 0.0, 0), changes=4)
    assert 3.6 < site.pKa < 4.4 and math.isnan(site.pKaSD) and math.isnan(site.hillN)
    assert site.note == ("all or nothing at every pH: the pKa is between 3.6 and 4.4; "
                         "4 changes of state in all logs, too few for an error")
    curves = TitrationCurves([site], [3.2, 3.6, 4.4, 4.8], 4, 0.4)
    curves.printTable()
    assert capsys.readouterr().out.splitlines()[-1].split()[:6] == ["AS4", "52", "(A)", "4.00", "--", "all"]
    curves.writeJSON(str(tmp_path / "pka.json"))
    written = json.loads((tmp_path / "pka.json").read_text())["sites"][0]
    assert written["hill_n"] is None and written["note"] == site.note and written["n_changes"] == 4
    curves.plot(str(tmp_path / "curves.png"))                 # a pKa without a curve through the points
    # The two points next to it are named where they have few transitions; those outside are not asked.
    site = _curve((3.0, 0.99, 12), (4.0, 0.985, 40), (5.0, 0.01, 8), (6.0, 0.0, 0))
    assert site.note == "all or nothing at every pH: the pKa is between 4 and 5; under-sampled at pH 5"
    assert 4.0 < site.pKa < 5.0 and math.isnan(site.pKaSD) and math.isnan(site.hillN)      # (no number that the fit gives them means anything)
    # Three records of a hundred in the other state are not nothing.
    assert _curve((3.0, 1.0, 40), (4.0, 0.97, 40), (5.0, 0.0, 40), (6.0, 0.0, 40)).note == "Hill n at its bound"
    # Stuck runs need not be in order.
    site = _curve((3.0, 1.0, 40), (4.0, 0.0, 40), (5.0, 1.0, 40), (6.0, 0.0, 40))
    assert site.note == "all or nothing at every pH: the pKa is between 3 and 6"


def test_a_site_that_never_changed_its_state_has_no_pka():
    # The fractions are those of the states that the runs began with. Runs that begin in the state their pH
    # favors have a curve before the first step.
    site = _curve((3.2, 1.0, 0), (3.6, 1.0, 0), (4.4, 0.0, 0), (4.8, 0.0, 0), changes=0)
    assert all(math.isnan(value) for value in (site.pKa, site.pKaSD, site.hillN))
    assert site.note == "no change of state in any log"
    site = _curve((3.0, 1.0, 0), (4.0, 1.0, 0), (5.0, 1.0, 0), changes=0)
    assert math.isnan(site.pKa) and site.note == "barely titrates in range; no change of state in any log"


def test_few_changes_of_state_are_told_of_where_every_point_has_seen_many():
    # The replicas of an exchange bring their states along, so a point can see hundreds of transitions of a site that changed its own state seven times.
    points = (2.0, 0.99, 300), (3.0, 0.9, 300), (4.0, 0.5, 300), (5.0, 0.1, 300), (6.0, 0.01, 300)
    site = _curve(*points, changes=7)
    assert site.note == "under-sampled: 7 changes of state in all logs" and math.isfinite(site.pKaSD)
    assert _curve(*points, changes=700).note == ""


@pytest.mark.parametrize("changes", [0, 4])
def test_the_exchanges_of_a_replica_exchange_are_no_changes_of_state(tmp_path, changes):
    # Four replicas on four rungs whose neighbors swap at every other record, two of them protonated from start to
    # end. At one pH the state goes to and fro with the replicas that come by, and the curve looks like one.
    ladder, at, logs = [3.0, 4.0, 5.0, 6.0], [0, 1, 2, 3], [[] for _ in range(4)]
    rng = np.random.default_rng(3)
    for step in range(1, 2001):
        for replica, rung in enumerate(at):
            flag = int(replica < 2 and not (changes and replica == 0 and step in (500, 502)))
            logs[replica].append((step, ladder[rung], {"3": flag, "7": 0}))
        for low in range(step % 2, 3, 2):
            a, b = at.index(low), at.index(low + 1)
            if rng.random() < (0.05 if a < 2 <= b else 1.0):           # the protonated ones stay where the pH is low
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


def test_the_note_names_the_points_that_decide_the_pka_and_are_not_sampled():
    drifting = "STILL DRIFTING"
    # The outer points have few transitions as well, as they do in a good run.
    good = _curve((2.0, 0.99, 4), (3.0, 0.85, 20), (4.0, 0.5, 900), (5.0, 0.15, 20), (6.0, 0.01, 4), changes=2000)
    assert good.note == "" and good.pKa == pytest.approx(4.0, abs=0.05) and good.hillN == pytest.approx(0.8, abs=0.1)
    site = _curve((2.0, 0.99, 4), (3.0, 0.78, 12), (4.0, 0.5, 900, drifting), (5.0, 0.22, 9), (6.0, 0.01, 4))
    assert site.note == "under-sampled at pH 3, 5; still drifting at pH 4"
    # A run that was stuck where the curve falls is all or nothing itself, and pulls the pKa to its side.
    site = _curve((3.0, 0.91, 400), (3.5, 0.76, 400), (4.0, 1.0, 0), (4.5, 0.24, 400), (5.0, 0.09, 400))
    assert site.pKa > 4.3 and site.note == "under-sampled at pH 4"
    # A curve that falls beyond the points is told from the last one, or from the first.
    assert _curve((2.0, 0.99, 0), (4.0, 0.95, 40), (6.0, 0.81, 5)).note == \
        "barely titrates in range; under-sampled at pH 6"
    assert _curve((2.0, 0.19, 5), (4.0, 0.05, 40), (6.0, 0.01, 0)).note == \
        "barely titrates in range; under-sampled at pH 2"
    # As steep as the fit goes: how steep the curve is, the points do not tell, and its pKa is anywhere between two.
    steep = _curve((3.0, 1.0, 900), (4.0, 0.95, 900), (4.4, 0.05, 900), (5.0, 0.0, 900))
    assert steep.hillN == 5.0 and steep.note == "Hill n at its bound"
    assert steep.pKaSD == pytest.approx(0.4 / math.sqrt(12.0))


def test_a_site_without_a_chain_name_has_none_in_its_label():
    assert _curve((3.0, 0.9, 99), (4.0, 0.5, 99), (5.0, 0.1, 99), chain=" ").label == "AS4 52"
    assert _curve((3.0, 0.9, 99), (4.0, 0.5, 99), (5.0, 0.1, 99), chain="B").label == "AS4 52 (B)"


def test_residues_with_the_same_number_are_told_apart(tmp_path, capsys):
    # The numbers of an antibody, 52 and 52A in chain H, and two chains without a name that both have a 52.
    acid = {"name": "AS4", "chain": "H", "resSeq": 52, "possible_states": [0, 1, 2, 3, 4]}
    residues = {"10": {**acid, "insertionCode": "A"}, "9": acid, "200": {**acid, "chain": ""}, "100": {**acid, "chain": ""}}
    for pH in (3.0, 4.0, 5.0):
        states = [{key: int(k % 100 < 100 * hill(pH, pKa, 1.0)) for key, pKa in zip(residues, (3.6, 3.8, 4.2, 4.4))}
                  for k in range(1000)]
        _write(tmp_path / f"pH_{pH:g}.pro", [(k + 1, pH, own) for k, own in enumerate(states)], residues=residues)
    curves = TitrationCurves.fromLogs(str(tmp_path / "*.pro"))
    assert [site.label for site in curves.sites] == ["AS4 52 (index 200)", "AS4 52 (index 100)", "AS4 52 (H)", "AS4 52A (H)"]
    assert [round(site.pKa, 1) for site in curves.sites] == [4.2, 4.4, 3.8, 3.6]
    # A number stands for the residue in every chain that has none of its own.
    reference = {52: 4.0, ("H", 52): 3.0, ("H", "52A"): 2.0, "52A": 9.0}
    curves.writeJSON(str(tmp_path / "pka.json"), reference)
    written = json.loads((tmp_path / "pka.json").read_text())["sites"]
    assert [entry["pka_ref"] for entry in written] == [4.0, 4.0, 3.0, 2.0]
    assert [entry["insertionCode"] for entry in written] == ["", "", "", "A"]
    assert curves.compare({("H", 52): 3.0, ("L", 52): 1.0})["n"] == 1 and curves.compare({"52A": 3.6})["n"] == 1
    assert curves.compare({"52": 4.0})["n"] == curves.compare({52: 4.0})["n"] == 3        # a number that is a text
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


def test_command_line_prints_the_fractions_of_less_than_three_ph(tmp_path, capsys):
    # The log of the first run anybody makes. There is no pKa in it, but there is a fraction.
    log = tmp_path / "output.pro"
    _write(log, _acid([k % 2 for k in range(200)]))
    assert main([str(log), "--out-prefix", str(tmp_path / "out")]) == 0
    printed = capsys.readouterr().out
    rows = [line.split() for line in printed.splitlines()]
    assert ["AS4", "4", "(A)", "4", "0.500", "±0.004", "119", "equilibrated", "within", "error"] in rows
    assert ["CYS", "8", "(A)", "4", "1.000", "±0.000", "0", "UNDER-SAMPLED", "(0", "transitions)"] in rows
    assert "A pKa needs the fractions at three pH values or more." in printed and "Hill" not in printed
    points = [site["curve"][0] for site in json.loads((tmp_path / "out_pka.json").read_text())["sites"]]
    assert [point["verdict"] for point in points] == ["equilibrated within error", "UNDER-SAMPLED (0 transitions)"]
    # One record: a fraction without an error.
    _write(log, _acid([1]))
    assert main([str(log)]) == 0
    assert ["AS4", "4", "(A)", "4", "1.000", "0", "UNDER-SAMPLED", "(0", "transitions)"] in [
        line.split() for line in capsys.readouterr().out.splitlines()]
    # Three: the table of the pKa values.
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


def test_command_line_says_what_it_cannot_use(tmp_path, capsys):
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
                      ('{"A 52": 3.7}', "'A 52' is no residue number"), ('{"52AB": 3.7}', "'52AB'"), ('{"A:": 3.7}', "'A:'"),
                      ('{"3": [3.9]}', "'list'"), ("no JSON", "Expecting value")):
        reference.write_text(text)
        fails_with([log, "--reference", reference],
                   "reference.json: not a JSON object of pKa values by residue number", why)
    fails_with([log, "--reference", tmp_path / "none.json"], "none.json")
    fails_with([log, tmp_path / "pH_5.pro"], "No file matches")
    fails_with([tmp_path / "begun.pro"], "no record in ")
    fails_with([log, "--burnin", "40"], "burnin is the fraction")
    fails_with([log, "--forcefield", "none.xml"], "none.xml")
    (tmp_path / "README.md").write_text("# No force field")
    fails_with([log, "--forcefield", tmp_path / "README.md"], "README.md is not a force field: ")
    # A residue without a reference value is given as null; the table has no deviation for it.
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
    """Logs of one site whose first state in ``held`` it has as often as a site of this pKa holds its proton, and the other else."""
    generator, header = np.random.default_rng(5), dict(_HEADER, residues={"1": {"chain": "A", "resSeq": 1, **residue}})
    for pH in pHs:
        with CpHMDLogWriter.create(str(folder / f"{name}_{pH:g}.pro"), header, sync=False) as log:
            for step in range(800):
                log.append(step=step, time=0.0, pH=pH, states=[held[int(generator.random() > 1.0 / (1.0 + 10.0 ** (pH - pKa)))]])
    return str(folder / f"{name}_*.pro")


def test_a_log_that_says_its_protons_needs_no_force_field(tmp_path, capsys, recwarn):
    # A residue that Protonica has never heard of, whose states are not in the order of any that it has: the one with two protons is the last.
    residue = {"name": "XYZ", "possible_states": [0, 1, 2], "protonCounts": [1, 1, 2]}
    logs = _titratedLogs(tmp_path, residue, (2, 0), 7.5)
    site, = TitrationCurves.fromLogs(logs).sites
    assert abs(site.pKa - 7.5) < 0.1 and site.resname == "XYZ" and [point.fraction > 0.5 for point in site.points] == [True, True, False, False]
    assert main([logs]) == 0 and "XYZ 1 (A)" in capsys.readouterr().out and not recwarn.list
    # Whatever is said of a force field is for logs that do not say it.
    assert TitrationCurves.fromLogs(logs, forcefieldXML="none.xml").sites[0].pKa == site.pKa


def test_logs_from_before_the_protons_were_kept_go_with_newer_ones(tmp_path, recwarn):
    residue = {"name": "CYS", "possible_states": [0, 1]}
    _titratedLogs(tmp_path, residue, (0, 1), 7.5, pHs=(6.0, 7.0))
    logs = _titratedLogs(tmp_path, {**residue, "protonCounts": [1, 0]}, (0, 1), 7.5, pHs=(8.0, 9.0))
    site, = TitrationCurves.fromLogs(logs).sites
    assert len(site.points) == 4 and abs(site.pKa - 7.5) < 0.1 and not recwarn.list
    assert seriesByPH(logs)[0]["1"]["protonCounts"] == [1, 0]
    _titratedLogs(tmp_path, {**residue, "protonCounts": [2, 1]}, (0, 1), 7.5, pHs=(9.5,))
    with pytest.raises(ValueError, match="pH_9.5.pro titrates other residues than the other logs"):
        TitrationCurves.fromLogs(logs)


def test_states_in_a_file_of_their_own_are_read_with_the_files_before_it(tmp_path, capsys):
    # (For a log that does not say its protons.)
    template = re.search(r'<Residue name="CYS">.*?</Residue>', (DATA_DIR / "amber10-constph.xml").read_text(), re.S).group(0)
    own = tmp_path / "xyz.xml"
    own.write_text(f"<ForceField><Residues>{template.replace('CYS', 'XYZ')}</Residues></ForceField>")
    logs = _titratedLogs(tmp_path, {"name": "XYZ", "possible_states": [0, 1]}, (0, 1), 7.5)
    with pytest.raises(ValueError, match=r"xyz.xml is not a force field: KeyError .*A file that adds to another one is given behind it"):
        TitrationCurves.fromLogs(logs, forcefieldXML=str(own))
    assert abs(TitrationCurves.fromLogs(logs, forcefieldXML=["amber10-constph.xml", str(own)]).sites[0].pKa - 7.5) < 0.1
    assert main([logs, "--forcefield", "amber10-constph.xml", "--forcefield", str(own)]) == 0 and "XYZ 1 (A)" in capsys.readouterr().out


def test_from_logs_checks_the_logged_states_against_the_force_field(tmp_path):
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
# The box of a protein, which holds less water than those of the calibration
# ---------------------------------------------------------------------------

def _runsTooHigh(folder, offset, pHs=range(2, 13), records=600, say=True, name="pH", seed=3):
    """
    Runs at every pH that come out too high by ``offset`` (a number, or one for each pH and record): given the pH x, they show
    the two sites as they are at x less the offset. Their records say it, or do not.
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
        # The pH of a point is that of its run. What its fraction belongs to is lower.
        assert [p.pH for p in site.points] == [p.pH for p in plain.points] == curves.pHValues
        assert [p.correctedPH for p in site.points] == pytest.approx([pH - 1.13 for pH in curves.pHValues])
        assert [p.correctedPH for p in plain.points] == curves.pHValues
    curves.printTable()
    assert "Corrected for the box, in which a run at pH x shows the protein as it is at x - 1.13." in capsys.readouterr().out
    curves.printFractions()                                                      # (these are at the pH of the runs)
    printed = capsys.readouterr().out
    assert re.search(r"pH +corrected +fraction", printed) and re.search(r"AS4 4 \(A\) +2 +0\.87 +(0\.99|1\.00)", printed)
    assert "The pH is that of the runs, and a fraction belongs to the corrected one" in printed and "as it is at x - 1.13." in printed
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


def test_the_offset_is_that_of_the_records_that_are_kept_and_of_each_run(tmp_path, capsys):
    # The density settles in the burn-in (the first 40 %), and every run has a box of its own.
    files = _runsTooHigh(tmp_path, lambda pH, record: 2.5 if record < 200 else 1.3 - 0.05 * pH)
    curves = TitrationCurves.fromLogs(files)
    for site, pKa in zip(curves.sites, (4.0, 8.5)):
        assert [p.boxOffset for p in site.points] == pytest.approx([1.3 - 0.05 * pH for pH in range(2, 13)])
        assert site.pKa == pytest.approx(pKa, abs=0.15)
    assert curves.boxOffset == pytest.approx(0.95)
    curves.printTable()
    assert "as it is at x - 1.20 to x - 0.70." in capsys.readouterr().out


@pytest.mark.parametrize("offset, said", [(-0.2, "as it is at x + 0.20."), (lambda pH, record: 0.02 * (7 - pH), "as it is at x - 0.10 to x + 0.10.")])
def test_a_box_that_holds_more_water_than_those_of_the_calibration(tmp_path, capsys, offset, said):
    # As that of a small compound with much water around it. The mean of the second kind is nothing, and its runs are off all the same.
    files = _runsTooHigh(tmp_path, offset)
    curves = TitrationCurves.fromLogs(files)
    for printed in (curves.printTable, curves.printFractions):
        printed()
        assert said in capsys.readouterr().out
    assert curves.sites[0].points[-1].correctedPH == pytest.approx(12.2 if offset == -0.2 else 12.1)
    pytest.importorskip("matplotlib")
    assert curves._figure(None, "", 2).axes[0].get_xlabel() == "pH, corrected for the box"


def test_logs_that_say_nothing_of_their_box_are_not_corrected_and_said_to_be(tmp_path, capsys):
    files = _runsTooHigh(tmp_path, 1.13, say=False)
    curves = TitrationCurves.fromLogs(files)
    assert curves.boxOffset is None and [p.correctedPH for p in curves.sites[0].points] == curves.pHValues
    for printed in (curves.printTable, curves.printFractions):
        printed()
        said = capsys.readouterr().out
        assert "Not corrected for the box, of which these logs say nothing." in said and "It is 0 for the\n  hybrid engine." in said
    curves.writeJSON(str(tmp_path / "pka.json"))
    assert json.loads((tmp_path / "pka.json").read_text())["box_offset"] is None
    # A number is taken for all of them, on the command line as well.
    for given in (1.13, np.float32(1.13), np.array(1.13)):
        byHand = TitrationCurves.fromLogs(files, boxOffset=given)
        assert byHand.boxOffset == pytest.approx(1.13) and byHand.sites[0].pKa == pytest.approx(curves.sites[0].pKa - 1.13, abs=1e-4)
        byHand.writeJSON(str(tmp_path / "pka.json"))
        assert json.loads((tmp_path / "pka.json").read_text())["box_offset"] == pytest.approx(1.13)
    assert main([files, "--box-offset", "1.13"]) == 0
    assert "as it is at x - 1.13." in capsys.readouterr().out
    for wrong in (math.nan, math.inf):
        with pytest.raises(ValueError, match="boxOffset is a number of pH units"):
            TitrationCurves.fromLogs(files, boxOffset=wrong)


def test_a_run_of_the_hybrid_engine_has_nothing_to_correct(tmp_path, capsys):
    curves = TitrationCurves.fromLogs(_runsTooHigh(tmp_path, 0.0))
    assert curves.boxOffset == 0.0
    for printed in (curves.printTable, curves.printFractions):
        printed()
        said = capsys.readouterr().out
        assert "box" not in said and "corrected" not in said


def test_records_that_say_their_offset_are_not_mixed_with_others(tmp_path):
    files = _runsTooHigh(tmp_path, 1.1, pHs=range(2, 8), records=50)
    _runsTooHigh(tmp_path, 1.1, pHs=range(8, 10), records=50, say=False)
    with pytest.raises(ValueError, match="Some of these records say by how much .*0 for no correction, and for runs with the hybrid"):
        TitrationCurves.fromLogs(files)
    assert TitrationCurves.fromLogs(files, boxOffset=1.1).boxOffset == pytest.approx(1.1)


@pytest.mark.parametrize("settings", [{}, {"boxOffset": 1.1}, {"boxOffset": 0.0}])
def test_logs_without_a_known_site_have_no_box_to_speak_of(tmp_path, capsys, settings):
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
def test_replicates_in_boxes_of_another_size_are_no_replicates(tmp_path, recwarn, other, said):
    _runsTooHigh(tmp_path, 1.1, pHs=range(2, 8), records=100)
    files = _runsTooHigh(tmp_path, lambda pH, record: other(pH), pHs=range(2, 8), records=100, name="again", seed=4)
    curves = TitrationCurves.fromLogs(files)
    assert curves.boxOffset == pytest.approx(np.mean([(1.1 + other(pH)) / 2 for pH in range(2, 8)]))
    assert [str(warning.message).split(": they")[0] for warning in recwarn.list if "in boxes" in str(warning.message)] == \
        [f"The runs at pH 4{more} were made in boxes whose offsets are 0.70 to 1.10" for more in said]


@pytest.mark.parametrize("replicas, records, offsets, said", [(4, 400, (0.5, 0.5), 0), (40, 8, (0.5, 0.5), 0), (4, 400, (0.5, 0.8), 1)])
def test_the_replicas_of_an_exchange_have_boxes_of_one_size(tmp_path, recwarn, replicas, records, offsets, said):
    # The volume of a small box fluctuates by 0.11 pH units from record to record. A replica that was at a pH for a single record
    # has a mean there that is far from that of another, and their boxes are of one size all the same. In the last case they are not.
    rng = np.random.default_rng(1)
    for replica in range(replicas):
        with CpHMDLogWriter.create(str(tmp_path / f"replica_{replica}.pro"), _HEADER, sync=False) as log:
            for record in range(records):
                pH = 4.0 + (replica if record % 100 else replica + 1 + record // 100) % 4
                own = offsets[replica % 2] + 0.11 * rng.standard_normal()
                log.append(step=250 * (record + 1), time=0.0, pH=pH, states=_draw(rng, pH - own), boxOffset=own)
    curves = TitrationCurves.fromLogs(str(tmp_path / "*.pro"), burnin=0.0)
    assert curves.boxOffset == pytest.approx(np.mean(offsets), abs=0.03)
    assert len([warning for warning in recwarn.list if "in boxes" in str(warning.message)]) == said


def test_the_notes_name_a_run_by_its_ph_and_a_pka_by_the_corrected_one():
    def curve(*points):
        site = SiteCurve("3", "AS4", 52, "A", [
            CurvePoint(pH, fraction, 0.01, transitions, 1000, f"UNDER-SAMPLED ({transitions} transitions)" if transitions < 30
                       else "equilibrated within error", boxOffset=1.1) for pH, fraction, transitions in points])
        return TitrationCurves([site], [point[0] for point in points], len(points), 0.4, 1.1)
    assert curve((3.0, 0.95, 40), (4.0, 0.7, 12), (5.0, 0.2, 40), (6.0, 0.05, 40)).sites[0].note == "under-sampled at pH 4"
    steep = curve((3.0, 1.0, 40), (3.6, 1.0, 40), (4.4, 0.0, 40), (5.0, 0.0, 40))
    assert steep.sites[0].note == "all or nothing at every pH: the pKa is between 2.5 and 3.3"
    pytest.importorskip("matplotlib")
    assert steep._figure(None, "", 1).axes[0].get_title(loc="right").endswith(" 2.5 to 3.3")

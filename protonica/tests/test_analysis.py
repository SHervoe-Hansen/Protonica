"""
Tests for protonica.analysis: titration curves and pKa from protonation logs.

Synthetic logs are written through the ordinary CpHMDLogWriter, with protonation states drawn from
a known Henderson-Hasselbalch curve, so the analysis must recover the pKa it was given -- from one
log per pH, and from replica-exchange logs whose records switch pH from sweep to sweep.
"""
import json
import math
import warnings

import numpy as np
import pytest

from protonica.analysis import (TitrationCurves, blockAverage, fitHill, hill, main,
                                protonatedFlags, seriesByPH)
from protonica.io import FRAME_LOG_FORMAT, CpHMDLogWriter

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
    assert blockAverage([1] * 100)["verdict"].startswith("UNDER-SAMPLED")
    assert math.isnan(blockAverage([])["f"])
    single = blockAverage([1], burnin=0.0)                 # one sweep: a fraction, no error bar
    assert single["f"] == 1.0 and math.isnan(single["sem"])


def test_hill_fit_recovers_an_exact_curve():
    pH = np.arange(0.0, 9.0)
    pka, sd, n, note = fitHill(pH, hill(pH, 4.3, 0.8), [0.01] * len(pH))
    assert pka == pytest.approx(4.3, abs=1e-3) and n == pytest.approx(0.8, abs=1e-3)
    assert note == ""
    assert fitHill([1.0, 2.0], [0.9, 0.1], [0.01, 0.01])[3] == "too few pH points"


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

    # Frame logs on their own are analysed like any log: the states of the saved frames. A record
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


@pytest.mark.parametrize("burnin", [1.0, 40, -0.1, float("nan")])
def test_a_burn_in_is_a_fraction(tmp_path, burnin):
    _write(tmp_path / "pH_4.pro", [(k, 4.0, {"3": k % 2, "7": 0}) for k in range(20)])
    with pytest.raises(ValueError, match=f"burnin is the fraction .* not {burnin:g}"):
        TitrationCurves.fromLogs(str(tmp_path / "pH_4.pro"), burnin=burnin)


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
                      ('{"3": [3.9]}', "'list'"), ("no JSON", "Expecting value")):
        reference.write_text(text)
        fails_with([log, "--reference", reference],
                   "reference.json: not a JSON object of pKa values by residue number", why)
    fails_with([log, "--reference", tmp_path / "none.json"], "none.json")
    fails_with([log, tmp_path / "pH_5.pro"], "No file matches")
    fails_with([tmp_path / "begun.pro"], "no record in ")
    fails_with([log, "--burnin", "40"], "burnin is the fraction")
    fails_with([log, "--forcefield", "none.xml"], "none.xml")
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

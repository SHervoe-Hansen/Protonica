"""
Tests for protonica.demux: sorting the output of a pH replica-exchange run by pH.

The frames of an XTC file are located from their headers alone, which is checked against files
OpenMM wrote and reads back. The matching of records across replicas is checked on small logs
written by hand, in which the state of the one site names the replica a record came from, so every
sorted file can be traced. These include what a killed run leaves behind: replicas with different
numbers of records, frames without a record and records without a frame. Finally three replicas of
a real constant-pH simulation exchange their pH and are sorted through the command line, and the
result is checked against the exchange log, which records the same history independently.
"""
import math
import os
import struct
import threading

import numpy as np
import pytest
from openmm import Vec3, app, unit
from openmm.app.internal import xtc_utils

from protonica import demux
from protonica.cphsimulation import CpHSimulation
from protonica.demux import (demuxLogs, demuxXTC, frameLogPath, indexXTC, main, pHLabels,
                             planDemux)
from protonica.hybrid import HybridGBEngine
from protonica.integrator import createCpHMDIntegrator
from protonica.io import FRAME_LOG_FORMAT, PROTONATION_LOG_FORMAT, CpHMDLogWriter, loadLog
from protonica.referenceenergies import ReferenceEnergies
from protonica.replica_exchange import PHReplicaExchange, loadExchangeLog
from protonica.reporters import FrameLogReporter, ProtonationReporter
from protonica.tests.test_hybrid import _vacuum_compound
from protonica.tests.test_replica_exchange import REFERENCE, _run_as_ranks

_HEADER = {
    "format": PROTONATION_LOG_FORMAT, "system_name": "synthetic", "temperature_K": 298.15,
    "ionic_strength_M": 0.0,
    "residues": {"3": {"name": "AS4", "chain": "A", "resSeq": 4, "possible_states": [0, 1, 2, 3, 4]}},
}
_LADDER = [2.0, 3.0, 4.5]
# The ladder positions of replicas 0, 1 and 2 at six consecutive steps.
_SCHEDULE = [[0, 1, 2], [1, 0, 2], [1, 2, 0], [2, 1, 0], [2, 0, 1], [0, 2, 1]]
_STEPS = [10, 20, 30, 40, 50, 60]
# And so the replica found at each pH: the state every record of the sorted logs must hold.
_REPLICA_AT = np.argsort(_SCHEDULE, axis=1)


def _log(path, records, replica=0, **header):
    """Write a log from (step, pH) pairs. The state of its one site is ``replica``."""
    with CpHMDLogWriter.create(str(path), {**_HEADER, **header}, overwrite=True, sync=False) as log:
        for step, pH in records:
            log.append(step=step, time=0.002 * step, pH=pH, states={"3": replica})
    return str(path)


def _records(replica, steps=_STEPS):
    return [(step, _LADDER[row[replica]]) for step, row in zip(steps, _SCHEDULE)]


def _replica_logs(folder, suffix=".pro", steps=_STEPS, **header):
    return [_log(folder / f"replica_{r}{suffix}", _records(r, steps), r, **header) for r in range(3)]


def _topology(natoms):
    topology = app.Topology()
    chain = topology.addChain()
    for _ in range(natoms):
        topology.addAtom("Ar", app.Element.getBySymbol("Ar"), topology.addResidue("AR", chain))
    return topology


def _xtc(path, natoms, frames, seed=0):
    """Write random coordinates through OpenMM, which numbers the frames 0, 5, 10, ..."""
    rng = np.random.default_rng(seed)
    if os.path.exists(path):                             # XTCFile does not replace a file
        os.remove(path)
    out = app.XTCFile(str(path), _topology(natoms), 0.002 * unit.picosecond, interval=5)
    for _ in range(frames):
        out.writeModel(3.0 * rng.random((natoms, 3)) * unit.nanometer,
                       unitCellDimensions=Vec3(3, 3, 3) * unit.nanometer)
    return str(path)


def _read(path):
    """Coordinates (frames, atoms, 3), steps and times of an XTC file, as OpenMM reads them."""
    coordinates, _, times, steps = xtc_utils.read_xtc(str(path).encode())
    return np.moveaxis(coordinates, 2, 0), steps, times


def _replica_trajectories(folder, natoms=12, frames=6, steps=_STEPS):
    """Three replicas' trajectories with the frame logs of ``_SCHEDULE`` beside them."""
    paths = [_xtc(folder / f"replica_{r}.xtc", natoms, frames, seed=r) for r in range(3)]
    _replica_logs(folder, ".frames.pro", steps, format=FRAME_LOG_FORMAT)
    return paths


# ---------------------------------------------------------------------------
# XTC frames as bytes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("natoms", [1, 9, 10, 40])       # up to nine atoms are stored uncompressed
def test_frames_are_found_where_openmm_wrote_them(tmp_path, natoms):
    path = _xtc(tmp_path / "run.xtc", natoms, 7)
    index = indexXTC(path)
    size = os.path.getsize(path)
    assert len(index) == xtc_utils.get_xtc_nframes(path.encode()) == 7
    assert index.natoms == xtc_utils.get_xtc_natoms(path.encode()) == natoms
    assert index.offsets[0] == 0 and index.trailing == 0 and index.end == size
    assert np.array_equal(index.offsets[1:], np.cumsum(index.sizes)[:-1])
    data = open(path, "rb").read()
    steps = [struct.unpack(">i", data[offset + 8:offset + 12])[0] for offset in index.offsets]
    assert steps == _read(path)[1].tolist() == [0, 5, 10, 15, 20, 25, 30]


def test_a_frame_cut_short_is_not_counted(tmp_path):
    path = _xtc(tmp_path / "run.xtc", 40, 5)
    whole = indexXTC(path)
    with open(path, "r+b") as handle:                    # killed within the coordinates of frame 4
        handle.truncate(whole.end - 7)
    index = indexXTC(path)
    assert len(index) == 4 and index.trailing == whole.sizes[4] - 7 and index.end == whole.offsets[4]
    with open(path, "r+b") as handle:                    # and within the header of frame 3
        handle.truncate(whole.offsets[3] + 20)
    index = indexXTC(path)
    assert len(index) == 3 and index.trailing == 20 and index.end == whole.offsets[3]
    with open(path, "r+b") as handle:                    # and before the length of the coordinates
        handle.truncate(whole.offsets[2] + 70)
    index = indexXTC(path)
    assert len(index) == 2 and index.trailing == 70 and index.end == whole.offsets[2]

    empty = tmp_path / "empty.xtc"
    empty.write_bytes(b"")
    index = indexXTC(str(empty))
    assert len(index) == 0 and index.natoms == 0 and index.end == 0 and index.trailing == 0


def test_only_xtc_files_of_one_system_are_indexed(tmp_path):
    other = tmp_path / "other.xtc"
    other.write_bytes(os.urandom(200))
    with pytest.raises(ValueError, match="not an XTC file"):
        indexXTC(str(other))
    other.write_bytes(struct.pack(">ii", 2023, 5) + bytes(100))
    with pytest.raises(ValueError, match="very large systems"):
        indexXTC(str(other))
    a, b = _xtc(tmp_path / "a.xtc", 12, 2), _xtc(tmp_path / "b.xtc", 13, 2)
    other.write_bytes(open(a, "rb").read() + open(b, "rb").read())
    with pytest.raises(ValueError, match="frame 2 has 13 atoms, the ones before it 12"):
        indexXTC(str(other))


# ---------------------------------------------------------------------------
# Which record belongs to which pH
# ---------------------------------------------------------------------------

def test_records_are_matched_by_step_and_placed_on_the_ladder(tmp_path):
    logs = _replica_logs(tmp_path)
    plan = planDemux(logs)
    assert len(plan) == 6 and plan.logs == logs and plan.numRecords == [6, 6, 6] and plan.notes == []
    assert plan.ladder.tolist() == _LADDER and plan.steps.tolist() == _STEPS
    assert plan.times == pytest.approx([0.002 * step for step in _STEPS])
    assert plan.pHIndex.tolist() == _SCHEDULE
    assert plan.records.tolist() == [[t, t, t] for t in range(6)]
    assert np.array_equal(plan.replicaAt, _REPLICA_AT)
    replica, record = plan.source(2)                     # pH 4.5: where each of its frames comes from
    assert replica.tolist() == [2, 2, 1, 0, 0, 1] and record.tolist() == [0, 1, 2, 3, 4, 5]
    # The order the logs are given in is the order of the replicas, whatever their names.
    assert planDemux(logs[::-1]).pHIndex.tolist() == [row[::-1] for row in _SCHEDULE]


def test_replicas_that_stopped_at_different_steps_are_cut_to_what_all_have(tmp_path):
    logs = _replica_logs(tmp_path)
    _log(logs[2], _records(2)[:4], 2)                    # replica 2 was killed two records early
    plan = planDemux(logs)
    assert plan.steps.tolist() == _STEPS[:4] and plan.pHIndex.tolist() == _SCHEDULE[:4]
    assert plan.numRecords == [6, 6, 4]
    assert plan.notes == [f"replica_{r}.pro: last 2 records left out, which not every replica has"
                          for r in (0, 1)]

    # A record missing from the middle: the others no longer line up one by one, but by step.
    _log(logs[2], _records(2), 2)
    _log(logs[1], _records(1)[:2] + _records(1)[3:], 1)
    plan = planDemux(logs)
    assert plan.steps.tolist() == [10, 20, 40, 50, 60]
    assert plan.records.tolist() == [[0, 0, 0], [1, 1, 1], [3, 2, 3], [4, 3, 4], [5, 4, 5]]
    assert plan.pHIndex.tolist() == [_SCHEDULE[t] for t in (0, 1, 3, 4, 5)]
    assert plan.notes == [f"replica_{r}.pro: 1 record left out, at steps not every replica has"
                          for r in (0, 2)]

    _log(logs[1], [(step + 5, pH) for step, pH in _records(1)], 1)
    with pytest.raises(ValueError, match="no step in common"):
        planDemux(logs)
    with pytest.raises(ValueError, match=r"replica_1.pro \(0 records\)"):
        planDemux([logs[0], _log(logs[1], [], 1), logs[2]])


def test_a_restarted_step_counter_is_matched_record_by_record(tmp_path):
    steps = [10, 20, 30, 10, 20, 30]                     # continued with the counter starting over
    logs = _replica_logs(tmp_path, steps=steps)
    plan = planDemux(logs)
    assert plan.steps.tolist() == steps and plan.pHIndex.tolist() == _SCHEDULE
    # With a record missing as well, neither the count nor the step says which belongs to which.
    _log(logs[1], _records(1, steps)[:2] + _records(1, steps)[3:], 1)
    with pytest.raises(ValueError, match="steps of replica_0.pro do not increase throughout"):
        planDemux(logs)


def test_every_ph_must_occur_once_at_every_step(tmp_path):
    logs = _replica_logs(tmp_path)
    with pytest.raises(ValueError, match="At step 30 the 2 replicas are at pH 3, 4.5, not once at "
                                         "each of 2, 3 as at step 10"):
        planDemux(logs[:2])                             # a replica is missing
    with pytest.raises(ValueError, match="At step 10 the 4 replicas are at pH 2, 3, 4.5, 2, which "
                                         "is not each pH once"):
        planDemux(logs + logs[:1])                      # one is given twice
    stray = _log(tmp_path / "stray.pro", [(step, 7.0) for step in _STEPS])
    with pytest.raises(ValueError, match="At step 20 .* not once at each of 2, 4.5, 7") as error:
        planDemux([logs[0], stray, logs[2]])            # a log of another run
    assert "PHReplicaExchange" not in str(error.value)

    # Records from before the replicas were given their pH are a mistake of their own.
    early = [_log(tmp_path / f"early_{r}.pro", [(5, 7.0)] + _records(r)) for r in range(3)]
    with pytest.raises(ValueError, match="At step 5 the 3 replicas are at pH 7, 7, 7, which is not "
                                         "each pH once.*before PHReplicaExchange placed the replicas"):
        planDemux(early)
    with pytest.raises(ValueError, match="No logs"):
        planDemux([])


def test_frames_marked_unknown_and_records_without_a_frame_are_left_out(tmp_path):
    logs = _replica_logs(tmp_path, ".frames.pro", format=FRAME_LOG_FORMAT)
    with CpHMDLogWriter.create(logs[1], {**_HEADER, "format": FRAME_LOG_FORMAT}, overwrite=True,
                               sync=False) as log:
        for t, (step, pH) in enumerate(_records(1)):
            if t == 2:                                   # what FrameLogReporter writes for a frame
                log.append(step=-1, time=math.nan, pH=math.nan, states={"3": 0})   # without record
            else:
                log.append(step=step, time=0.002 * step, pH=pH, states={"3": 1})
    plan = planDemux(logs)
    assert plan.steps.tolist() == [10, 20, 40, 50, 60]
    assert plan.records.tolist() == [[t, t, t] for t in (0, 1, 3, 4, 5)]
    assert plan.notes == ["1 record marked as unknown left out"]

    # A trajectory holding four frames only: records 4 and 5 of that log describe nothing.
    plan = planDemux(logs, limits=[6, 6, 4])
    assert plan.steps.tolist() == [10, 20, 40] and plan.numRecords == [6, 6, 6]
    assert len(plan.notes) == 3 and "replica_0.frames.pro: last 2 records left out" in plan.notes[1]
    with pytest.raises(ValueError, match="2 limits for 3 logs"):
        planDemux(logs, limits=[6, 6])


# ---------------------------------------------------------------------------
# One file per pH
# ---------------------------------------------------------------------------

def test_ph_values_are_spelled_exactly_in_file_names():
    assert pHLabels([-1.0, 0.0, 2.5]) == ["-1.0", "0.0", "2.5"]
    assert pHLabels([2, 3, 12]) == ["2.0", "3.0", "12.0"]
    assert pHLabels([2.25, 2.5]) == ["2.25", "2.50"]
    assert pHLabels([-0.0, 0.125]) == ["0.000", "0.125"]
    assert pHLabels([1 / 3]) == [repr(1 / 3)]
    assert frameLogPath("runs/replica_03.xtc") == "runs/replica_03.frames.pro"
    assert frameLogPath("replica.3.xtc", ".log") == "replica.3.log"


def test_protonation_logs_are_sorted_into_one_log_per_ph(tmp_path):
    logs = _replica_logs(tmp_path, system_name="HEWL")
    prefix = str(tmp_path / "sorted" / "pH_")
    os.mkdir(tmp_path / "sorted")
    plan, outputs = demuxLogs(logs, prefix)
    assert outputs == [f"{prefix}{label}.pro" for label in ("2.0", "3.0", "4.5")]
    for k, path in enumerate(outputs):
        log = loadLog(path)
        assert [r["pH"] for r in log["records"]] == [_LADDER[k]] * 6
        assert [r["step"] for r in log["records"]] == _STEPS
        assert [r["states"]["3"] for r in log["records"]] == _REPLICA_AT[:, k].tolist()
        assert [r["time"] for r in log["records"]] == pytest.approx([0.002 * s for s in _STEPS])
        assert log["format"] == PROTONATION_LOG_FORMAT and log["system_name"] == "HEWL"
        assert log["residues"] == _HEADER["residues"]

    with pytest.raises(FileExistsError, match="already exist"):
        demuxLogs(logs, prefix)
    assert demuxLogs(logs, prefix, overwrite=True)[1] == outputs
    # Sorted logs are sorted already; sorting them again would write the files being read.
    with pytest.raises(ValueError, match="would be both read and written"):
        demuxLogs(outputs, prefix, overwrite=True)
    assert len(loadLog(outputs[0])["records"]) == 6


def test_a_file_that_was_not_there_when_they_were_looked_for_is_not_replaced(tmp_path, monkeypatch):
    # Whether a file is in the way is asked before anything is read. One that has come since is kept.
    logs, prefix = _replica_logs(tmp_path), str(tmp_path / "pH_")
    look = demux._check_outputs

    def looked(outputs, inputs, overwrite):
        look(outputs, inputs, overwrite)
        _log(tmp_path / "pH_3.0.pro", [(1, 7.0)], system_name="another's")

    monkeypatch.setattr(demux, "_check_outputs", looked)
    with pytest.raises(FileExistsError):
        demuxLogs(logs, prefix)
    assert loadLog(str(tmp_path / "pH_3.0.pro"))["system_name"] == "another's"
    # ... for the frame logs of trajectories as well
    trajectories = _replica_trajectories(tmp_path)

    def lookedAgain(outputs, inputs, overwrite):
        look(outputs, inputs, overwrite)
        _log(tmp_path / "of_3.0.frames.pro", [(1, 7.0)], system_name="another's")

    monkeypatch.setattr(demux, "_check_outputs", lookedAgain)
    with pytest.raises(FileExistsError):
        demuxXTC(trajectories, str(tmp_path / "of_"))
    assert loadLog(str(tmp_path / "of_3.0.frames.pro"))["system_name"] == "another's"


def test_logs_of_different_systems_are_not_sorted_together(tmp_path):
    logs = _replica_logs(tmp_path)
    prefix = str(tmp_path / "pH_")
    _log(logs[1], _records(1), 1, temperature_K=310.0)
    with pytest.raises(ValueError, match="replica_1.pro was run at another temperature than replica_0"):
        demuxLogs(logs, prefix)
    _log(logs[1], _records(1), 1, format=FRAME_LOG_FORMAT)
    with pytest.raises(ValueError, match="is another kind of log"):
        demuxLogs(logs, prefix)
    residues = {"5": dict(_HEADER["residues"]["3"])}
    with CpHMDLogWriter.create(logs[1], {**_HEADER, "residues": residues}, overwrite=True,
                               sync=False) as log:
        for step, pH in _records(1):
            log.append(step=step, time=0.002 * step, pH=pH, states={"5": 1})
    with pytest.raises(ValueError, match="titrates other residues"):
        demuxLogs(logs, prefix)
    assert not [name for name in os.listdir(tmp_path) if name.startswith("pH_")]


def test_trajectories_are_sorted_frame_by_frame_as_the_bytes_they_are(tmp_path):
    steps = [500 * (t + 1) for t in range(6)]            # the simulation's, not the frame count's
    trajectories = _replica_trajectories(tmp_path, steps=steps)
    sources = [_read(path)[0] for path in trajectories]
    indexes = [indexXTC(path) for path in trajectories]
    raw = [open(path, "rb").read() for path in trajectories]

    plan, outputs = demuxXTC(trajectories, str(tmp_path / "pH_"))
    assert outputs == [str(tmp_path / f"pH_{label}.xtc") for label in ("2.0", "3.0", "4.5")]
    assert plan.pHIndex.tolist() == _SCHEDULE and plan.notes == []
    for k, path in enumerate(outputs):
        coordinates, header_steps, header_times = _read(path)
        index, data = indexXTC(path), open(path, "rb").read()
        assert len(index) == 6 and index.trailing == 0
        # The frame header carries the step and time the frame was sampled at ...
        assert header_steps.tolist() == steps
        assert header_times == pytest.approx([0.002 * step for step in steps], rel=1e-6)
        for t, r in enumerate(_REPLICA_AT[:, k]):
            # ... and everything else is the frame as its replica wrote it.
            source = raw[r][indexes[r].offsets[t]:indexes[r].offsets[t] + indexes[r].sizes[t]]
            frame = data[index.offsets[t]:index.offsets[t] + index.sizes[t]]
            assert frame[:8] == source[:8] and frame[16:] == source[16:]
            assert np.array_equal(coordinates[t], sources[r][t])
        # Its frame log names, frame by frame, the pH, the step and the states (here the replica).
        log = loadLog(frameLogPath(path))
        assert log["format"] == FRAME_LOG_FORMAT
        assert [r["pH"] for r in log["records"]] == [_LADDER[k]] * 6
        assert [r["step"] for r in log["records"]] == steps
        assert [r["states"]["3"] for r in log["records"]] == _REPLICA_AT[:, k].tolist()

    with pytest.raises(FileExistsError):
        demuxXTC(trajectories, str(tmp_path / "pH_"))
    demuxXTC(trajectories, str(tmp_path / "pH_"), overwrite=True)
    assert np.array_equal(_read(outputs[0])[0][0], sources[0][0])


def test_a_run_killed_while_writing_is_sorted_up_to_what_is_whole(tmp_path):
    trajectories = _replica_trajectories(tmp_path)
    with open(trajectories[2], "r+b") as handle:         # replica 2 died within its last frame,
        handle.truncate(os.path.getsize(trajectories[2]) - 5)
    _log(tmp_path / "replica_0.frames.pro", _records(0)[:5], 0, format=FRAME_LOG_FORMAT)
    # and replica 0 between its last frame and that frame's record.
    plan, outputs = demuxXTC(trajectories, str(tmp_path / "pH_"))
    assert plan.steps.tolist() == _STEPS[:5]
    assert all(len(indexXTC(path)) == 5 for path in outputs)
    assert all(len(loadLog(frameLogPath(path))["records"]) == 5 for path in outputs)
    notes = " | ".join(plan.notes)
    assert "replica_0.xtc: 6 frames but 5 records in its frame log; the first 5 are paired" in notes
    assert "replica_2.xtc: a half-written frame at its end left out" in notes
    assert "replica_2.xtc: 5 frames but 6 records in its frame log" in notes
    assert "replica_1.frames.pro: last 1 record left out, which not every replica has" in notes


def test_a_trajectory_is_only_sorted_by_a_frame_log_of_its_own(tmp_path):
    trajectories = _replica_trajectories(tmp_path)
    prefix = str(tmp_path / "pH_")
    os.rename(tmp_path / "replica_1.frames.pro", tmp_path / "kept.pro")
    with pytest.raises(FileNotFoundError, match="replica_1.xtc has no frame log"):
        demuxXTC(trajectories, prefix)
    # A protonation log is no substitute: nothing ties its records to the frames.
    _log(tmp_path / "replica_1.frames.pro", _records(1), 1)
    with pytest.raises(ValueError, match="is not a frame log"):
        demuxXTC(trajectories, prefix)
    os.replace(tmp_path / "kept.pro", tmp_path / "replica_1.frames.pro")
    _xtc(trajectories[1], 13, 6)
    with pytest.raises(ValueError, match="13 atoms per frame"):
        demuxXTC(trajectories, prefix)
    assert not [name for name in os.listdir(tmp_path) if name.startswith("pH_")]


def test_steps_beyond_the_frame_header_are_replaced_by_a_count(tmp_path):
    steps = [2**31 + 10 * t for t in range(6)]
    trajectories = _replica_trajectories(tmp_path, steps=steps)
    plan, outputs = demuxXTC(trajectories, str(tmp_path / "pH_"))
    assert any("numbered from 0" in note for note in plan.notes)
    for path in outputs:
        assert _read(path)[1].tolist() == [0, 1, 2, 3, 4, 5]
        assert [r["step"] for r in loadLog(frameLogPath(path))["records"]] == steps


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

def test_command_line_sorts_trajectories_and_logs_in_one_call(tmp_path, capsys):
    _replica_trajectories(tmp_path)
    _replica_logs(tmp_path)
    prefix = str(tmp_path / "pH_")
    # "replica_*.pro" matches the frame logs too; they go with their trajectories.
    files = [str(tmp_path / "replica_*.xtc"), str(tmp_path / "replica_*.pro")]
    assert main(files + ["--out-prefix", prefix]) == 0
    printed = capsys.readouterr()
    assert "3 replicas · pH 2.0, 3.0, 4.5 · 6 frames per pH" in printed.out
    assert "3 replicas · pH 2.0, 3.0, 4.5 · 6 records per pH" in printed.out
    assert "each with its .frames.pro" in printed.out and printed.err == ""
    written = sorted(name for name in os.listdir(tmp_path) if name.startswith("pH_"))
    assert written == sorted(f"pH_{label}{end}" for label in ("2.0", "3.0", "4.5")
                             for end in (".xtc", ".frames.pro", ".pro"))
    assert loadLog(prefix + "3.0.pro")["format"] == PROTONATION_LOG_FORMAT
    assert loadLog(prefix + "3.0.frames.pro")["format"] == FRAME_LOG_FORMAT

    assert main(files + ["--out-prefix", prefix]) == 1           # nothing is replaced unasked
    assert "already exist" in capsys.readouterr().err
    assert main(files + ["--out-prefix", prefix, "--overwrite"]) == 0
    capsys.readouterr()

    # Frame logs alone are sorted like any log, and keep their name.
    alone = str(tmp_path / "alone_")
    assert main([str(tmp_path / "replica_*.frames.pro"), "--out-prefix", alone]) == 0
    assert "6 frame records per pH" in capsys.readouterr().out
    assert loadLog(alone + "4.5.frames.pro")["format"] == FRAME_LOG_FORMAT


def test_command_line_says_what_it_cannot_sort(tmp_path, capsys):
    trajectories = _replica_trajectories(tmp_path)
    prefix = ["--out-prefix", str(tmp_path / "pH_")]

    def fails_with(files, message):
        assert main(files + prefix) == 1
        printed = capsys.readouterr()
        assert printed.err.startswith("error: ") and message in printed.err and printed.out == ""

    fails_with([str(tmp_path / "nothing_*.xtc")], "No file matches")
    dcd = tmp_path / "replica_0.dcd"
    dcd.write_bytes(b"")
    fails_with([str(dcd)], "only XTC trajectories (.xtc) and protonation or frame logs (.pro)")
    # Two trajectories with the frame log of the third: neither a set of pairs nor of logs.
    fails_with(trajectories[:2] + [str(tmp_path / "replica_2.frames.pro")],
               "frame logs without their trajectory")
    fails_with(trajectories[:2], "Give the logs of all replicas of one run")
    assert not [name for name in os.listdir(tmp_path) if name.startswith("pH_")]

    # What was left out is said on the way: here a frame the run did not finish writing.
    with open(trajectories[0], "r+b") as handle:
        handle.truncate(os.path.getsize(trajectories[0]) - 5)
    assert main([str(tmp_path / "replica_*.xtc")] + prefix) == 0
    printed = capsys.readouterr()
    assert "note: replica_0.xtc: a half-written frame at its end left out" in printed.err
    assert "5 frames per pH" in printed.out


def test_frame_logs_may_be_named_otherwise(tmp_path, capsys):
    trajectories = _replica_trajectories(tmp_path)
    for r in range(3):
        os.rename(tmp_path / f"replica_{r}.frames.pro", tmp_path / f"replica_{r}.flog")
    prefix = ["--out-prefix", str(tmp_path / "pH_")]
    assert main(trajectories + prefix) == 1
    assert "replica_0.xtc has no frame log" in capsys.readouterr().err
    assert main(trajectories + prefix + ["--frame-log-suffix", ".flog"]) == 0
    assert "each with its .flog" in capsys.readouterr().out
    written = sorted(name for name in os.listdir(tmp_path) if name.startswith("pH_"))
    assert written == sorted(f"pH_{label}{end}" for label in ("2.0", "3.0", "4.5")
                             for end in (".xtc", ".flog"))
    # The functions take path-like objects as well as strings.
    plan, outputs = demuxXTC([tmp_path / f"replica_{r}.xtc" for r in range(3)],
                              str(tmp_path / "again_"), frameLogSuffix=".flog")
    assert outputs == [str(tmp_path / f"again_{label}.xtc") for label in ("2.0", "3.0", "4.5")]
    assert plan.pHIndex.tolist() == _SCHEDULE


# ---------------------------------------------------------------------------
# A real run
# ---------------------------------------------------------------------------

def _as4_replica():
    """One aspartate in vacuum on the hybrid engine, ready to run."""
    table = ReferenceEnergies({"AS4": -141.0})
    system, topology, positions, sites = _vacuum_compound("AS4")
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        engine=HybridGBEngine(relaxationSteps=2), referenceEnergies=table,
                        titrationInterval=2)
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(sim.temperature)
    return sim


def test_a_replica_exchange_run_is_sorted_by_ph(tmp_path, capsys):
    ladder = [2.0, 3.0, 4.0]

    def body(comm):
        sim = _as4_replica()
        remd = PHReplicaExchange(sim, ladder, comm=comm, seed=99,
                                 exchangeLog=str(tmp_path / "exchange.log"))
        reporter = FrameLogReporter(app.XTCReporter(str(tmp_path / f"replica_{comm.rank}.xtc"), 2),
                                    str(tmp_path / f"replica_{comm.rank}.frames.pro"))
        states = ProtonationReporter(tmp_path / f"replica_{comm.rank}.pro", 2, sync=False)
        sim.reporters.extend([reporter, states])
        remd.run(40)                                     # a frame, a record, a sweep and a swap every 2 steps
        states.close()
        reporter.close()
        remd.close()

    errors = _run_as_ranks(len(ladder), body)[1]
    assert not errors, errors
    exchanges = loadExchangeLog(str(tmp_path / "exchange.log"))
    assert exchanges.attempts()[1].sum() > 0             # or there would be nothing to sort

    files = [str(tmp_path / "replica_*.xtc"), str(tmp_path / "replica_*.pro")]
    assert main(files + ["--out-prefix", str(tmp_path / "pH_")]) == 0
    assert "3 replicas · pH 2.0, 3.0, 4.0 · 20 frames per pH" in capsys.readouterr().out

    steps = [2 * (t + 1) for t in range(20)]
    replicas = [_read(tmp_path / f"replica_{r}.xtc")[0] for r in range(3)]
    sweeps = [loadLog(str(tmp_path / f"replica_{r}.pro"))["records"] for r in range(3)]
    # The exchange log tells, independently of the frame logs, which replica held each pH at a step.
    held_by = np.argsort(exchanges.indexAt(steps), axis=1)
    for k, label in enumerate(("2.0", "3.0", "4.0")):
        coordinates, header_steps, header_times = _read(tmp_path / f"pH_{label}.xtc")
        assert header_steps.tolist() == steps
        assert header_times == pytest.approx([0.002 * step for step in steps], rel=1e-5)
        frames = loadLog(str(tmp_path / f"pH_{label}.frames.pro"))["records"]
        sorted_sweeps = loadLog(str(tmp_path / f"pH_{label}.pro"))["records"]
        assert [r["pH"] for r in frames] == [r["pH"] for r in sorted_sweeps] == [ladder[k]] * 20
        assert [r["step"] for r in frames] == [r["step"] for r in sorted_sweeps] == steps
        for t, r in enumerate(held_by[:, k]):
            assert np.array_equal(coordinates[t], replicas[r][t])
            assert sorted_sweeps[t]["states"] == sweeps[r][t]["states"]


def test_a_run_continued_from_its_exchange_log_is_sorted_as_one(tmp_path):
    ladder = [2.0, 3.0, 4.0]
    # OpenMM's XML serializer is not safe to call from the threads that stand in for the ranks here.
    xml = threading.Lock()

    def part(resume):
        def body(comm):
            name = str(tmp_path / f"replica_{comm.rank}")
            sim = _as4_replica()
            if resume:                                   # the replica as it stopped,
                with xml:                                # protonation states included
                    sim.loadState(name + ".xml")
            remd = PHReplicaExchange(sim, ladder, comm=comm, seed=99, resume=resume,
                                     exchangeLog=str(tmp_path / "exchange.log"))
            reporter = FrameLogReporter(app.XTCReporter(name + ".xtc", 2, append=resume),
                                        name + ".frames.pro", append=resume)
            states = ProtonationReporter(name + ".pro", 2, append=resume, sync=False)
            sim.reporters.extend([reporter, states])
            remd.run(20)
            states.close()
            reporter.close()
            remd.close()
            with xml:
                sim.saveState(name + ".xml")

        errors = _run_as_ranks(len(ladder), body)[1]
        assert not errors, errors

    part(resume=False)
    part(resume=True)
    exchanges = loadExchangeLog(str(tmp_path / "exchange.log"))
    assert exchanges.rounds.tolist() == list(range(21))
    assert exchanges.steps.tolist() == [2 * t for t in range(21)]    # the step counter went on

    files = [str(tmp_path / "replica_*.xtc"), str(tmp_path / "replica_*.pro")]
    assert main(files + ["--out-prefix", str(tmp_path / "pH_")]) == 0
    steps = [2 * (t + 1) for t in range(20)]
    frames = [loadLog(str(tmp_path / f"replica_{r}.frames.pro"))["records"] for r in range(3)]
    sweeps = [loadLog(str(tmp_path / f"replica_{r}.pro"))["records"] for r in range(3)]
    for r in range(3):
        # A frame and a record of one step are written at one instant, before the sweep of that
        # step, so they show the same states: across the restart too, where the saved state
        # brought them back.
        assert [f["states"] for f in frames[r]] == [s["states"] for s in sweeps[r]]
        assert [f["step"] for f in frames[r]] == [s["step"] for s in sweeps[r]] == steps
    held_by = np.argsort(exchanges.indexAt(steps), axis=1)
    for k, label in enumerate(("2.0", "3.0", "4.0")):
        assert _read(tmp_path / f"pH_{label}.xtc")[1].tolist() == steps
        sorted_frames = loadLog(str(tmp_path / f"pH_{label}.frames.pro"))["records"]
        sorted_sweeps = loadLog(str(tmp_path / f"pH_{label}.pro"))["records"]
        assert [r["pH"] for r in sorted_frames] == [r["pH"] for r in sorted_sweeps] == [ladder[k]] * 20
        assert [r["step"] for r in sorted_frames] == [r["step"] for r in sorted_sweeps] == steps
        for t, r in enumerate(held_by[:, k]):
            assert sorted_sweeps[t]["states"] == sweeps[r][t]["states"]
            assert sorted_frames[t]["states"] == frames[r][t]["states"]

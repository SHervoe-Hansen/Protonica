"""
Tests for protonica.demux: sorting the output of a pH replica-exchange run by pH.

The frames of an XTC file are located from their headers alone, which is checked against files that
OpenMM wrote and reads back. The matching of records across replicas is checked on small logs
written by the tests. The state of their one site is the number of the replica that a record came
from, so every sorted file can be traced. These logs include what a killed run leaves behind:
replicas with different numbers of records, frames without a record and records without a frame.
Finally, three replicas of a real constant-pH simulation exchange their pH and are sorted through
the command line. The result is checked against the exchange log, which records the same history
independently.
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
# The replica at each pH, which is the state that every record of the sorted logs must have.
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
    """Write random coordinates with OpenMM, which numbers the frames 0, 5, 10, ..."""
    rng = np.random.default_rng(seed)
    if os.path.exists(path):                             # XTCFile does not replace an existing file
        os.remove(path)
    out = app.XTCFile(str(path), _topology(natoms), 0.002 * unit.picosecond, interval=5)
    for _ in range(frames):
        out.writeModel(3.0 * rng.random((natoms, 3)) * unit.nanometer,
                       unitCellDimensions=Vec3(3, 3, 3) * unit.nanometer)
    return str(path)


def _read(path):
    """Return the coordinates (frames, atoms, 3), steps and times of an XTC file as OpenMM reads
    them."""
    coordinates, _, times, steps = xtc_utils.read_xtc(str(path).encode())
    return np.moveaxis(coordinates, 2, 0), steps, times


def _replica_trajectories(folder, natoms=12, frames=6, steps=_STEPS):
    """Write the trajectories of three replicas with the frame logs of ``_SCHEDULE`` beside them."""
    paths = [_xtc(folder / f"replica_{r}.xtc", natoms, frames, seed=r) for r in range(3)]
    _replica_logs(folder, ".frames.pro", steps, format=FRAME_LOG_FORMAT)
    return paths


# ---------------------------------------------------------------------------
# XTC frames as bytes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("natoms", [1, 9, 10, 40])       # up to 9 atoms are stored uncompressed
def test_xtc_index_finds_frames_written_by_openmm(tmp_path, natoms):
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


def test_truncated_frame_is_not_counted(tmp_path):
    path = _xtc(tmp_path / "run.xtc", 40, 5)
    whole = indexXTC(path)
    with open(path, "r+b") as handle:                    # cut within the coordinates of frame 4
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


def test_foreign_or_mismatched_xtc_files_are_refused(tmp_path):
    other = tmp_path / "other.xtc"
    other.write_bytes(os.urandom(200))
    with pytest.raises(ValueError, match="not an XTC file"):
        indexXTC(str(other))
    other.write_bytes(struct.pack(">ii", 2023, 5) + bytes(100))
    with pytest.raises(ValueError, match="very large systems"):
        indexXTC(str(other))
    a, b = _xtc(tmp_path / "a.xtc", 12, 2), _xtc(tmp_path / "b.xtc", 13, 2)
    other.write_bytes(open(a, "rb").read() + open(b, "rb").read())
    with pytest.raises(ValueError, match="frame 2 has 13 atoms, but the frames before it have 12"):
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
    replica, record = plan.source(2)                     # where each frame at pH 4.5 comes from
    assert replica.tolist() == [2, 2, 1, 0, 0, 1] and record.tolist() == [0, 1, 2, 3, 4, 5]
    # The order of the logs given is the order of the replicas, whatever their names are.
    assert planDemux(logs[::-1]).pHIndex.tolist() == [row[::-1] for row in _SCHEDULE]


def test_records_are_cut_to_steps_all_replicas_have(tmp_path):
    logs = _replica_logs(tmp_path)
    _log(logs[2], _records(2)[:4], 2)                    # replica 2 was killed two records early
    plan = planDemux(logs)
    assert plan.steps.tolist() == _STEPS[:4] and plan.pHIndex.tolist() == _SCHEDULE[:4]
    assert plan.numRecords == [6, 6, 4]
    assert plan.notes == [f"replica_{r}.pro: 2 records at the end left out, because not every replica has these steps"
                          for r in (0, 1)]

    # A record is missing in the middle. The others no longer match by position, but they match by
    # step.
    _log(logs[2], _records(2), 2)
    _log(logs[1], _records(1)[:2] + _records(1)[3:], 1)
    plan = planDemux(logs)
    assert plan.steps.tolist() == [10, 20, 40, 50, 60]
    assert plan.records.tolist() == [[0, 0, 0], [1, 1, 1], [3, 2, 3], [4, 3, 4], [5, 4, 5]]
    assert plan.pHIndex.tolist() == [_SCHEDULE[t] for t in (0, 1, 3, 4, 5)]
    assert plan.notes == [f"replica_{r}.pro: 1 record left out, because not every replica has these steps"
                          for r in (0, 2)]

    _log(logs[1], [(step + 5, pH) for step, pH in _records(1)], 1)
    with pytest.raises(ValueError, match="no step in common"):
        planDemux(logs)
    with pytest.raises(ValueError, match=r"replica_1.pro \(0 records\)"):
        planDemux([logs[0], _log(logs[1], [], 1), logs[2]])


def test_a_restarted_step_counter_is_matched_record_by_record(tmp_path):
    steps = [10, 20, 30, 10, 20, 30]                     # continued with the step counter starting again
    logs = _replica_logs(tmp_path, steps=steps)
    plan = planDemux(logs)
    assert plan.steps.tolist() == steps and plan.pHIndex.tolist() == _SCHEDULE
    # If a record is also missing, neither the count nor the step shows which records belong
    # together.
    _log(logs[1], _records(1, steps)[:2] + _records(1, steps)[3:], 1)
    with pytest.raises(ValueError, match=r"steps of replica_0\.pro do not always increase"):
        planDemux(logs)


def test_every_ph_must_occur_once_at_every_step(tmp_path):
    logs = _replica_logs(tmp_path)
    with pytest.raises(ValueError, match=r"At step 30 the 2 replicas are at pH 3, 4\.5, which are not the values 2, 3 of step 10"):
        planDemux(logs[:2])                             # a replica is missing
    with pytest.raises(ValueError, match=r"At step 10 the 4 replicas are at pH 2, 3, 4\.5, 2, where some values occur more than once"):
        planDemux(logs + logs[:1])                      # one is given twice
    stray = _log(tmp_path / "stray.pro", [(step, 7.0) for step in _STEPS])
    with pytest.raises(ValueError, match=r"At step 20.*not the values 2, 4\.5, 7") as error:
        planDemux([logs[0], stray, logs[2]])            # a log of another run
    assert "PHReplicaExchange" not in str(error.value)

    # Records from before the replicas were given their pH are reported as a separate error.
    early = [_log(tmp_path / f"early_{r}.pro", [(5, 7.0)] + _records(r)) for r in range(3)]
    with pytest.raises(ValueError, match="At step 5 the 3 replicas are at pH 7, 7, 7, where some values occur more than once.*before "
                                         "PHReplicaExchange assigned the replicas"):
        planDemux(early)
    with pytest.raises(ValueError, match="There are no logs"):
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
    assert plan.notes == ["left out 1 record marked as unknown"]

    # The trajectory has only 4 frames, so records 4 and 5 of that log have no frame.
    plan = planDemux(logs, limits=[6, 6, 4])
    assert plan.steps.tolist() == [10, 20, 40] and plan.numRecords == [6, 6, 6]
    assert len(plan.notes) == 3 and "replica_0.frames.pro: 2 records at the end left out" in plan.notes[1]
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


def test_sorted_logs_keep_proton_counts_from_any_log(tmp_path):
    # Not every log has to contain the proton counts. This happens if an exchange was started with a
    # version that did not write them, and was then continued with new logs for some replicas.
    logs = _replica_logs(tmp_path)
    data = loadLog(logs[1])
    data["residues"]["3"]["protonCounts"] = [0, 1, 1, 1, 1]
    with CpHMDLogWriter.create(logs[1], data, overwrite=True) as log:
        for record in data["records"]:
            log.append(**{name: record[name] for name in ("step", "time", "pH", "states")})
    os.mkdir(tmp_path / "sorted")
    for path in demuxLogs(logs, str(tmp_path / "sorted" / "pH_"))[1]:
        assert loadLog(path)["residues"]["3"]["protonCounts"] == [0, 1, 1, 1, 1]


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
        assert log["residues"] == {"3": {**_HEADER["residues"]["3"], "insertionCode": "", "protonCounts": None}}
        assert log["sortedByPH"] and not loadLog(logs[0])["sortedByPH"]

    with pytest.raises(FileExistsError, match="already exist"):
        demuxLogs(logs, prefix)
    assert demuxLogs(logs, prefix, overwrite=True)[1] == outputs
    # Sorted logs are already sorted. Sorting them again would write to the files that are being
    # read.
    with pytest.raises(ValueError, match="would be both read and written"):
        demuxLogs(outputs, prefix, overwrite=True)
    assert len(loadLog(outputs[0])["records"]) == 6


def test_file_appearing_after_the_check_is_not_replaced(tmp_path, monkeypatch):
    # The check for existing files is made before anything is read. A file that appears after the
    # check is kept.
    logs, prefix = _replica_logs(tmp_path), str(tmp_path / "pH_")
    look = demux._check_outputs

    def looked(outputs, inputs, overwrite):
        look(outputs, inputs, overwrite)
        _log(tmp_path / "pH_3.0.pro", [(1, 7.0)], system_name="another's")

    monkeypatch.setattr(demux, "_check_outputs", looked)
    with pytest.raises(FileExistsError):
        demuxLogs(logs, prefix)
    assert loadLog(str(tmp_path / "pH_3.0.pro"))["system_name"] == "another's"
    # and the same for the frame logs of trajectories
    trajectories = _replica_trajectories(tmp_path)

    def lookedAgain(outputs, inputs, overwrite):
        look(outputs, inputs, overwrite)
        _log(tmp_path / "of_3.0.frames.pro", [(1, 7.0)], system_name="another's")

    monkeypatch.setattr(demux, "_check_outputs", lookedAgain)
    with pytest.raises(FileExistsError):
        demuxXTC(trajectories, str(tmp_path / "of_"))
    assert loadLog(str(tmp_path / "of_3.0.frames.pro"))["system_name"] == "another's"
    # and for a trajectory. Nothing else is left behind, neither a log without records nor an empty
    # trajectory.
    os.remove(tmp_path / "of_3.0.frames.pro")

    def lookedAtTrajectories(outputs, inputs, overwrite):
        look(outputs, inputs, overwrite)
        (tmp_path / "of_3.0.xtc").write_bytes(b"another's")

    monkeypatch.setattr(demux, "_check_outputs", lookedAtTrajectories)
    with pytest.raises(FileExistsError):
        demuxXTC(trajectories, str(tmp_path / "of_"))
    assert (tmp_path / "of_3.0.xtc").read_bytes() == b"another's"
    assert sorted(path.name for path in tmp_path.glob("*_*") if not path.name.startswith("replica_")) == [
        "of_3.0.xtc", "pH_3.0.pro"]


def _contents(folder):
    return {name: (folder / name).read_bytes() for name in os.listdir(folder) if (folder / name).exists()}


@pytest.mark.parametrize("link, said", [
    ("another output", "Two of the output files are the same file:"),
    ("the input", "would be both read and written")])
def test_file_with_two_names_is_not_overwritten(tmp_path, link, said):
    trajectories = _replica_trajectories(tmp_path)
    prefix = str(tmp_path / "pH_")
    outputs = demuxXTC(trajectories, prefix)[1]
    for make in (os.symlink, os.link):                   # a link, and a second name of the file itself
        os.remove(outputs[0])
        make(trajectories[1] if link == "the input" else outputs[2], outputs[0])
        before = _contents(tmp_path)
        with pytest.raises(ValueError, match=said):
            demuxXTC(trajectories, prefix, overwrite=True)
        assert _contents(tmp_path) == before


def _sort_all(folder, *options):
    """Sort the trajectories and the protonation logs of a folder with one command."""
    files = [str(folder / "replica_*.xtc"), str(folder / "replica_*.pro")]
    return main([*files, "--out-prefix", str(folder / "pH_"), *options])


@pytest.mark.parametrize("there", [False, True])
def test_failed_call_leaves_existing_files_unchanged(tmp_path, monkeypatch, capsys, there):
    _replica_trajectories(tmp_path)
    _replica_logs(tmp_path)
    if there:                                                # the files of an earlier call, which are to be replaced
        assert _sort_all(tmp_path) == 0
        for name in os.listdir(tmp_path):
            if name.startswith("pH_"):
                (tmp_path / name).write_bytes(b"earlier " + name.encode())
    before = _contents(tmp_path)

    def fails(kind, message):
        capsys.readouterr()
        assert _sort_all(tmp_path, *["--overwrite"] * there) == 1
        assert message in capsys.readouterr().err
        assert _contents(tmp_path) == before, kind
        left = sum(name.startswith("pH_") for name in os.listdir(tmp_path))
        assert left == 9 * there + (kind == "link" and not there)

    # One of the output files is a link into a folder that does not exist, for example on a disk
    # that was cleaned. This is detected before any frame is copied.
    copy = demux._write_frames
    monkeypatch.setattr(demux, "_write_frames", lambda *args: pytest.fail("a frame was copied"))
    for name in ("pH_4.5.xtc", "pH_4.5.pro"):
        kept = before.pop(name, None)
        if there:
            os.remove(tmp_path / name)
        os.symlink(tmp_path / "missing" / name, tmp_path / name)
        fails("link", f"No such file or directory: '{os.path.realpath(tmp_path)}/missing/{name}.unfinished'")
        os.remove(tmp_path / name)
        if there:
            before[name] = kept
            (tmp_path / name).write_bytes(kept)
    monkeypatch.setattr(demux, "_write_frames", copy)
    # The disk becomes full after some of the files have been written.
    append = CpHMDLogWriter.appendRecord
    written = []

    def appended(writer, record, error=OSError(28, "No space left on device")):
        written.append(writer.path)
        if len(written) % 25 == 0:                           # 18 of them are records of frames
            raise error
        append(writer, record)

    monkeypatch.setattr(CpHMDLogWriter, "appendRecord", appended)
    fails("disk", "No space left on device")
    assert sorted({os.path.basename(path) for path in written}) == [
        f"pH_{pH}{kind}.unfinished" for pH in ("2.0", "3.0", "4.5") for kind in (".frames.pro", ".pro")]
    # An interrupt.
    monkeypatch.setattr(CpHMDLogWriter, "appendRecord",
                        lambda writer, record: appended(writer, record, error=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        _sort_all(tmp_path, *["--overwrite"] * there)
    assert _contents(tmp_path) == before
    # The logs of the replicas do not belong together.
    monkeypatch.setattr(CpHMDLogWriter, "appendRecord", append)
    _log(tmp_path / "replica_1.pro", _records(1), 1, temperature_K=310.0)
    before = _contents(tmp_path)
    fails("header", "was not run at the same temperature as")


def test_existing_unfinished_file_is_refused(tmp_path, capsys):
    _replica_trajectories(tmp_path)
    _replica_logs(tmp_path)
    another = tmp_path / "pH_3.0.pro.unfinished"
    another.write_bytes(b"another's")
    before = _contents(tmp_path)
    for options in ((), ("--overwrite",)):
        assert _sort_all(tmp_path, *options) == 1
        assert f"error: {another} already exists. Either another process is writing it, or a process was killed" in capsys.readouterr().err
        assert _contents(tmp_path) == before
    another.unlink()
    assert _sort_all(tmp_path) == 0 and len(loadLog(tmp_path / "pH_3.0.pro")["records"]) == 6


def test_broken_link_path_is_not_treated_as_its_target(tmp_path, monkeypatch):
    # missing/../pH_3.0.pro is not a file while the folder "missing" does not exist, although
    # pH_3.0.pro exists.
    logs = _replica_logs(tmp_path)
    there = tmp_path / "pH_3.0.pro"
    there.write_bytes(b"earlier")
    os.symlink(os.path.join("missing", "..", "pH_3.0.pro"), tmp_path / "of_3.0.pro")
    os.symlink(os.path.join("missing", "..", "new.pro"), tmp_path / "to_3.0.pro")
    os.symlink("on_3.0.pro", tmp_path / "on_3.0.pro")                      # a link to itself
    before = sorted(os.listdir(tmp_path)), _contents(tmp_path)
    for prefix in (os.path.join("missing", "..", "pH_"), os.path.join("missing", "..", "new_"), "of_", "to_", "on_"):
        for overwrite in (False, True):
            with pytest.raises(OSError) as refused:
                demuxLogs(logs, str(tmp_path / prefix), overwrite=overwrite)
            assert not isinstance(refused.value, FileExistsError)
            assert (sorted(os.listdir(tmp_path)), _contents(tmp_path)) == before


def test_replaced_file_keeps_its_permissions(tmp_path, monkeypatch):
    trajectories = _replica_trajectories(tmp_path)
    prefix = str(tmp_path / "pH_")
    outputs = [path for output in demuxXTC(trajectories, prefix)[1] for path in (output, frameLogPath(output))]
    for path, mode in zip(outputs, (0o600, 0o640, 0o644, 0o660, 0o664, 0o666)):
        os.chmod(path, mode)
    modes = [os.stat(path).st_mode for path in outputs]
    demuxXTC(trajectories, prefix, overwrite=True)
    assert [os.stat(path).st_mode for path in outputs] == modes and len(set(modes)) == 6
    # If the system does not allow keeping the permissions, the file is replaced anyway.

    def refused(*args, **options):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "chmod", refused)
    (tmp_path / "pH_2.0.xtc").write_bytes(b"earlier")
    demuxXTC(trajectories, prefix, overwrite=True)
    assert len(indexXTC(outputs[0])) == 6
    assert not [name for name in os.listdir(tmp_path) if name.endswith(".unfinished")]


def test_failed_rename_leaves_no_unfinished_files(tmp_path, monkeypatch):
    logs = _replica_logs(tmp_path)
    replace = os.replace

    def refused(source, target):
        if "3.0" in target:
            raise PermissionError(1, "Operation not permitted", source, None, target)
        replace(source, target)

    monkeypatch.setattr(os, "replace", refused)
    with pytest.raises(PermissionError):
        demuxLogs(logs, str(tmp_path / "pH_"))
    assert sorted(set(os.listdir(tmp_path)) - {os.path.basename(path) for path in logs}) == ["pH_2.0.pro"]


def test_only_regular_files_are_replaced(tmp_path):
    logs = _replica_logs(tmp_path)
    for make in (lambda path: os.symlink(os.devnull, path), os.mkdir):
        make(tmp_path / "pH_3.0.pro")
        with pytest.raises(ValueError, match=r"pH_3\.0\.pro is not a file that can be replaced"):
            demuxLogs(logs, str(tmp_path / "pH_"), overwrite=True)
        assert sorted(os.listdir(tmp_path)) == ["pH_3.0.pro", *(os.path.basename(path) for path in logs)]
        (os.rmdir if os.path.isdir(tmp_path / "pH_3.0.pro") else os.remove)(tmp_path / "pH_3.0.pro")


def test_every_file_is_closed_after_sorting(tmp_path, monkeypatch):
    import gc
    import warnings
    _replica_trajectories(tmp_path)
    _replica_logs(tmp_path)
    writers, create = [], CpHMDLogWriter.create

    def created(*args, **options):
        writers.append(create(*args, **options))
        return writers[-1]

    monkeypatch.setattr(CpHMDLogWriter, "create", created)
    with warnings.catch_warnings(record=True) as said:       # Python warns about an open file that is no longer referenced
        warnings.simplefilter("always")
        assert _sort_all(tmp_path) == 0
        gc.collect()
    assert not [str(warning.message) for warning in said]
    assert [writer.closed for writer in writers] == [True] * 6


def test_outputs_are_written_through_links(tmp_path):
    # A script that keeps its trajectories on another disk lays out the files like this.
    trajectories = _replica_trajectories(tmp_path)
    (tmp_path / "large").mkdir()
    os.symlink(tmp_path / "large" / "pH_2.0.xtc", tmp_path / "pH_2.0.xtc")
    os.symlink(os.path.join("large", "pH_2.0.frames.pro"), tmp_path / "pH_2.0.frames.pro")
    outputs = demuxXTC(trajectories, str(tmp_path / "pH_"))[1]
    plain = demuxXTC(trajectories, str(tmp_path / "plain_"))[1]
    assert sorted(os.listdir(tmp_path / "large")) == ["pH_2.0.frames.pro", "pH_2.0.xtc"]
    assert os.path.islink(outputs[0]) and open(outputs[0], "rb").read() == open(plain[0], "rb").read()
    # The files are also replaced through the links. A hard link to the old file keeps the old
    # content.
    (tmp_path / "large" / "pH_2.0.xtc").write_bytes(b"earlier")
    os.link(tmp_path / "large" / "pH_2.0.xtc", tmp_path / "kept.xtc")
    demuxXTC(trajectories, str(tmp_path / "pH_"), overwrite=True)
    assert os.path.islink(outputs[0]) and open(outputs[0], "rb").read() == open(plain[0], "rb").read()
    assert (tmp_path / "kept.xtc").read_bytes() == b"earlier"


def test_logs_of_different_systems_are_not_sorted_together(tmp_path):
    logs = _replica_logs(tmp_path)
    prefix = str(tmp_path / "pH_")
    _log(logs[1], _records(1), 1, temperature_K=310.0)
    with pytest.raises(ValueError, match=r"replica_1\.pro was not run at the same temperature as replica_0"):
        demuxLogs(logs, prefix)
    _log(logs[1], _records(1), 1, format=FRAME_LOG_FORMAT)
    with pytest.raises(ValueError, match="is not the same kind of log"):
        demuxLogs(logs, prefix)
    residues = {"5": dict(_HEADER["residues"]["3"])}
    with CpHMDLogWriter.create(logs[1], {**_HEADER, "residues": residues}, overwrite=True,
                               sync=False) as log:
        for step, pH in _records(1):
            log.append(step=step, time=0.002 * step, pH=pH, states={"5": 1})
    with pytest.raises(ValueError, match="does not have the same titratable residues"):
        demuxLogs(logs, prefix)
    assert not [name for name in os.listdir(tmp_path) if name.startswith("pH_")]


def test_frames_are_sorted_with_their_bytes_unchanged(tmp_path):
    steps = [500 * (t + 1) for t in range(6)]            # steps of the simulation, not frame counts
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
        # The frame header contains the step and time at which the frame was sampled.
        assert header_steps.tolist() == steps
        assert header_times == pytest.approx([0.002 * step for step in steps], rel=1e-6)
        for t, r in enumerate(_REPLICA_AT[:, k]):
            # Everything else in the frame is as the replica wrote it.
            source = raw[r][indexes[r].offsets[t]:indexes[r].offsets[t] + indexes[r].sizes[t]]
            frame = data[index.offsets[t]:index.offsets[t] + index.sizes[t]]
            assert frame[:8] == source[:8] and frame[16:] == source[16:]
            assert np.array_equal(coordinates[t], sources[r][t])
        # The frame log gives the pH, the step and the states (here the replica) of every frame.
        log = loadLog(frameLogPath(path))
        assert log["format"] == FRAME_LOG_FORMAT
        assert [r["pH"] for r in log["records"]] == [_LADDER[k]] * 6
        assert [r["step"] for r in log["records"]] == steps
        assert [r["states"]["3"] for r in log["records"]] == _REPLICA_AT[:, k].tolist()

    with pytest.raises(FileExistsError):
        demuxXTC(trajectories, str(tmp_path / "pH_"))
    demuxXTC(trajectories, str(tmp_path / "pH_"), overwrite=True)
    assert np.array_equal(_read(outputs[0])[0][0], sources[0][0])


def test_killed_run_is_sorted_up_to_last_complete_frame(tmp_path):
    trajectories = _replica_trajectories(tmp_path)
    with open(trajectories[2], "r+b") as handle:         # replica 2 was killed while writing its last frame
        handle.truncate(os.path.getsize(trajectories[2]) - 5)
    _log(tmp_path / "replica_0.frames.pro", _records(0)[:5], 0, format=FRAME_LOG_FORMAT)
    # and replica 0 between its last frame and the record of that frame
    plan, outputs = demuxXTC(trajectories, str(tmp_path / "pH_"))
    assert plan.steps.tolist() == _STEPS[:5]
    assert all(len(indexXTC(path)) == 5 for path in outputs)
    assert all(len(loadLog(frameLogPath(path))["records"]) == 5 for path in outputs)
    notes = " | ".join(plan.notes)
    assert "replica_0.xtc: 6 frames but 5 records in its frame log, so only the first 5 are used" in notes
    assert "replica_2.xtc: incomplete frame at the end left out" in notes
    assert "replica_2.xtc: 5 frames but 6 records in its frame log" in notes
    assert "replica_1.frames.pro: 1 record at the end left out, because not every replica has these steps" in notes


def test_trajectory_needs_its_own_frame_log(tmp_path):
    trajectories = _replica_trajectories(tmp_path)
    prefix = str(tmp_path / "pH_")
    os.rename(tmp_path / "replica_1.frames.pro", tmp_path / "kept.pro")
    with pytest.raises(FileNotFoundError, match="replica_1.xtc has no frame log"):
        demuxXTC(trajectories, prefix)
    # A protonation log cannot replace a frame log, because nothing links its records to the frames.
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
    # "replica_*.pro" also matches the frame logs, which are sorted with their trajectories.
    files = [str(tmp_path / "replica_*.xtc"), str(tmp_path / "replica_*.pro")]
    assert main(files + ["--out-prefix", prefix]) == 0
    printed = capsys.readouterr()
    assert "3 replicas, pH 2.0, 3.0, 4.5, 6 frames per pH" in printed.out
    assert "3 replicas, pH 2.0, 3.0, 4.5, 6 records per pH" in printed.out
    assert "each with its .frames.pro" in printed.out and printed.err == ""
    written = sorted(name for name in os.listdir(tmp_path) if name.startswith("pH_"))
    assert written == sorted(f"pH_{label}{end}" for label in ("2.0", "3.0", "4.5")
                             for end in (".xtc", ".frames.pro", ".pro"))
    assert loadLog(prefix + "3.0.pro")["format"] == PROTONATION_LOG_FORMAT
    assert loadLog(prefix + "3.0.frames.pro")["format"] == FRAME_LOG_FORMAT

    assert main(files + ["--out-prefix", prefix]) == 1           # nothing is replaced without --overwrite
    assert "already exist" in capsys.readouterr().err
    assert main(files + ["--out-prefix", prefix, "--overwrite"]) == 0
    capsys.readouterr()

    # Frame logs without trajectories are sorted like any log and keep their names.
    alone = str(tmp_path / "alone_")
    assert main([str(tmp_path / "replica_*.frames.pro"), "--out-prefix", alone]) == 0
    assert "6 frame records per pH" in capsys.readouterr().out
    assert loadLog(alone + "4.5.frames.pro")["format"] == FRAME_LOG_FORMAT


def test_command_checks_all_files_before_writing(tmp_path, capsys):
    _replica_trajectories(tmp_path)
    logs = _replica_logs(tmp_path)
    files = [str(tmp_path / "replica_*.xtc"), str(tmp_path / "replica_*.pro"), "--out-prefix", str(tmp_path / "pH_")]

    def is_refused(message, *options, given=files):
        before = _contents(tmp_path)
        assert main([*given, *options]) == 1
        printed = capsys.readouterr()
        assert message in printed.err and printed.out == "" and _contents(tmp_path) == before

    # An existing sorted log stops the sorting of the trajectories.
    old = tmp_path / "pH_3.0.pro"
    old.write_bytes(b"another's")
    is_refused(f"{old} already exists")
    # A sorted log that is write-protected also stops it, and none of the other files is then
    # emptied.
    assert main([*files, "--overwrite"]) == 0
    capsys.readouterr()
    os.chmod(old, 0o444)
    if not os.access(old, os.W_OK):                          # the superuser can write it
        is_refused("Permission denied", "--overwrite")
    os.chmod(old, 0o644)
    # A frame log to be written may be a protonation log that is read, under another name.
    frames = tmp_path / "pH_3.0.frames.pro"
    os.remove(frames)
    os.symlink(logs[0], frames)
    is_refused(f"{frames} would be both read and written", "--overwrite")
    os.remove(frames)
    # Sorted frame logs that would get the same names as the sorted protonation logs.
    for r in range(3):
        os.rename(tmp_path / f"replica_{r}.pro", tmp_path / f"states_{r}.pro")
        os.rename(tmp_path / f"replica_{r}.frames.pro", tmp_path / f"replica_{r}.pro")
    is_refused(f"Two of the output files are the same file: {tmp_path / 'pH_2.0.pro'}, {old}, ", "--overwrite",
               "--frame-log-suffix", ".pro", given=[str(tmp_path / "states_*.pro"), *files])


def test_frame_log_is_recognized_under_any_name(tmp_path, capsys):
    trajectories = _replica_trajectories(tmp_path)
    for r, make in enumerate((os.symlink, os.link)):
        make(tmp_path / f"replica_{r}.frames.pro", tmp_path / f"a{r}.pro")            # these names come first
    files = [*trajectories, str(tmp_path / "a*.pro"), str(tmp_path / "replica_*.pro")]
    assert main([*files, "--out-prefix", str(tmp_path / "pH_")]) == 0
    assert "6 frames per pH" in capsys.readouterr().out


def test_command_line_reports_unsortable_input(tmp_path, capsys):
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
               "the trajectories of these frame logs are not among the files")
    fails_with(trajectories[:2], "Give the logs of all replicas of one job, and nothing else")
    assert not [name for name in os.listdir(tmp_path) if name.startswith("pH_")]

    # Anything that is left out is reported, here a frame that the run did not finish writing.
    with open(trajectories[0], "r+b") as handle:
        handle.truncate(os.path.getsize(trajectories[0]) - 5)
    assert main([str(tmp_path / "replica_*.xtc")] + prefix) == 0
    printed = capsys.readouterr()
    assert "note: replica_0.xtc: incomplete frame at the end left out" in printed.err
    assert "5 frames per pH" in printed.out


def test_frame_log_suffix_can_be_changed(tmp_path, capsys):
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
    # The functions accept path-like objects as well as strings.
    plan, outputs = demuxXTC([tmp_path / f"replica_{r}.xtc" for r in range(3)],
                              str(tmp_path / "again_"), frameLogSuffix=".flog")
    assert outputs == [str(tmp_path / f"again_{label}.xtc") for label in ("2.0", "3.0", "4.5")]
    assert plan.pHIndex.tolist() == _SCHEDULE


# ---------------------------------------------------------------------------
# A real run
# ---------------------------------------------------------------------------

def _as4_replica():
    """Return one aspartate in vacuum on the hybrid engine, ready to run."""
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
        remd.run(40)                                     # every 2 steps a frame, a record, a sweep and an exchange
        states.close()
        reporter.close()
        remd.close()

    errors = _run_as_ranks(len(ladder), body)[1]
    assert not errors, errors
    exchanges = loadExchangeLog(str(tmp_path / "exchange.log"))
    assert exchanges.attempts()[1].sum() > 0             # otherwise there would be nothing to sort

    files = [str(tmp_path / "replica_*.xtc"), str(tmp_path / "replica_*.pro")]
    assert main(files + ["--out-prefix", str(tmp_path / "pH_")]) == 0
    assert "3 replicas, pH 2.0, 3.0, 4.0, 20 frames per pH" in capsys.readouterr().out

    steps = [2 * (t + 1) for t in range(20)]
    replicas = [_read(tmp_path / f"replica_{r}.xtc")[0] for r in range(3)]
    sweeps = [loadLog(str(tmp_path / f"replica_{r}.pro"))["records"] for r in range(3)]
    # The exchange log shows which replica had each pH at a step, independently of the frame logs.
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
    # OpenMM's XML serializer is not thread-safe, and here threads take the place of the ranks.
    xml = threading.Lock()

    def part(resume):
        def body(comm):
            name = str(tmp_path / f"replica_{comm.rank}")
            sim = _as4_replica()
            if resume:                                   # the replica as it was when it stopped
                with xml:                                # including the protonation states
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
    assert exchanges.steps.tolist() == [2 * t for t in range(21)]    # the step counter continued

    files = [str(tmp_path / "replica_*.xtc"), str(tmp_path / "replica_*.pro")]
    assert main(files + ["--out-prefix", str(tmp_path / "pH_")]) == 0
    steps = [2 * (t + 1) for t in range(20)]
    frames = [loadLog(str(tmp_path / f"replica_{r}.frames.pro"))["records"] for r in range(3)]
    sweeps = [loadLog(str(tmp_path / f"replica_{r}.pro"))["records"] for r in range(3)]
    for r in range(3):
        # A frame and a record of the same step are written at the same moment, before the sweep of
        # that step, so they show the same states. This also holds across the restart, where the
        # saved state restored them.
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


def test_sorted_logs_keep_the_offsets_of_the_boxes(tmp_path):
    logs = [str(tmp_path / f"replica_{replica}.pro") for replica in range(3)]
    for replica, path in enumerate(logs):
        with CpHMDLogWriter.create(path, _HEADER, sync=False) as log:
            for step, pH in _records(replica):
                log.append(step=step, time=0.002 * step, pH=pH, states={"3": replica}, boxOffset=1.0 + 0.1 * replica + 0.001 * step)
    _, outputs = demuxLogs(logs, str(tmp_path / "pH_"))
    for place, path in enumerate(outputs):
        assert [record["boxOffset"] for record in loadLog(path)["records"]] == pytest.approx(
            [1.0 + 0.1 * _REPLICA_AT[t][place] + 0.001 * step for t, step in enumerate(_STEPS)])

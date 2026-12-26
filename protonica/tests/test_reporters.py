"""
Tests for protonica.reporters: the frame log written beside a trajectory, and the protonation log.

A real constant-pH simulation of a model compound writes an XTC trajectory through a
FrameLogReporter. The log must then hold one record per frame with the step, pH and protonation
states the frame was sampled at, stay paired with the trajectory when a run is continued, and
never leave a frame behind whose pH is unknown without saying so. A ProtonationReporter writes
the same kind of record at an interval of steps: at a step with a sweep, what stood before it.
"""
import errno
import os
import struct
import warnings

import pytest
import openmm as mm
from openmm import app, unit

from protonica.cphsimulation import CpHSimulation
from protonica.demux import indexXTC
from protonica.hybrid import HybridGBEngine
from protonica.integrator import createCpHMDIntegrator
from protonica.io import (FRAME_LOG_FORMAT, PROTONATION_LOG_FORMAT, isFrameLog, isVoidRecord, loadLog,
                          readHeader)
from protonica.referenceenergies import ReferenceEnergies
from protonica.reporters import FrameLogReporter, ProtonationReporter
from protonica.tests.test_hybrid import _vacuum_compound
from protonica.tests.test_verbs import _simulation as _verbs_simulation

REFERENCE = mm.Platform.getPlatformByName("Reference")


def _simulation(res="AS4", seed=None):
    """ACE-<res>-NME in vacuum with the hybrid engine; AS4 titrates within a few sweeps around pH 4.
    With a ``seed`` the run repeats: the simulation's own random numbers and its starting velocities."""
    system, topology, positions, sites = _vacuum_compound(res)
    table = ReferenceEnergies({res: -141.0})
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        engine=HybridGBEngine(relaxationSteps=2), referenceEnergies=table, seed=seed)
    sim.context.setPositions(positions)
    if seed is None:
        sim.context.setVelocitiesToTemperature(sim.temperature)
    else:
        sim.context.setVelocitiesToTemperature(sim.temperature, seed + 1)
    return sim


def _states(sim):
    return {str(site.residueIndex): int(site.currentState) for site in sim.titrationSites}


def _dcd_frames(path):
    """The frame count a DCD file's header holds, kept up to date by OpenMM's writer."""
    with open(path, "rb") as handle:
        return struct.unpack("<i", handle.read(12)[8:12])[0]


def test_every_frame_gets_a_record_of_what_it_was_sampled_at(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation(seed=77)               # a seed with which the site changes state in these sweeps
    sim.pH = 4.0
    sim.titrationInterval = 3
    initial = _states(sim)
    label = dict(systemName="AS4 in vacuum", ionicStrength=0.1)
    states = ProtonationReporter(str(tmp_path / "run.pro"), 3, sync=False, **label)
    reporter = FrameLogReporter(app.XTCReporter(xtc, 3), log, **label)
    sim.reporters += [states, reporter]
    after = []                               # the states every sweep ended in
    sweep = sim.titration.runNCMCStage

    def noting(*args, **kwargs):
        done = sweep(*args, **kwargs)
        after.append(_states(sim))
        return done

    sim.titration.runNCMCStage = noting
    sim.run(12)                              # frames at steps 3, 6, 9, 12, each before its sweep
    sim.pH = 5.5
    sim.run(6)                               # and at 15, 18
    states.close()
    reporter.close()

    frames = loadLog(log)
    protonation = loadLog(str(tmp_path / "run.pro"))
    records = frames["records"]
    assert len(indexXTC(xtc)) == len(records) == 6
    assert [r["step"] for r in records] == [3, 6, 9, 12, 15, 18]
    assert [r["time"] for r in records] == pytest.approx([0.002 * r["step"] for r in records])
    assert [r["pH"] for r in records] == [4.0] * 4 + [5.5] * 2
    # A frame is saved at the end of a block of dynamics, before the sweep that follows it: it
    # holds the states the dynamics ran in, which are those the sweep before left behind.
    assert len(after) == 6 and len({tuple(s.items()) for s in after}) > 1      # the site titrated
    assert [r["states"] for r in records] == [initial] + after[:-1]
    # The protonation log, written at the same steps, holds the same records.
    assert [(r["step"], r["pH"], r["states"]) for r in protonation["records"]] == \
        [(r["step"], r["pH"], r["states"]) for r in records]

    # The header says what kind of log this is and otherwise matches the protonation log's.
    assert frames["format"] == FRAME_LOG_FORMAT and isFrameLog(readHeader(log))
    assert not isFrameLog(readHeader(str(tmp_path / "run.pro")))
    for key in ("residues", "temperature_K", "system_name", "ionic_strength_M"):
        assert frames[key] == protonation[key]


def test_the_header_is_taken_from_the_arguments_alone(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.pH = 4.0
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log, sync=True))
    sim.step(2)
    sim.reporters.pop().close()
    header = readHeader(log)                 # nothing given: the defaults
    assert header["system_name"] == "Protonica" and header["ionic_strength_M"] == 0.0
    assert isFrameLog(header) and len(loadLog(log)["records"]) == 1

    # A protonation log written beside it lends the frame log nothing: each has its own arguments.
    states = ProtonationReporter(str(tmp_path / "run.pro"), 2, systemName="AS4 in vacuum",
                                 ionicStrength=0.15, sync=False)
    sim.reporters.append(states)
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    sim.step(2)
    sim.reporters.pop().close()
    header = readHeader(log)
    assert header["system_name"] == "Protonica" and header["ionic_strength_M"] == 0.0

    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log, systemName="frames",
                                          ionicStrength=0.3))
    sim.step(2)
    sim.reporters.pop().close()
    sim.reporters.remove(states)
    states.close()
    header = readHeader(log)                 # what was given
    assert header["system_name"] == "frames" and header["ionic_strength_M"] == 0.3
    protonation = readHeader(str(tmp_path / "run.pro"))
    assert protonation["system_name"] == "AS4 in vacuum" and protonation["ionic_strength_M"] == 0.15
    assert header["residues"] == protonation["residues"]


def test_a_new_reporter_starts_both_files_afresh(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.pH = 4.0
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    sim.step(6)
    sim.reporters.pop().close()
    assert len(loadLog(log)["records"]) == 3

    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    assert not os.path.exists(log)           # gone with the trajectory XTCReporter just emptied
    sim.step(2)
    sim.reporters.pop().close()
    assert len(indexXTC(xtc)) == len(loadLog(log)["records"]) == 1


def test_append_continues_the_log_and_marks_frames_it_knows_nothing_about(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.pH = 3.0
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    sim.step(6)
    sim.reporters.pop().close()

    # A run killed between a frame and its record leaves the trajectory one frame ahead.
    sim.reporters.append(app.XTCReporter(xtc, 2, append=True))
    sim.step(2)
    del sim.reporters[-1]
    assert len(indexXTC(xtc)) == 4 and len(loadLog(log)["records"]) == 3

    sim.pH = 6.0
    reporter = FrameLogReporter(app.XTCReporter(xtc, 2, append=True), log, append=True)
    sim.reporters.append(reporter)
    with pytest.warns(UserWarning, match="1 more frame"):
        sim.step(4)
    reporter.close()
    records = loadLog(log)["records"]
    assert len(indexXTC(xtc)) == len(records) == 6
    assert [isVoidRecord(r) for r in records] == [False, False, False, True, False, False]
    assert [r["step"] for r in records] == [2, 4, 6, -1, 10, 12]
    assert [r["pH"] for r in records[4:]] == [6.0, 6.0]

    # Closed and used again, a reporter carries on rather than starting over.
    sim.step(2)
    reporter.close()
    assert [r["step"] for r in loadLog(log)["records"]][-1] == 14


def test_append_refuses_a_trajectory_that_does_not_fit_its_log(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.pH = 3.0
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    sim.step(6)
    sim.reporters.pop().close()
    index = indexXTC(xtc)
    with open(xtc, "rb") as handle:
        whole = handle.read()

    with pytest.raises(FileNotFoundError):
        FrameLogReporter(app.XTCReporter(xtc, 2, append=True), str(tmp_path / "none.pro"), append=True)

    # A frame cut short at the end of the trajectory: the records after it would be off by one.
    with open(xtc, "r+b") as handle:
        handle.truncate(index.end - 5)
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2, append=True), log, append=True))
    with pytest.raises(ValueError, match="truncate -s"):
        sim.step(2)
    del sim.reporters[-1]

    # Fewer frames than records: this log belongs to a longer trajectory.
    with open(xtc, "r+b") as handle:
        handle.truncate(int(index.offsets[2]))
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2, append=True), log, append=True))
    with pytest.raises(ValueError, match="2 frames"):
        sim.step(2)
    del sim.reporters[-1]
    assert sim.currentStep == 6               # each of them refused before a step was taken

    # A log that is refused for its trajectory is left as it was found: a record that a kill cut
    # short is not cut off on the way, which opening the log for writing does.
    size = _torn(log)
    for length, message in ((int(index.offsets[1]), "1 frames but .* 2 records"),
                            (int(index.offsets[2]) - 5, "truncate -s")):
        with open(xtc, "wb") as handle:
            handle.write(whole[:length])
        reporter = FrameLogReporter(app.XTCReporter(xtc, 2, append=True), log, append=True)
        sim.reporters.append(reporter)
        with pytest.raises(ValueError, match=message):
            sim.step(2)
        del sim.reporters[-1]
        assert os.path.getsize(log) == size and reporter.writer is None

    # And a protonation log is not a frame log.
    states = ProtonationReporter(str(tmp_path / "states.pro"), 2, sync=False)
    states.describeNextReport(sim)           # opens the log, as the simulation's first step would
    states.close()
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2, append=True),
                                          str(tmp_path / "states.pro"), append=True))
    with pytest.raises(ValueError, match="not a frame log"):
        sim.step(2)


def test_append_refuses_a_log_of_other_titratable_residues(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation("AS4")
    sim.pH = 4.0
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    sim.step(4)
    sim.reporters.pop().close()

    other = _simulation("CYS")                # the same residue index, another residue
    other.pH = 8.0
    other.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2, append=True), log, append=True))
    with pytest.raises(ValueError, match="other titratable residues"):
        other.step(2)
    assert len(loadLog(log)["records"]) == 2 # and the log is left as it was
    assert other.currentStep == 0


def test_a_dcd_trajectory_gets_a_frame_log_too(tmp_path):
    dcd, log = str(tmp_path / "run.dcd"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.pH = 4.0
    sim.reporters.append(FrameLogReporter(app.DCDReporter(dcd, 2), log))
    sim.step(6)
    sim.reporters.pop().close()
    assert _dcd_frames(dcd) == len(loadLog(log)["records"]) == 3

    # Only XTC frames are counted when a log is continued. A DCD file is taken to fit its log,
    # whether the reporter is told which file it writes or not.
    for trajectory in (None, dcd):
        sim.reporters.append(FrameLogReporter(app.DCDReporter(dcd, 2, append=True), log,
                                              append=True, trajectory=trajectory))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sim.step(2)
        sim.reporters.pop().close()
    assert _dcd_frames(dcd) == len(loadLog(log)["records"]) == 5
    assert [r["step"] for r in loadLog(log)["records"]] == [2, 4, 6, 8, 10]


def test_no_frame_is_written_while_the_ph_is_unknown(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()                       # no pH given
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    with pytest.raises(AttributeError, match="pH has not been set"):
        sim.step(2)
    assert len(indexXTC(xtc)) == 0 and not os.path.exists(log)
    assert sim.currentStep == 0               # refused when the simulation first asked, not at the frame
    # Called by hand, as nothing but the frame itself would call it, report() refuses as well.
    with pytest.raises(AttributeError, match="pH has not been set"):
        sim.reporters[0].report(sim, sim.context.getState(getPositions=True, enforcePeriodicBox=False))
    assert len(indexXTC(xtc)) == 0 and not os.path.exists(log)


def test_it_wraps_reporters_of_constant_ph_simulations_only(tmp_path):
    with pytest.raises(TypeError, match="reporter"):
        FrameLogReporter(str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro"))

    topology = app.Topology()
    topology.addAtom("Ar", app.Element.getBySymbol("Ar"), topology.addResidue("AR", topology.addChain()))
    system = mm.System()
    system.addParticle(39.9)
    plain = app.Simulation(topology, system, mm.VerletIntegrator(0.001), REFERENCE)
    plain.context.setPositions([mm.Vec3(0, 0, 0)])
    plain.reporters.append(FrameLogReporter(app.XTCReporter(str(tmp_path / "run.xtc"), 1),
                                            str(tmp_path / "run.frames.pro")))
    with pytest.raises(TypeError, match="CpHSimulation"):
        plain.step(1)

    # Something with the sites and the header of a simulation and no pH is refused the same way,
    # and not with the bare AttributeError of the missing name.
    class NoPH:
        titrationSites = ()

        def _buildLogHeader(self, *args, **kwargs):
            return {}

    reporter = FrameLogReporter(app.XTCReporter(str(tmp_path / "other.xtc"), 1),
                                str(tmp_path / "other.frames.pro"))
    with pytest.raises(TypeError, match="has no pH"):
        reporter._open(NoPH())


# ---------------------------------------------------------------------------
# ProtonationReporter: the protonation log as a reporter
# ---------------------------------------------------------------------------

def _recorded(path):
    return [(r["step"], r["pH"], list(r["states"].values())) for r in loadLog(str(path))["records"]]


def test_the_protonation_reporter_writes_what_stood_before_each_sweep(tmp_path):
    path = tmp_path / "states.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(path, 5, systemName="AS4 and a water",
                                             ionicStrength=150 * unit.millimolar))
    after = []
    for _ in range(12):
        sim.run(5)
        after.append(sim.protonation.getStateVector())
    # One record for every sweep, at the step of the sweep, holding the states the dynamics up to
    # that step ran in: the states the run started from, then what each sweep but the last left.
    records = _recorded(path)
    assert [step for step, _, _ in records] == list(range(5, 65, 5))
    assert [states for _, _, states in records] == [[0]] + after[:-1]
    assert {pH for _, pH, _ in records} == {7.0} and len({tuple(s) for s in after}) == 2
    first = loadLog(str(path))["records"][0]
    assert first["time"] == pytest.approx(5 * 0.002) and list(first["states"]) == ["0"]
    # The file is the container the logs have always been, read by the same code.
    header = readHeader(str(path))
    assert header["format"] == PROTONATION_LOG_FORMAT
    assert (header["system_name"], header["ionic_strength_M"]) == ("AS4 and a water", pytest.approx(0.15))
    assert header["temperature_K"] == pytest.approx(sim.temperature)


def test_the_protonation_reporter_records_dynamics_alone_and_any_interval(tmp_path):
    # It is called at steps, like any reporter: under step() the states do not change, and at an
    # interval that is no multiple of the simulation's the records repeat between two sweeps.
    plain, uneven = tmp_path / "plain.pro", tmp_path / "uneven.pro"
    sim = _verbs_simulation(titrationInterval=6)
    sim.reporters.append(ProtonationReporter(plain, 4))
    sim.step(12)
    assert _recorded(plain) == [(4, 7.0, [0]), (8, 7.0, [0]), (12, 7.0, [0])]
    sim.reporters[:] = [ProtonationReporter(uneven, 4)]
    sim.run(24)                                            # sweeps at 18, 24, 30, 36; records every 4
    assert [step for step, _, _ in _recorded(uneven)] == [16, 20, 24, 28, 32, 36]
    assert sim.currentStep == 36
    # A record has left the process when report() returns, also without an fsync of every record:
    # a run that is killed leaves a log that reads up to its last whole record.
    unsynced = tmp_path / "unsynced.pro"
    sim.reporters[:] = [ProtonationReporter(unsynced, 4, sync=False)]
    sim.step(8)
    assert [step for step, _, _ in _recorded(unsynced)] == [40, 44]      # read while it is still open
    # A reporter is called at steps: sweeps with no dynamics between them leave no record.
    sim.run(0)
    for _ in range(3):
        sim.titrate()
    assert [step for step, _, _ in _recorded(unsynced)] == [40, 44]


def test_a_new_log_replaces_the_file_and_a_continued_one_goes_on(tmp_path):
    path = tmp_path / "states.pro"
    path.write_text("left by an earlier run")
    reporter = ProtonationReporter(path, 5)
    assert not path.exists()                               # replaced when the reporter is made
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(reporter)
    sim.run(10)
    assert [step for step, _, _ in _recorded(path)] == [5, 10]
    # Closed and called again, it goes on in the same file.
    reporter.close()
    reporter.close()
    assert reporter.writer is None
    sim.run(5)
    assert [step for step, _, _ in _recorded(path)] == [5, 10, 15]
    header = readHeader(str(path))

    # Another reporter, in another job: the log is continued, its header left as it was.
    sim.reporters[:] = [ProtonationReporter(path, 5, append=True, systemName="another name")]
    sim.run(10)
    assert [step for step, _, _ in _recorded(path)] == [5, 10, 15, 20, 25]
    assert readHeader(str(path)) == header
    with pytest.raises(FileNotFoundError, match="append=True continues an existing one"):
        ProtonationReporter(tmp_path / "missing.pro", 5, append=True)


def test_a_log_continued_from_an_earlier_point_says_that_steps_are_in_it_twice(tmp_path):
    path = tmp_path / "states.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(path, 5))
    sim.run(10)
    sim.saveCheckpoint(str(tmp_path / "at10.chk"))
    sim.run(10)                                            # the log reaches step 20
    sim.reporters[:] = [ProtonationReporter(path, 5, append=True)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # from where the log ends: no warning
        sim.run(5)
    sim.loadCheckpoint(str(tmp_path / "at10.chk"))         # a restart from an older checkpoint
    sim.reporters[:] = [ProtonationReporter(path, 5, append=True)]
    with pytest.warns(UserWarning, match="ends with a record at step 25.*continues from step 10") as caught:
        sim.run(5)
    # Said when the log is opened, and not a second time when the record of step 15 is written.
    assert len([warning for warning in caught if "a second time" in str(warning.message)]) == 1
    assert [step for step, _, _ in _recorded(path)] == [5, 10, 15, 20, 25, 15]


def test_the_protonation_reporter_refuses_what_it_cannot_record_before_a_step_is_taken(tmp_path):
    # A plain simulation, and a constant-pH one that has no pH yet: the run stops where it starts,
    # not a reporting interval later, and no log is left behind.
    path = tmp_path / "states.pro"
    topology = app.Topology()
    topology.addAtom("Ar", app.Element.getBySymbol("Ar"), topology.addResidue("AR", topology.addChain()))
    system = mm.System()
    system.addParticle(39.9)
    plain = app.Simulation(topology, system, mm.VerletIntegrator(0.001), REFERENCE)
    plain.context.setPositions([mm.Vec3(0, 0, 0)])
    plain.reporters.append(ProtonationReporter(path, 5))
    with pytest.raises(TypeError, match="CpHSimulation"):
        plain.step(10)
    assert plain.currentStep == 0 and not path.exists()

    unset = _verbs_simulation(pH=None)
    unset.reporters.append(ProtonationReporter(path, 5))
    with pytest.raises(AttributeError, match="pH has not been set"):
        unset.step(10)
    assert unset.currentStep == 0 and not path.exists()
    unset.pH = 4.0
    unset.step(10)
    assert [(step, pH) for step, pH, _ in _recorded(path)] == [(5, 4.0), (10, 4.0)]


def test_a_continued_log_has_to_be_this_simulations_protonation_log(tmp_path):
    frames = tmp_path / "run.frames.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(FrameLogReporter(app.XTCReporter(str(tmp_path / "run.xtc"), 5), str(frames)))
    sim.run(5)
    sim.reporters[:] = [ProtonationReporter(frames, 5, append=True)]
    with pytest.raises(ValueError, match="is a frame log"):
        sim.run(5)

    # A log of other sites. (Built and run after the first: the Reference platform's one generator.)
    other = tmp_path / "other.pro"
    compound = _simulation()                               # this file's simulation, of another residue
    compound.pH = 4.0
    compound.reporters.append(ProtonationReporter(other, 2))
    compound.step(2)
    sim.reporters[:] = [ProtonationReporter(other, 5, append=True)]
    with pytest.raises(ValueError, match="other titratable residues"):
        sim.run(5)


def test_logs_from_before_the_protons_were_kept_are_continued(tmp_path, monkeypatch):
    states, frames, xtc = tmp_path / "states.pro", tmp_path / "run.frames.pro", str(tmp_path / "run.xtc")
    make = CpHSimulation._buildLogHeader

    def older(self, *arguments):
        header = make(self, *arguments)
        for residue in header["residues"].values():
            assert len(residue.pop("protonCounts")) == len(residue["possible_states"])
        return header
    sim = _verbs_simulation(titrationInterval=5)
    for append in (False, True):
        with monkeypatch.context() as patched:
            if not append:
                patched.setattr(CpHSimulation, "_buildLogHeader", older)
            sim.reporters[:] = [ProtonationReporter(states, 5, append=append),
                                FrameLogReporter(app.XTCReporter(xtc, 5, append=append), str(frames), append=append)]
            sim.run(10)
            for reporter in sim.reporters:
                reporter.close()
    for log in (states, frames):
        assert [record["step"] for record in loadLog(str(log))["records"]] == [5, 10, 15, 20]
        assert loadLog(str(log))["residues"]["0"]["protonCounts"] is None


def test_one_protonation_reporter_serves_one_simulation(tmp_path):
    reporter = ProtonationReporter(tmp_path / "states.pro", 5)
    first = _verbs_simulation(titrationInterval=5)
    first.reporters.append(reporter)
    first.run(5)
    second = _verbs_simulation(titrationInterval=5)
    second.reporters.append(reporter)
    with pytest.raises(ValueError, match="for another simulation"):
        second.run(5)
    assert second.currentStep == 0


@pytest.mark.parametrize("interval, error", [(0, ValueError), (-5, ValueError), (2.5, TypeError),
                                             ("500", TypeError), (True, TypeError), (None, TypeError)])
def test_a_report_interval_that_is_no_number_of_steps_is_refused(tmp_path, interval, error):
    path = tmp_path / "states.pro"
    path.write_text("kept")
    with pytest.raises(error, match="reportInterval has to be"):
        ProtonationReporter(path, interval)
    assert path.read_text() == "kept"                      # refused before the file is touched


# ---------------------------------------------------------------------------
# Both reporters: what they ask for, what stands at their path, and who else writes there
# ---------------------------------------------------------------------------

def _frames(path, **options):
    """A FrameLogReporter around an XTC reporter that writes next to ``path``, every two steps."""
    trajectory = app.XTCReporter(str(path) + ".xtc", 2, append=options.get("append", False))
    return FrameLogReporter(trajectory, path, **options)


def _torn(path):
    """Cut the last record of a log short, as a run that was killed while writing it leaves it."""
    size = os.path.getsize(path)
    with open(path, "r+b") as handle:
        handle.truncate(size - 5)
    return size - 5


def test_the_protonation_reporter_asks_nothing_of_the_state_and_passes_sync_on(tmp_path):
    sim = _verbs_simulation(titrationInterval=5)
    reporter = ProtonationReporter(tmp_path / "a.pro", 5)
    # Neither positions nor energies nor forces, which on a GPU would be fetched for every record.
    assert reporter.describeNextReport(sim) == (5, False, False, False, False, None)
    assert reporter.writer.sync is True                    # the default reaches the log
    header = readHeader(str(tmp_path / "a.pro"))
    assert (header["system_name"], header["ionic_strength_M"]) == ("Protonica", 0.0)
    reporter.close()
    unsynced = ProtonationReporter(tmp_path / "b.pro", 5, sync=False)
    unsynced.describeNextReport(sim)
    assert unsynced.writer.sync is False
    unsynced.close()


def test_report_can_be_called_by_hand(tmp_path):
    sim = _verbs_simulation(titrationInterval=5)
    reporter = ProtonationReporter(tmp_path / "hand.pro", 5, sync=False)
    reporter.report(sim, sim.context.getState())           # never asked when its report is due
    assert _recorded(tmp_path / "hand.pro") == [(0, 7.0, [0])]
    other = _verbs_simulation(titrationInterval=5)
    with pytest.raises(ValueError, match="for another simulation"):
        reporter.report(other, other.context.getState())
    # After every sweep of a loop of titrate(), say: the records then share a step, on purpose.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):
            sim.titrate()
            reporter.report(sim, sim.context.getState())
    assert [step for step, _, _ in _recorded(tmp_path / "hand.pro")] == [0, 0, 0]


def test_a_frame_log_is_flushed_takes_sync_and_goes_on_after_close(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.pH = 4.0
    reporter = FrameLogReporter(app.XTCReporter(xtc, 2), log)
    sim.reporters.append(reporter)
    assert reporter.writer is None
    sim.step(2)
    assert reporter.writer.sync is False
    assert len(loadLog(log)["records"]) == 1               # read while it is still open
    reporter.close()
    sim.step(2)                                            # made with append=False, closed, used again
    reporter.close()
    assert [r["step"] for r in loadLog(log)["records"]] == [2, 4]
    synced = FrameLogReporter(app.XTCReporter(str(tmp_path / "s.xtc"), 2), str(tmp_path / "s.frames.pro"),
                              sync=True)
    sim.reporters[:] = [synced]
    sim.step(2)
    assert synced.writer.sync is True
    synced.close()


def test_a_frame_log_is_opened_when_the_simulation_first_asks(tmp_path):
    # Before a step is taken, as the protonation log is: a run that could not be recorded stops
    # where it starts, and a replica-exchange run can ask every replica before any of them runs.
    log = tmp_path / "run.frames.pro"
    sim = _simulation()
    sim.pH = 4.0
    reporter = _frames(log)
    assert reporter.writer is None and not log.exists()
    asked = reporter.describeNextReport(sim)
    assert reporter.writer is not None and isFrameLog(readHeader(str(log)))
    assert asked == app.XTCReporter(str(tmp_path / "other.xtc"), 2).describeNextReport(sim)
    assert loadLog(str(log))["records"] == [] and sim.currentStep == 0


@pytest.mark.parametrize("make", [lambda path, **options: ProtonationReporter(path, 5, **options), _frames],
                         ids=["protonation", "frames"])
def test_a_new_log_is_written_through_a_symbolic_link(tmp_path, make):
    # OpenMM's reporters empty the file a link points to and write into it. So do these: the link
    # stays a link, and what it points to is the new log, not the old one beside a new file.
    target, link = tmp_path / "elsewhere" / "run.pro", tmp_path / "run.pro"
    target.parent.mkdir()
    target.write_text("left by an earlier run")
    link.symlink_to(target)
    sim = _verbs_simulation(titrationInterval=5)
    reporter = make(link)
    assert link.is_symlink() and not target.exists()       # replaced when the reporter is made
    sim.reporters.append(reporter)
    sim.run(10)
    reporter.close()
    assert link.is_symlink() and len(loadLog(str(target))["records"]) > 0
    assert loadLog(str(link))["records"] == loadLog(str(target))["records"]
    # A link to a file that is not there yet is written through as well.
    dangling = tmp_path / "later.pro"
    dangling.symlink_to(tmp_path / "elsewhere" / "later.pro")
    sim.reporters[:] = [make(dangling)]
    sim.run(10)
    sim.reporters.pop().close()
    assert dangling.is_symlink() and len(loadLog(str(tmp_path / "elsewhere" / "later.pro"))["records"]) > 0


@pytest.mark.parametrize("make, advice", [
    (lambda path, **options: ProtonationReporter(path, 5, **options), "Move it away and begin another log"),
    (_frames, "Keep it with its trajectory, and begin another trajectory with a frame log of its own")],
    ids=["protonation", "frames"])
def test_a_log_with_a_wrong_bit_is_not_continued(tmp_path, make, advice):
    # Its records are whole and at their places, and one is not what was written. Reading stops there, so nobody
    # would find what is written behind it.
    log = tmp_path / "run.pro"
    sim = _simulation()
    sim.pH = 4.0
    sim.reporters.append(make(log))
    sim.run(15)
    sim.reporters[0].writer.flush()
    begun, first = log.stat().st_size, len(loadLog(str(log))["records"])
    sim.run(15)
    sim.reporters.pop().close()
    content = bytearray(log.read_bytes())
    record = (len(content) - begun) // (len(loadLog(str(log))["records"]) - first)
    content[begun + record + record // 2] ^= 1
    log.write_bytes(content)
    sim.reporters.append(make(log, append=True))
    with pytest.raises(ValueError, match=rf"is damaged at byte {begun + record}, and to continue it would cut off the whole "
                                         rf"records that stand behind that place\. {advice}"):
        sim.run(5)
    assert log.read_bytes() == content and sim.currentStep == 30


@pytest.mark.parametrize("kind", [app.XTCReporter, app.DCDReporter])
def test_a_frame_log_begins_and_goes_on_with_its_trajectory(tmp_path, kind):
    # One of the two going on without the other leaves frames without records, or records without frames, and
    # demux would give the frames of the second job the steps and the pH of the first job's.
    trajectory, log = str(tmp_path / "run.traj"), tmp_path / "run.frames.pro"
    sim = _simulation()
    sim.pH = 4.0
    sim.reporters.append(FrameLogReporter(kind(trajectory, 2), log))
    sim.step(4)
    sim.reporters.pop().close()
    before = log.read_bytes()
    with pytest.raises(ValueError, match=r"append=True and its frame log '.*run\.frames\.pro' append=False\. The records "
                                         r"of the frames that are there would be lost: give both the same \(or, if the "
                                         r"trajectory was written without a frame log, begin another one with both\)\.$"):
        FrameLogReporter(kind(trajectory, 2, append=True), log)
    with pytest.raises(ValueError, match=r"append=False and its frame log .* append=True\. The log would keep the "
                                         r"records of frames that are no longer there: give both the same\.$"):
        FrameLogReporter(kind(str(tmp_path / "other.traj"), 2), log, append=True)
    assert log.read_bytes() == before
    # Nor is there a way to begin the log in the middle of the trajectory.
    with pytest.raises(FileNotFoundError, match=r"does not exist; append=True continues an existing one\. \(A trajectory "
                                                r"that was written without a frame log cannot be given one: begin another"):
        FrameLogReporter(kind(trajectory, 2, append=True), tmp_path / "late.frames.pro", append=True)
    with pytest.raises(FileNotFoundError, match=r"append=True continues an existing one\.$"):
        ProtonationReporter(tmp_path / "none.pro", 2, append=True)


@pytest.mark.parametrize("make", [lambda path, **options: ProtonationReporter(path, 5, **options), _frames],
                         ids=["protonation", "frames"])
def test_what_is_no_file_is_not_replaced_by_a_log(tmp_path, make):
    # A log is read back while it is written, and what stood at its path is removed first: neither
    # is for a directory, a pipe or a device.
    directory, pipe = tmp_path / "logs", tmp_path / "pipe"
    directory.mkdir()
    (directory / "kept.txt").write_text("kept")
    os.mkfifo(pipe)
    for append in (False, True):
        with pytest.raises(IsADirectoryError, match="log '.*logs' is a directory"):
            make(directory, append=append)
        with pytest.raises(ValueError, match="log '.*pipe' is no regular file"):
            make(pipe, append=append)
    assert (directory / "kept.txt").read_text() == "kept" and pipe.is_fifo()
    # Nor is a path that names no file: the log would be made under another name than the one
    # that was given, the one before the separator, where a file may stand that nobody removed.
    (tmp_path / "is.pro").write_text("kept")
    for nameless in (str(tmp_path / "is.pro") + os.sep, str(tmp_path / "new.pro") + os.sep, "",
                     str(tmp_path / "is.pro") + os.sep + ".", str(tmp_path / "is.pro") + os.sep + "..",
                     str(tmp_path / "new.pro") + "\0"):
        for append in (False, True):
            with pytest.raises(ValueError, match="log '.*' names no file"):
                if make is _frames:                        # its trajectory has a name of its own here
                    FrameLogReporter(app.XTCReporter(str(tmp_path / "run.xtc"), 2, append=append), nameless,
                                     append=append)
                else:
                    make(nameless, append=append)
    assert (tmp_path / "is.pro").read_text() == "kept" and not (tmp_path / "new.pro").exists()
    # what is wrong with the path is said: a NUL is not a directory's ending
    with pytest.raises(ValueError, match=r"log '.*' names no file: it holds a NUL character\.$"):
        make(str(tmp_path / "new.pro") + "\0") if make is not _frames else FrameLogReporter(
            app.XTCReporter(str(tmp_path / "run.xtc"), 2), str(tmp_path / "new.pro") + "\0")
    with pytest.raises(ValueError, match=r"names no file: a path that is empty, or ends in a separator or in "
                                         r"'\.' or '\.\.', is a directory's\.$"):
        make(str(tmp_path / "new.pro") + os.sep) if make is not _frames else FrameLogReporter(
            app.XTCReporter(str(tmp_path / "run.xtc"), 2), str(tmp_path / "new.pro") + os.sep)


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser is refused nothing")
@pytest.mark.parametrize("make", [lambda path, **options: ProtonationReporter(path, 5, **options), _frames],
                         ids=["protonation", "frames"])
def test_a_write_protected_log_is_not_replaced_by_a_new_one(tmp_path, make):
    # The directory would let the file go, and an OpenMM reporter, which opens its file to empty
    # it, is refused by a file that may not be written to: so is a log's reporter, through a link
    # as well. The file may still be continued where it may be written to again.
    path, link = tmp_path / "kept.pro", tmp_path / "link.pro"
    reporter = make(path)
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(reporter)
    sim.run(10)
    sim.reporters.pop().close()
    kept = path.read_bytes()
    link.symlink_to(path)
    path.chmod(0o400)
    for name in (path, link):
        # ... and is told what helps: append=True, which continues a log, is refused by the file too
        with pytest.raises(PermissionError, match=r"log is write-protected, and a new log would replace it "
                                                  r"\(give the new log another name, or lift the protection\)") as refused:
            make(name)
        assert refused.value.errno == errno.EACCES and refused.value.filename == str(name)
    assert path.read_bytes() == kept and link.is_symlink()
    path.chmod(0o600)
    make(link).close()                                     # replaced now, through the link
    assert not path.exists() and link.is_symlink()


def test_a_device_is_not_replaced_by_a_log(tmp_path):
    # Least of all the one a log nobody wants is sent to: with the rights to do it, removing what
    # stands at the path would remove the device.
    with pytest.raises(ValueError, match="protonation log '/dev/null' is no regular file"):
        ProtonationReporter("/dev/null", 5)
    with pytest.raises(ValueError, match="frame log '/dev/null' is no regular file"):
        FrameLogReporter(app.XTCReporter(str(tmp_path / "run.xtc"), 2), "/dev/null")
    assert os.path.exists("/dev/null")


def test_what_append_refuses_is_named_and_left_as_it_was(tmp_path):
    sim = _verbs_simulation(titrationInterval=5)

    def refused(reporter, message):
        sim.reporters[:] = [reporter]
        with pytest.raises(ValueError, match=message):
            sim.run(5)
        assert sim.currentStep == 0 and reporter.writer is None
        sim.reporters[:] = []

    # What is no log at all: the error says which file, and what is wrong with it.
    empty, text = tmp_path / "empty.pro", tmp_path / "notes.pro"
    empty.write_bytes(b"")
    text.write_text("pH 7, all protonated\n" * 20)
    for make, kind in ((lambda path: ProtonationReporter(path, 5, append=True), "protonation log"),
                       (lambda path: _frames(path, append=True), "frame log")):
        refused(make(empty), f"empty.pro' is empty, and no {kind} to continue")
        refused(make(text), f"notes.pro' cannot be continued as a {kind}: it is not a log written by Protonica")
    assert empty.read_bytes() == b"" and text.read_text().startswith("pH 7")

    # A log whose header gives a length the file does not hold (a damaged one, read as a number).
    for length in (2**64 - 1, 2**40, 10**6):
        damaged = tmp_path / "damaged.pro"
        whole = ProtonationReporter(damaged, 5)
        whole.describeNextReport(sim)
        whole.close()
        content = bytearray(damaged.read_bytes())
        content[12:20] = struct.pack("<Q", length)         # after the magic and the version
        damaged.write_bytes(bytes(content))
        refused(ProtonationReporter(damaged, 5, append=True),
                f"damaged.pro' cannot be continued as a protonation log: .*gives its length as {length}")
        assert damaged.read_bytes() == bytes(content)

    # A log of another kind, with its last record cut short by a kill: refused, and not cut down to
    # its last whole record on the way, which opening it for writing does.
    frames = tmp_path / "run.frames.pro"
    other = _simulation()
    other.pH = 4.0
    other.reporters.append(_frames(frames))
    other.step(4)
    other.reporters.pop().close()
    size = _torn(frames)
    refused(ProtonationReporter(frames, 5, append=True), "is a frame log")
    assert os.path.getsize(frames) == size

    # A protonation log of other residues, torn likewise.
    states = tmp_path / "other.pro"
    other.reporters.append(ProtonationReporter(states, 2))
    other.step(4)
    other.reporters.pop().close()
    size = _torn(states)
    refused(ProtonationReporter(states, 5, append=True), "other titratable residues")
    refused(_frames(states, append=True), "is not a frame log")
    assert os.path.getsize(states) == size

    # A container with a format this version does not write is not taken for a protonation log.
    from protonica.io import CpHMDLogWriter
    strange = tmp_path / "strange.pro"
    CpHMDLogWriter.create(str(strange), {**readHeader(str(states)), "format": "CpHMD_something_else_v7"}).close()
    refused(ProtonationReporter(strange, 5, append=True), "has the format 'CpHMD_something_else_v7'")


def test_a_log_that_is_continued_loses_only_a_record_that_was_cut_short(tmp_path):
    path = tmp_path / "states.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(path, 5))
    sim.run(15)
    sim.reporters.pop().close()
    _torn(path)                                            # the record of step 15, half written
    assert [step for step, _, _ in _recorded(path)] == [5, 10]
    sim.reporters.append(ProtonationReporter(path, 5, append=True))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # the simulation is past the log's end
        sim.run(5)
    assert [step for step, _, _ in _recorded(path)] == [5, 10, 20]


def test_two_reporters_on_one_log_are_stopped_before_they_overwrite_each_other(tmp_path):
    # Each writer has its own place in the file, so a second one would write over the first one's
    # records. The first record that would do so is refused, and the log on disk stays whole.
    path = tmp_path / "states.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters += [ProtonationReporter(path, 5), ProtonationReporter(path, 10)]
    # Two new ones: the second finds the log the first has just started, and does not empty it.
    with pytest.raises(FileExistsError, match=r"A file stands at '.*states.pro', where this reporter is to start "
                                              r"its protonation log, and it has come there since the reporter "
                                              r"was made \(which removed what stood there then\): another "
                                              r"reporter given the same file") as refused:
        sim.run(40)
    assert "changed its directory" not in str(refused.value)         # the path is absolute
    assert sim.currentStep == 0 and _recorded(path) == []
    del sim.reporters[1]
    sim.run(10)                                            # the first is none the worse for it
    assert [step for step, _, _ in _recorded(path)] == [5, 10]

    # Nor does one that was made before the other wrote, and is asked only after it.
    late = tmp_path / "late.pro"
    sim = _verbs_simulation(titrationInterval=5)
    early, waiting = ProtonationReporter(late, 5), _frames(late)
    sim.reporters.append(early)
    sim.run(10)
    sim.reporters.append(waiting)
    with pytest.raises(FileExistsError, match="A file stands at '.*late.pro', where this reporter is to start "
                                              "its frame log"):
        sim.run(5)
    assert waiting.writer is None and [step for step, _, _ in _recorded(late)] == [5, 10]

    # One that is appended to a log while another still writes it.
    live = tmp_path / "live.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(live, 5))
    sim.run(10)
    sim.reporters.append(ProtonationReporter(live, 5, append=True))
    with pytest.raises(RuntimeError, match="Two writers on one log"):
        sim.run(10)
    assert [step for step, _, _ in _recorded(live)] == [5, 10, 15]

    # A reporter that is kept but no longer writes is in nobody's way: the one after it continues
    # the log, and a third starts it anew while both are still open.
    idle = tmp_path / "idle.pro"
    sim = _verbs_simulation(titrationInterval=5)
    first = ProtonationReporter(idle, 5)
    sim.reporters.append(first)
    sim.run(10)
    second = ProtonationReporter(idle, 5, append=True)
    sim.reporters[:] = [second]
    sim.run(10)
    assert first.writer is not None and [step for step, _, _ in _recorded(idle)] == [5, 10, 15, 20]
    sim.reporters[:] = [ProtonationReporter(idle, 5)]
    sim.run(10)
    assert second.writer is not None and [step for step, _, _ in _recorded(idle)] == [25, 30]


def test_a_simulation_set_back_with_the_log_open_is_told_that_steps_are_in_it_twice(tmp_path):
    path = tmp_path / "states.pro"
    sim = _verbs_simulation(titrationInterval=5)
    reporter = ProtonationReporter(path, 5)
    sim.reporters.append(reporter)
    sim.run(10)
    sim.saveCheckpoint(str(tmp_path / "at10.chk"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # in order: nothing to say
        sim.run(10)
    sim.loadCheckpoint(str(tmp_path / "at10.chk"))         # back to step 10, the reporter still open
    with pytest.warns(UserWarning, match="holds a record at step 20.*writes one at step 15") as caught:
        sim.run(10)
    told = [warning for warning in caught if "holds a record" in str(warning.message)]
    assert len(told) == 1                                  # once, at the first of them
    assert [step for step, _, _ in _recorded(path)] == [5, 10, 15, 20, 15, 20]
    sim.loadCheckpoint(str(tmp_path / "at10.chk"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # said once for a log: it is no series any more
        sim.run(5)

    # Set back by less than an interval, the next record falls on the step of the last one.
    between = tmp_path / "between.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(between, 5))
    sim.run(8)
    sim.saveCheckpoint(str(tmp_path / "at8.chk"))
    sim.run(4)                                             # the record of step 10 is written
    sim.loadCheckpoint(str(tmp_path / "at8.chk"))
    with pytest.warns(UserWarning, match="holds a record at step 10.*writes one at step 10"):
        sim.run(2)
    assert [step for step, _, _ in _recorded(between)] == [5, 10, 10]

    # A log continued from an earlier point is told so when it is opened, and not a second time
    # at its first record.
    sim.reporters[:] = [ProtonationReporter(path, 5, append=True)]
    sim.loadCheckpoint(str(tmp_path / "at10.chk"))
    with pytest.warns(UserWarning) as caught:
        sim.run(5)
    assert [str(warning.message)[:40] for warning in caught
            if "a second time" in str(warning.message)] == [f"'{path}' ends with a record at step 15"[:40]]


def test_a_reporter_whose_log_was_replaced_or_removed_is_stopped(tmp_path):
    # A reporter made without append=True replaces the file, also one that another reporter still
    # writes. That one would go on writing into a file that has no name left, and lose its records.
    path = tmp_path / "states.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(path, 5))
    sim.run(10)
    second = ProtonationReporter(path, 5)                  # replaces the log the first has open
    sim.reporters.append(second)
    with pytest.raises(RuntimeError, match="states.pro' has been removed since this writer opened it"):
        sim.run(10)
    assert sim.currentStep == 15
    del sim.reporters[0]
    sim.run(5)                                             # the one that made the new log goes on
    assert [step for step, _, _ in _recorded(path)] == [20]

    # Removed from a shell under a running simulation.
    lone = tmp_path / "lone.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(lone, 5))
    sim.run(10)
    os.remove(lone)
    with pytest.raises(RuntimeError, match="leave the log of a running simulation where it is"):
        sim.run(5)
    assert not lone.exists()

    # Renamed, it is written on under its new name.
    moved = tmp_path / "moved.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(moved, 5))
    sim.run(5)
    os.rename(moved, tmp_path / "kept.pro")
    sim.run(5)
    assert [step for step, _, _ in _recorded(tmp_path / "kept.pro")] == [5, 10] and not moved.exists()


def test_a_warning_that_is_an_error_costs_no_record_and_is_given_once(tmp_path):
    # Where warnings are errors the run stops at the warning. What it says of is written by then,
    # and it is not said again when the run goes on.
    path = tmp_path / "states.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(path, 5))
    sim.run(10)
    sim.saveCheckpoint(str(tmp_path / "at10.chk"))
    sim.run(10)
    sim.loadCheckpoint(str(tmp_path / "at10.chk"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="writes one at step 15"):
            sim.run(10)
        assert sim.currentStep == 15 and [step for step, _, _ in _recorded(path)] == [5, 10, 15, 20, 15]
        sim.run(5)
        sim.loadCheckpoint(str(tmp_path / "at10.chk"))     # set back once more: it has been said
        sim.run(10)
    assert [step for step, _, _ in _recorded(path)] == [5, 10, 15, 20, 15, 20, 15, 20]

    # A log continued from an earlier point: the reporter is open when it has said so.
    sim.reporters.pop().close()
    again = ProtonationReporter(path, 5, append=True)
    sim.reporters.append(again)
    sim.loadCheckpoint(str(tmp_path / "at10.chk"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="ends with a record at step 20"):
            sim.run(5)
        assert again.writer is not None and sim.currentStep == 10
        sim.run(5)
    assert [step for step, _, _ in _recorded(path)][-1] == 15

    # A frame log that is filled up: likewise.
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    other = _simulation()
    other.pH = 3.0
    other.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    other.step(4)
    other.reporters.pop().close()
    other.reporters.append(app.XTCReporter(xtc, 2, append=True))
    other.step(2)                                          # a frame without a record
    del other.reporters[-1]
    filled = FrameLogReporter(app.XTCReporter(xtc, 2, append=True), log, append=True)
    other.reporters.append(filled)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="1 more frame"):
            other.step(2)
        assert filled.writer is not None and other.currentStep == 6
        other.step(2)
    filled.close()
    assert [r["step"] for r in loadLog(log)["records"]] == [2, 4, -1, 8]


def test_a_reporter_whose_log_could_not_be_started_may_be_asked_again(tmp_path, monkeypatch):
    # The header of a new log cannot be written once (a full disk). The file made for it is not
    # left behind, so the reporter is not refused for a file of its own when the run is tried again.
    import protonica.io as cph_io

    def full(handle):
        raise OSError(28, "No space left on device")

    for make in (lambda p: ProtonationReporter(p, 2), _frames):
        path = tmp_path / f"{make.__name__.strip('<>')}.pro"
        sim = _verbs_simulation(titrationInterval=5)
        sim.reporters.append(make(path))
        with monkeypatch.context() as patched:
            patched.setattr(cph_io, "_sync_file", full)
            with pytest.raises(OSError, match="No space left"):
                sim.run(4)
        assert sim.currentStep == 0 and not path.exists()
        # The header is written, and the log cannot be opened to write its records (no descriptor
        # is left): a log with a header and no writer is not left behind either.
        def none_left(cls, path, **options):
            raise OSError(24, "Too many open files")

        with monkeypatch.context() as patched:
            patched.setattr(cph_io.CpHMDLogWriter, "openExisting", classmethod(none_left))
            with pytest.raises(OSError, match="Too many open files"):
                sim.run(4)
        assert sim.currentStep == 0 and not path.exists()
        sim.run(4)
        assert [r["step"] for r in loadLog(str(path))["records"]] == [2, 4]


def test_a_file_in_the_way_of_a_relative_path_may_be_another_directorys(tmp_path, monkeypatch):
    # A relative path is read where the process is. A process that changed its directory after
    # the reporter was made finds there a file that no other reporter started: the message says
    # so, and the file is not written over.
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    there.mkdir()
    (there / "states.pro").write_bytes(b"of another run")
    monkeypatch.chdir(here)
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter("states.pro", 2))
    monkeypatch.chdir(there)
    with pytest.raises(FileExistsError, match="Or the process has changed its directory since the reporter was "
                                              "made: 'states.pro' is a relative path"):
        sim.run(4)
    assert sim.currentStep == 0 and (there / "states.pro").read_bytes() == b"of another run"
    monkeypatch.chdir(here)
    sim.run(4)                                             # where it was made, it starts its log
    assert [step for step, _, _ in _recorded("states.pro")] == [2, 4]


def test_a_reporter_lets_go_of_a_writer_whose_close_raises(tmp_path):
    # A writer that raises as it is closed is closed all the same. Kept by its reporter, it would
    # refuse every record of the next run as a closed writer.
    for make in (lambda p: ProtonationReporter(p, 2), _frames):
        path = tmp_path / f"{make.__name__.strip('<>')}.pro"
        sim = _verbs_simulation(titrationInterval=5)
        reporter = make(path)
        sim.reporters.append(reporter)
        sim.run(2)
        writer = reporter.writer
        closing = writer.close

        def failing():
            closing()
            raise RuntimeError("the log could not be closed")

        writer.close = failing
        with pytest.raises(RuntimeError, match="could not be closed"):
            reporter.close()
        assert reporter.writer is None and writer.closed
        writer.close = closing
        sim.run(2)                                         # reopened, the log is continued
        assert [r["step"] for r in loadLog(str(path))["records"]] == [2, 4]


def test_what_the_reporter_remembers_of_its_log_and_of_the_steps_it_saw(tmp_path):
    # The step of the last record of a log that is continued: a simulation set back behind it
    # later is told, though this reporter wrote none of those records.
    path = tmp_path / "states.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(path, 5))
    sim.run(20)
    sim.reporters.pop().close()
    continued = ProtonationReporter(path, 5, append=True, sync=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # at the log's end: nothing to say
        continued.describeNextReport(sim)
    assert continued.writer.sync is False                  # what it was made with reaches the log
    sim.reporters.append(continued)
    sim.currentStep = 10
    with pytest.warns(UserWarning, match="holds a record at step 20.*writes one at step 15"):
        sim.run(5)

    # A set back that the log holds nothing of is none: no record is written twice, and records
    # written by hand at one step afterwards are as quiet as they always are.
    quiet = tmp_path / "quiet.pro"
    sim = _verbs_simulation(titrationInterval=5)
    reporter = ProtonationReporter(quiet, 5)
    sim.reporters.append(reporter)
    sim.run(5)
    sim.step(2)
    sim.step(2)                                            # seen at step 7, now at 9
    sim.currentStep = 6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim.run(4)                                         # the record of step 10, the first of it
        for _ in range(2):
            sim.titrate()
            reporter.report(sim, sim.context.getState())
    assert [step for step, _, _ in _recorded(quiet)] == [5, 10, 10, 10]

    # The step of a record counts as seen: set back by less than an interval right after it,
    # before the simulation asks again, the next record is the second at its step.
    after = tmp_path / "after.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(after, 5))
    sim.run(10)
    sim.currentStep = 8
    with pytest.warns(UserWarning, match="holds a record at step 10.*writes one at step 10"):
        sim.run(2)

    # A frame log that is continued takes its reporter's sync as well.
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    other = _simulation()
    other.pH = 3.0
    other.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    other.step(2)
    other.reporters.pop().close()
    for sync in (False, True):
        frames = FrameLogReporter(app.XTCReporter(xtc, 2, append=True), log, append=True, sync=sync)
        frames.describeNextReport(other)
        assert frames.writer.sync is sync
        frames.close()


def test_the_warnings_of_a_reporter_point_at_the_line_that_ran_the_simulation(tmp_path):
    # Not at a line of OpenMM's, through which a reporter is called, nor at one of this package's
    # (which this file is part of: the lines that run the simulation are given another file's name).
    script = str(tmp_path / "script.py")
    path = tmp_path / "states.pro"
    sim = _verbs_simulation(titrationInterval=5)
    sim.reporters.append(ProtonationReporter(path, 5))
    sim.run(10)
    sim.saveCheckpoint(str(tmp_path / "at10.chk"))
    sim.run(10)

    def told(line):
        """Run ``sim.run(5)`` as line ``line`` of the script, and return where its warnings point."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            exec(compile("\n" * (line - 1) + "sim.run(5)\n", script, "exec"), {"sim": sim})
        return [(warning.filename, warning.lineno) for warning in caught
                if "a second time" in str(warning.message)]

    sim.loadCheckpoint(str(tmp_path / "at10.chk"))         # set back with the log open
    assert told(7) == [(script, 7)]
    sim.reporters[:] = [ProtonationReporter(path, 5, append=True)]
    sim.loadCheckpoint(str(tmp_path / "at10.chk"))         # and a log continued from an earlier point
    assert told(12) == [(script, 12)]

    # So does the warning of a frame log that is filled up.
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    other = _simulation()
    other.pH = 3.0
    other.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    other.step(4)
    other.reporters.pop().close()
    other.reporters.append(app.XTCReporter(xtc, 2, append=True))
    other.step(2)                                          # a frame without a record
    other.reporters[:] = [FrameLogReporter(app.XTCReporter(xtc, 2, append=True), log, append=True)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec(compile("\n" * 20 + "sim.step(2)\n", script, "exec"), {"sim": other})
    assert [(warning.filename, warning.lineno) for warning in caught
            if "more frame" in str(warning.message)] == [(script, 21)]

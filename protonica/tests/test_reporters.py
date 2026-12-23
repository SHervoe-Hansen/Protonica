"""
Tests for protonica.reporters: the frame log written beside a trajectory, and the protonation log.

A real constant-pH simulation of a model compound writes an XTC trajectory through a
FrameLogReporter. The log must then hold one record per frame with the step, pH and protonation
states the frame was sampled at, stay paired with the trajectory when a run is continued, and
never leave a frame behind whose pH is unknown without saying so. A ProtonationReporter writes
the same kind of record at an interval of steps: at a step with a sweep, what stood before it.
"""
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
from protonica.reporters import FrameLogReporter, ProtonationReporter
from protonica.tests.test_hybrid import _vacuum_compound
from protonica.tests.test_verbs import _simulation as _verbs_simulation

REFERENCE = mm.Platform.getPlatformByName("Reference")


def _simulation(res="AS4", seed=None):
    """ACE-<res>-NME in vacuum with the hybrid engine; AS4 titrates within a few sweeps around pH 4.
    With a ``seed`` the run repeats: the simulation's own random numbers and its starting velocities."""
    system, topology, positions, sites = _vacuum_compound(res)
    table = {"metadata": {"units": "kJ/mol"}, "residues": {res: {"default": -141.0}}}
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
    assert header["temperature_K"] == pytest.approx(298.15) or header["temperature_K"] > 0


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
    with pytest.warns(UserWarning, match="ends with a record at step 25.*continues from step 10"):
        sim.run(5)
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

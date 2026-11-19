"""
Tests for protonica.reporters: the frame log written beside a trajectory.

A real constant-pH simulation of a model compound writes an XTC trajectory through a
FrameLogReporter. The log must then hold one record per frame with the step, pH and protonation
states the frame was sampled at, stay paired with the trajectory when a run is continued, and
never leave a frame behind whose pH is unknown without saying so.
"""
import os

import pytest
import openmm as mm
from openmm import app

from protonica.cphsimulation import CpHSimulation
from protonica.demux import index_xtc
from protonica.hybrid import HybridGBOptions
from protonica.integrator import createCpHMDIntegrator
from protonica.io import FRAME_LOG_FORMAT, is_frame_log, is_void_record, load_log, read_header
from protonica.reporters import FrameLogReporter
from protonica.tests.test_hybrid import _vacuum_compound

REFERENCE = mm.Platform.getPlatformByName("Reference")
_TABLE = {"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": -141.0}}}


def _simulation():
    """ACE-AS4-NME in vacuum with the hybrid engine: titrates within a few sweeps around pH 4."""
    system, topology, positions, sites = _vacuum_compound("AS4")
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        hybrid=HybridGBOptions(relaxation_steps=2), reference_energies=_TABLE)
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(sim.temperature)
    return sim


def _states(sim):
    return {str(site.residue_index): int(site.current_state) for site in sim.titrationSites}


def test_every_frame_gets_a_record_of_what_it_was_sampled_at(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.setpH(4.0)
    initial = _states(sim)
    sim.openProtonationLog(str(tmp_path / "run.pro"), system_name="AS4 in vacuum",
                           ionic_strength_M=0.1, sync=False)
    reporter = FrameLogReporter(app.XTCReporter(xtc, 3), log)
    sim.reporters.append(reporter)
    sim.runCpHMD(4, 3)                       # frames at steps 3, 6, 9, 12, each before its sweep
    sim.setpH(5.5)
    sim.runCpHMD(2, 3)                       # and at 15, 18
    sim.closeProtonationLog()
    reporter.close()

    frames = load_log(log)
    sweeps = load_log(str(tmp_path / "run.pro"))
    records = frames["records"]
    assert len(index_xtc(xtc)) == len(records) == 6
    assert [r["step"] for r in records] == [3, 6, 9, 12, 15, 18]
    assert [r["time"] for r in records] == pytest.approx([0.002 * r["step"] for r in records])
    assert [r["pH"] for r in records] == [4.0] * 4 + [5.5] * 2
    # A frame is saved at the end of a cycle's MD, before the sweep that follows it: it holds the
    # states the MD ran in, which are those the sweep before left behind.
    assert records[0]["states"] == initial
    for frame, sweep in zip(records[1:], sweeps["records"]):
        assert frame["states"] == sweep["states"]

    # The header says what kind of log this is and otherwise matches the simulation's own log.
    assert frames["format"] == FRAME_LOG_FORMAT and is_frame_log(read_header(log))
    assert not is_frame_log(read_header(str(tmp_path / "run.pro")))
    for key in ("residues", "temperature_K", "system_name", "ionic_strength_M"):
        assert frames[key] == sweeps[key]


def test_a_new_reporter_starts_both_files_afresh(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.setpH(4.0)
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    sim.step(6)
    sim.reporters.pop().close()
    assert len(load_log(log)["records"]) == 3

    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    assert not os.path.exists(log)           # gone with the trajectory XTCReporter just emptied
    sim.step(2)
    sim.reporters.pop().close()
    assert len(index_xtc(xtc)) == len(load_log(log)["records"]) == 1


def test_append_continues_the_log_and_marks_frames_it_knows_nothing_about(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.setpH(3.0)
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    sim.step(6)
    sim.reporters.pop().close()

    # A run killed between a frame and its record leaves the trajectory one frame ahead.
    sim.reporters.append(app.XTCReporter(xtc, 2, append=True))
    sim.step(2)
    del sim.reporters[-1]
    assert len(index_xtc(xtc)) == 4 and len(load_log(log)["records"]) == 3

    sim.setpH(6.0)
    reporter = FrameLogReporter(app.XTCReporter(xtc, 2, append=True), log, append=True)
    sim.reporters.append(reporter)
    with pytest.warns(UserWarning, match="1 more frame"):
        sim.step(4)
    reporter.close()
    records = load_log(log)["records"]
    assert len(index_xtc(xtc)) == len(records) == 6
    assert [is_void_record(r) for r in records] == [False, False, False, True, False, False]
    assert [r["step"] for r in records] == [2, 4, 6, -1, 10, 12]
    assert [r["pH"] for r in records[4:]] == [6.0, 6.0]

    # Closed and used again, a reporter carries on rather than starting over.
    sim.step(2)
    reporter.close()
    assert [r["step"] for r in load_log(log)["records"]][-1] == 14


def test_append_refuses_a_trajectory_that_does_not_fit_its_log(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.setpH(3.0)
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    sim.step(6)
    sim.reporters.pop().close()
    index = index_xtc(xtc)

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

    # And a sweep log is not a frame log.
    sim.openProtonationLog(str(tmp_path / "sweeps.pro"), sync=False)
    sim.closeProtonationLog()
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2, append=True),
                                          str(tmp_path / "sweeps.pro"), append=True))
    with pytest.raises(ValueError, match="not a frame log"):
        sim.step(2)


def test_no_frame_is_written_while_the_ph_is_unknown(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()                       # setpH() not called
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log))
    with pytest.raises(AttributeError, match="pH has not been set"):
        sim.step(2)
    assert len(index_xtc(xtc)) == 0 and not os.path.exists(log)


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

"""
Tests for protonica.reporters: the frame log written beside a trajectory.

A real constant-pH simulation of a model compound writes an XTC trajectory through a
FrameLogReporter. The log must then hold one record per frame with the step, pH and protonation
states the frame was sampled at, stay paired with the trajectory when a run is continued, and
never leave a frame behind whose pH is unknown without saying so.
"""
import os
import struct
import warnings

import pytest
import openmm as mm
from openmm import app

from protonica.cphsimulation import CpHSimulation
from protonica.demux import indexXTC
from protonica.hybrid import HybridGBOptions
from protonica.integrator import createCpHMDIntegrator
from protonica.io import FRAME_LOG_FORMAT, isFrameLog, isVoidRecord, loadLog, readHeader
from protonica.reporters import FrameLogReporter
from protonica.tests.test_hybrid import _vacuum_compound

REFERENCE = mm.Platform.getPlatformByName("Reference")


def _simulation(res="AS4"):
    """ACE-<res>-NME in vacuum with the hybrid engine; AS4 titrates within a few sweeps around pH 4."""
    system, topology, positions, sites = _vacuum_compound(res)
    table = {"metadata": {"units": "kJ/mol"}, "residues": {res: {"default": -141.0}}}
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        hybrid=HybridGBOptions(relaxationSteps=2), referenceEnergies=table)
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(sim.temperature)
    return sim


def _states(sim):
    return {str(site.residueIndex): int(site.currentState) for site in sim.titrationSites}


def _dcd_frames(path):
    """The frame count a DCD file's header holds, kept up to date by OpenMM's writer."""
    with open(path, "rb") as handle:
        return struct.unpack("<i", handle.read(12)[8:12])[0]


def test_every_frame_gets_a_record_of_what_it_was_sampled_at(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.pH = 4.0
    initial = _states(sim)
    sim.openProtonationLog(str(tmp_path / "run.pro"), systemName="AS4 in vacuum",
                           ionicStrength=0.1, sync=False)
    reporter = FrameLogReporter(app.XTCReporter(xtc, 3), log)
    sim.reporters.append(reporter)
    sim.runCpHMD(4, 3)                       # frames at steps 3, 6, 9, 12, each before its sweep
    sim.pH = 5.5
    sim.runCpHMD(2, 3)                       # and at 15, 18
    sim.closeProtonationLog()
    reporter.close()

    frames = loadLog(log)
    sweeps = loadLog(str(tmp_path / "run.pro"))
    records = frames["records"]
    assert len(indexXTC(xtc)) == len(records) == 6
    assert [r["step"] for r in records] == [3, 6, 9, 12, 15, 18]
    assert [r["time"] for r in records] == pytest.approx([0.002 * r["step"] for r in records])
    assert [r["pH"] for r in records] == [4.0] * 4 + [5.5] * 2
    # A frame is saved at the end of a cycle's MD, before the sweep that follows it: it holds the
    # states the MD ran in, which are those the sweep before left behind.
    assert records[0]["states"] == initial
    for frame, sweep in zip(records[1:], sweeps["records"]):
        assert frame["states"] == sweep["states"]

    # The header says what kind of log this is and otherwise matches the simulation's own log.
    assert frames["format"] == FRAME_LOG_FORMAT and isFrameLog(readHeader(log))
    assert not isFrameLog(readHeader(str(tmp_path / "run.pro")))
    for key in ("residues", "temperature_K", "system_name", "ionic_strength_M"):
        assert frames[key] == sweeps[key]


def test_the_header_is_taken_from_the_arguments_or_the_open_sweep_log(tmp_path):
    xtc, log = str(tmp_path / "run.xtc"), str(tmp_path / "run.frames.pro")
    sim = _simulation()
    sim.pH = 4.0
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log, sync=True))
    sim.step(2)
    sim.reporters.pop().close()
    header = readHeader(log)                 # no sweep log open: the defaults
    assert header["system_name"] == "Protonica" and header["ionic_strength_M"] == 0.0
    assert isFrameLog(header) and len(loadLog(log)["records"]) == 1

    sim.openProtonationLog(str(tmp_path / "run.pro"), systemName="AS4 in vacuum",
                           ionicStrength=0.15, sync=False)
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2), log, systemName="frames",
                                          ionicStrength=0.3))
    sim.step(2)
    sim.reporters.pop().close()
    sim.closeProtonationLog()
    header = readHeader(log)                 # the arguments win over the open sweep log
    assert header["system_name"] == "frames" and header["ionic_strength_M"] == 0.3
    assert header["residues"] == readHeader(str(tmp_path / "run.pro"))["residues"]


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

    # And a sweep log is not a frame log.
    sim.openProtonationLog(str(tmp_path / "sweeps.pro"), sync=False)
    sim.closeProtonationLog()
    sim.reporters.append(FrameLogReporter(app.XTCReporter(xtc, 2, append=True),
                                          str(tmp_path / "sweeps.pro"), append=True))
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

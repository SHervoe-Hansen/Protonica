"""
Tests for OpenCpH.io (the crash-safe protonation-state log) and its wiring into
CpHSimulation.

Two layers:

* io.py directly -- header/record round-trip through both the dict and dense-list state
  forms, streaming vs. eager reads, and the crash-recovery guarantee (a torn trailing
  record is truncated on reopen, and appending resumes cleanly).
* the simulation wiring -- ``openProtonationLog`` builds the header from the titratable
  sites (name / chain / resSeq / possible_states, with a topology-less fallback), and one
  record is appended per completed ``run_ncmc_stage`` sweep (suppressible, and a no-op when
  no log is attached), with step / time / pH read from the running context.
"""
import os

import pytest
import openmm as mm
import openmm.app as app
from openmm import unit as u

from OpenCpH.io import (
    CpHMDLogWriter,
    load_log,
    iter_records,
    read_header,
    REC_MAGIC,
    U64,
)
from OpenCpH.cphsimulation import CpHSimulation
from OpenCpH.integrator import createCpHMDIntegrator
from OpenCpH.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite
from OpenCpH.moves import Scheduler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _atom(name, index, charge, sigma=0.3, epsilon=0.5):
    return Atom(name, index, NonBondedParams(charge, sigma, epsilon))


def _header(**overrides):
    """A minimal, valid CpHMDLogWriter header with two residues (2- and 3-state)."""
    header = {
        "format": "CpHMD_protonation_states_v1",
        "system_name": "test_system",
        "temperature_K": 300.0,
        "ionic_strength_M": 0.15,
        "residues": {
            "0": {"name": "AS4", "chain": "A", "resSeq": 10, "possible_states": [0, 1]},
            "1": {"name": "HIP", "chain": "A", "resSeq": 20, "possible_states": [0, 1, 2]},
        },
    }
    header.update(overrides)
    return header


# ---------------------------------------------------------------------------
# io.py directly: round-trip and recovery
# ---------------------------------------------------------------------------

def test_io_roundtrip_dict_and_list_states(tmp_path):
    path = str(tmp_path / "states.logbin")

    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=0.5, pH=7.0, states={"0": 1, "1": 2})   # dict form
        log.append(step=2, time=1.0, pH=7.0, states=[0, 1])             # dense-list form

    decoded = load_log(path, states_as_dict=True)

    # Header round-trips verbatim.
    assert decoded["system_name"] == "test_system"
    assert decoded["temperature_K"] == pytest.approx(300.0)
    assert decoded["ionic_strength_M"] == pytest.approx(0.15)
    assert set(decoded["residues"]) == {"0", "1"}

    records = decoded["records"]
    assert [r["step"] for r in records] == [1, 2]
    assert [r["time"] for r in records] == [pytest.approx(0.5), pytest.approx(1.0)]
    # dict form preserved as-is; dense list mapped back onto the header residue order.
    assert records[0]["states"] == {"0": 1, "1": 2}
    assert records[1]["states"] == {"0": 0, "1": 1}


def test_io_possible_states_and_metadata_roundtrip(tmp_path):
    path = str(tmp_path / "hdr.logbin")
    CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False).close()

    header = read_header(path)
    assert header["residues"]["0"]["possible_states"] == [0, 1]
    assert header["residues"]["1"]["possible_states"] == [0, 1, 2]
    assert header["residues"]["1"]["name"] == "HIP"
    assert header["residues"]["1"]["resSeq"] == 20
    assert header["residues"]["0"]["chain"] == "A"


def test_io_iter_records_streams_same_as_load(tmp_path):
    path = str(tmp_path / "stream.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        for i in range(5):
            log.append(step=i, time=float(i), pH=6.0, states=[i % 2, i % 3])

    streamed = list(iter_records(path, states_as_dict=False))
    assert [r["step"] for r in streamed] == [0, 1, 2, 3, 4]
    assert [r["states"] for r in streamed] == [[0, 0], [1, 1], [0, 2], [1, 0], [0, 1]]


def test_io_crash_recovery_truncates_partial_record(tmp_path):
    """A torn trailing frame (writer died mid-append) is dropped on reopen, and the log
    stays appendable -- the crash-safety contract the simulation relies on."""
    path = str(tmp_path / "torn.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[1, 2])
        log.append(step=2, time=2.0, pH=7.0, states=[0, 0])

    # Simulate a crash mid-write: a record magic + length, then bytes that stop before the
    # DONE commit marker. Recovery must discard exactly this partial frame.
    with open(path, "ab") as f:
        f.write(REC_MAGIC)
        f.write(U64.pack(999))          # plausible header, but the payload never completes
        f.write(b"\x00" * 4)

    torn_size = os.path.getsize(path)

    # Reopen with recovery: the partial frame is truncated, and the two committed records
    # survive. A fresh append then lands cleanly after them.
    with CpHMDLogWriter.open_existing(path, sync=False, recover=True) as log:
        assert os.path.getsize(path) < torn_size          # partial frame was truncated
        log.append(step=3, time=3.0, pH=7.0, states=[1, 1])

    records = load_log(path, states_as_dict=False)["records"]
    assert [r["step"] for r in records] == [1, 2, 3]
    assert records[-1]["states"] == [1, 1]


# ---------------------------------------------------------------------------
# Simulation fixtures
# ---------------------------------------------------------------------------

def _live_single_site(pH=7.0):
    """One AS4-like site (2 states) + a water, real topology, on the Reference platform --
    the same shape proven end-to-end in test_ncmc, so run_ncmc_stage really switches."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(3):                                      # OD1, HD11, water O
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)

    top = app.Topology()
    chain = top.addChain(id="A")
    res = top.addResidue("AS4", chain, id="10")
    top.addAtom("OD1", app.element.oxygen, res)
    top.addAtom("HD11", app.element.hydrogen, res)
    hoh = top.addResidue("HOH", chain, id="11")
    top.addAtom("O", app.element.oxygen, hoh)

    site = TitrationSite(
        residue_index=0, residue_name="AS4", current_state=0,
        protonation_states=[
            ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], proton_count=0),
            ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], proton_count=1),
        ],
    )
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site],
                        mm.Platform.getPlatformByName("Reference"),
                        scheduler=Scheduler(pair_probability=0.0))
    sim.setpH(pH)
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 7)
    return sim


def _two_site_header_sim():
    """Two titratable residues with different state counts (2 and 3), real topology, so the
    header exercises multi-residue metadata and possible_states. Never swept, so the made-up
    3-state residue needs no pKa data."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(6):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)

    top = app.Topology()
    chain = top.addChain(id="B")
    as4 = top.addResidue("AS4", chain, id="7")
    top.addAtom("OD1", app.element.oxygen, as4)
    top.addAtom("HD11", app.element.hydrogen, as4)
    his = top.addResidue("HIP", chain, id="42")
    top.addAtom("ND1", app.element.nitrogen, his)
    top.addAtom("HD1", app.element.hydrogen, his)
    top.addAtom("NE2", app.element.nitrogen, his)
    top.addAtom("HE2", app.element.hydrogen, his)

    as4_site = TitrationSite(
        residue_index=0, residue_name="AS4", current_state=0,
        protonation_states=[
            ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], proton_count=0),
            ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], proton_count=1),
        ],
    )
    his_site = TitrationSite(
        residue_index=1, residue_name="HIP", current_state=2,
        protonation_states=[
            ProtonationState(atoms=[_atom("ND1", 2, -0.5), _atom("HD1", 3, 0.0),
                                    _atom("NE2", 4, -0.5), _atom("HE2", 5, 0.4)], proton_count=1),
            ProtonationState(atoms=[_atom("ND1", 2, -0.5), _atom("HD1", 3, 0.4),
                                    _atom("NE2", 4, -0.5), _atom("HE2", 5, 0.0)], proton_count=1),
            ProtonationState(atoms=[_atom("ND1", 2, -0.5), _atom("HD1", 3, 0.4),
                                    _atom("NE2", 4, -0.5), _atom("HE2", 5, 0.4)], proton_count=2),
        ],
    )
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [as4_site, his_site],
                        mm.Platform.getPlatformByName("Reference"),
                        scheduler=Scheduler(pair_probability=0.0))
    sim.context.setPositions([mm.Vec3(i, 0, 0) for i in range(6)] * u.nanometer)
    return sim


def _topology_less_sim(pH=7.0):
    """A topology-less CpHSimulation (residue_index used for the log's resSeq fallback)."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)
    site = TitrationSite(
        residue_index=5, residue_name="AS4", current_state=1,
        protonation_states=[
            ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], proton_count=0),
            ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], proton_count=1),
        ],
    )
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                        mm.Platform.getPlatformByName("Reference"),
                        scheduler=Scheduler(pair_probability=0.0))
    sim.setpH(pH)
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0)] * u.nanometer)
    return sim


# ---------------------------------------------------------------------------
# Simulation wiring: header construction
# ---------------------------------------------------------------------------

def test_open_log_builds_header_from_sites(tmp_path):
    sim = _two_site_header_sim()
    path = str(tmp_path / "run.logbin")
    sim.openProtonationLog(path, system_name="dipeptide", ionic_strength_M=0.1)
    sim.closeProtonationLog()

    header = read_header(path)
    assert header["system_name"] == "dipeptide"
    assert header["temperature_K"] == pytest.approx(298.15)   # createCpHMDIntegrator default
    assert header["ionic_strength_M"] == pytest.approx(0.1)

    residues = header["residues"]
    assert set(residues) == {"0", "1"}                        # keyed by residue_index
    assert residues["0"] == {"name": "AS4", "chain": "B", "resSeq": 7, "possible_states": [0, 1]}
    assert residues["1"] == {"name": "HIP", "chain": "B", "resSeq": 42, "possible_states": [0, 1, 2]}


def test_topology_less_header_falls_back_to_residue_index(tmp_path):
    sim = _topology_less_sim()
    path = str(tmp_path / "topo_less.logbin")
    sim.openProtonationLog(path)
    sim.closeProtonationLog()

    res = read_header(path)["residues"]["5"]                  # residue_index 5 -> key "5"
    assert res["chain"] == ""                                 # no topology -> empty chain
    assert res["resSeq"] == 5                                 # falls back to residue_index
    assert res["possible_states"] == [0, 1]


# ---------------------------------------------------------------------------
# Simulation wiring: one record per completed sweep
# ---------------------------------------------------------------------------

def test_run_ncmc_stage_appends_one_record_per_sweep(tmp_path):
    sim = _live_single_site(pH=7.0)
    path = str(tmp_path / "sweeps.logbin")
    sim.openProtonationLog(path, sync=False)

    n_sweeps = 6
    last_vec = None
    for _ in range(n_sweeps):
        last_vec = sim.titration.run_ncmc_stage()
    sim.closeProtonationLog()

    records = load_log(path, states_as_dict=True)["records"]
    assert len(records) == n_sweeps                           # exactly one line per sweep
    # Every record carries the pH it was sampled at and a valid AS4 state index.
    assert all(r["pH"] == pytest.approx(7.0) for r in records)
    assert all(r["states"]["0"] in (0, 1) for r in records)
    # The final logged state matches the sweep's returned vector (and the live bookkeeping).
    assert records[-1]["states"]["0"] == last_vec[0]
    assert records[-1]["states"]["0"] == sim.protonation.getStateVector()[0]


def test_record_step_defaults_to_md_clock(tmp_path):
    # step defaults to currentStep, which tracks structural MD only. With 10 MD steps
    # between outputs, the logged step advances by exactly 10 each time -- NCMC switching
    # in the sweep does not perturb it.
    sim = _live_single_site(pH=7.0)
    path = str(tmp_path / "mdclock.logbin")
    sim.openProtonationLog(path, sync=False)
    for _ in range(3):
        sim.step(10)                                         # structural MD between outputs
        sim.titration.run_ncmc_stage()
    sim.closeProtonationLog()

    steps = [r["step"] for r in load_log(path)["records"]]
    assert steps == [10, 20, 30]                             # advances only with MD, by 10


def test_ncmc_switch_does_not_advance_md_clock(tmp_path):
    # Regression: the NCMC switch snapshots and restores the context step count/time, so a
    # sweep that fires a real switch (previously +~140 steps) leaves the MD clock untouched.
    import random
    random.seed(7)                                           # this seed fires a real switch
    sim = _live_single_site(pH=7.0)
    assert sim.currentStep == 0
    path = str(tmp_path / "restored.logbin")
    sim.openProtonationLog(path, sync=False)
    sim.titration.run_ncmc_stage()
    sim.closeProtonationLog()

    assert sim.currentStep == 0                              # switch restored the clock
    assert load_log(path)["records"][0]["step"] == 0


def test_record_step_and_time_overridable(tmp_path):
    # A driver that wants a different step/time convention can pass them explicitly.
    sim = _live_single_site(pH=7.0)
    path = str(tmp_path / "explicit.logbin")
    sim.openProtonationLog(path, sync=False)
    sim.recordProtonationState(step=1000, time=12.5)
    sim.closeProtonationLog()

    rec = load_log(path)["records"][0]
    assert rec["step"] == 1000
    assert rec["time"] == pytest.approx(12.5)


def test_record_false_suppresses_append(tmp_path):
    sim = _live_single_site(pH=7.0)
    path = str(tmp_path / "suppressed.logbin")
    sim.openProtonationLog(path, sync=False)

    sim.titration.run_ncmc_stage(record=False)               # sweep runs, but nothing logged
    sim.closeProtonationLog()

    assert load_log(path)["records"] == []


def test_record_is_noop_without_open_log(tmp_path):
    sim = _live_single_site(pH=7.0)
    # No log attached: neither the explicit call nor a sweep should raise or write anything.
    assert sim.protonation_log is None
    sim.recordProtonationState()
    vec = sim.titration.run_ncmc_stage()
    assert len(vec) == 1
    assert not any(p.suffix == ".logbin" for p in tmp_path.iterdir())


def test_recorded_states_match_statevector_dict_keys(tmp_path):
    sim = _live_single_site(pH=7.0)
    path = str(tmp_path / "keys.logbin")
    sim.openProtonationLog(path, sync=False)
    sim.recordProtonationState()                             # record without a sweep
    sim.closeProtonationLog()

    rec = load_log(path, states_as_dict=True)["records"][0]
    # Keyed by str(residue_index); value is the site's live current_state.
    assert rec["states"] == {"0": sim.titrationSites[0].current_state}


def test_record_without_pH_raises(tmp_path):
    sim = _topology_less_sim()
    # Drop the pH the fixture set, to hit the "no pH" guard on recording.
    del sim.pH
    sim.openProtonationLog(str(tmp_path / "nopH.logbin"), sync=False)
    with pytest.raises(AttributeError):
        sim.recordProtonationState()
    sim.closeProtonationLog()


def test_close_log_is_idempotent(tmp_path):
    sim = _live_single_site(pH=7.0)
    sim.openProtonationLog(str(tmp_path / "close.logbin"), sync=False)
    assert sim.protonation_log is not None
    sim.closeProtonationLog()
    assert sim.protonation_log is None
    sim.closeProtonationLog()                                # second close is a safe no-op
    assert sim.protonation_log is None

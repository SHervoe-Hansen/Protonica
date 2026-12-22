"""
Restarting a constant-pH simulation from a saved state or a checkpoint.

A saved state holds every site's protonation state, in the global parameters the switches drive,
next to the coordinates. ``CpHSimulation.loadState`` and ``loadCheckpoint`` read those states back
into the sites' bookkeeping, keep what belongs to the simulation and not to the file (the freeze
mask, the switching program, the structural integrator as the current one), and refuse a file they
cannot continue from without changing anything. The base methods restore the Context alone, after
which the next ``runCpHMD`` puts every site back into the state the simulation was built in.

Because a load makes the Context's states the simulation's, a switch must never leave an undecided
move in the Context: the last tests interrupt one and check that it is rolled back.
"""
import itertools
import os
import warnings

import numpy as np
import openmm as mm
import pytest
from openmm import app, unit

from protonica.cphsimulation import CpHSimulation
from protonica.integrator import (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX, NCMC_MOBILE_VARIABLE,
                                  NCMC_STEPS_PER_SEGMENT_VARIABLE, createCpHMDIntegrator)
from protonica.io import load_log
from protonica.moves import Scheduler
from protonica.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite

REFERENCE = mm.Platform.getPlatformByName("Reference")
KINDS = ("state", "checkpoint")

# Reference energies for the hand-built sites below, so that no test depends on the shipped tables.
_GREF = {"metadata": {"units": "kJ/mol"},
         "residues": {"AS4": {"default": 0.0}, "HIP": {"HD1": 0.0, "HE2": 0.0}}}

# Six particles on a line, 0.4 nm apart: far enough for the Lennard-Jones spheres not to overlap.
_POSITIONS = [mm.Vec3(0.4 * i, 0.0, 0.0) for i in range(6)] * unit.nanometer


def _atom(name, index, charge):
    return Atom(name, index, NonBondedParams(charge, 0.3, 0.5))


def _sites(only_first=False):
    """A two-state acid (AS4) and a three-state histidine (HIP), bound to particles 0-1 and 2-4."""
    acid = TitrationSite(residue_index=0, residue_name="AS4", current_state=0, protonation_states=[
        ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], proton_count=0),
        ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], proton_count=1)])
    histidine = TitrationSite(residue_index=1, residue_name="HIP", current_state=0, protonation_states=[
        ProtonationState(atoms=[_atom("NE2", 2, -0.2), _atom("HD1", 3, 0.4), _atom("HE2", 4, 0.4)],
                         proton_count=2),
        ProtonationState(atoms=[_atom("NE2", 2, -0.5), _atom("HD1", 3, 0.4), _atom("HE2", 4, 0.0)],
                         proton_count=1),
        ProtonationState(atoms=[_atom("NE2", 2, -0.6), _atom("HD1", 3, 0.0), _atom("HE2", 4, 0.4)],
                         proton_count=1)])
    return [acid] if only_first else [acid, histidine]


def _pieces():
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(6):
        system.addParticle(12.0)
        nonbonded.addParticle(0.0, 0.3, 0.5)
    system.addForce(nonbonded)
    topology = app.Topology()
    chain = topology.addChain(id="A")
    acid = topology.addResidue("AS4", chain, id="1")
    topology.addAtom("OD1", app.element.oxygen, acid)
    topology.addAtom("HD11", app.element.hydrogen, acid)
    histidine = topology.addResidue("HIP", chain, id="2")
    topology.addAtom("NE2", app.element.nitrogen, histidine)
    topology.addAtom("HD1", app.element.hydrogen, histidine)
    topology.addAtom("HE2", app.element.hydrogen, histidine)
    water = topology.addResidue("HOH", chain, id="3")
    topology.addAtom("O", app.element.oxygen, water)
    return system, topology


def _simulation(states=None, only_first=False, **settings):
    """A runnable two-site simulation on the Reference platform, with a four-step switch."""
    system, topology = _pieces()
    sites = _sites(only_first)
    for site, state in zip(sites, states or []):
        site.current_state = state
    settings.setdefault("scheduler", Scheduler(pair_probability=0.0))
    settings.setdefault("perturbation_steps", 2)
    settings.setdefault("propagation_steps", 2)
    settings.setdefault("reference_energies", _GREF)
    simulation = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE, **settings)
    simulation.setpH(7.0)
    simulation.context.setPositions(_POSITIONS)
    simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, 11)
    return simulation


def _save(simulation, kind, directory, name="saved"):
    path = os.path.join(str(directory), f"{name}.{'xml' if kind == 'state' else 'chk'}")
    (simulation.saveState if kind == "state" else simulation.saveCheckpoint)(path)
    return path


def _load(simulation, kind, path):
    (simulation.loadState if kind == "state" else simulation.loadCheckpoint)(path)


def _energy(simulation):
    return simulation.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole)


def _globals(simulation):
    parameters = simulation.context.getParameters()
    return {name: parameters[name] for name in simulation._lambdas.names()}


def _fingerprint(simulation):
    """Everything a refused load must leave alone."""
    state = simulation.context.getState(getPositions=True, getVelocities=True)
    return (state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).tobytes(),
            state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond).tobytes(),
            simulation.currentStep, tuple(sorted(_globals(simulation).items())),
            tuple(simulation.protonation.getStateVector()))


def _mask(simulation):
    propagator = simulation.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    return "".join("M" if value.x > 0.5 else "F"
                   for value in propagator.getPerDofVariableByName(NCMC_MOBILE_VARIABLE))


# ---------------------------------------------------------------------------
# The states come back, into a fresh simulation and into the one that moved on
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("vector", list(itertools.product(range(2), range(3))))
def test_a_load_restores_the_protonation_states_into_a_fresh_simulation(tmp_path, kind, vector):
    saved = _simulation()
    saved.protonation.setStateVector(list(vector))
    saved.step(3)
    energy = _energy(saved)
    path = _save(saved, kind, tmp_path)

    fresh = _simulation()
    assert fresh.protonation.getStateVector() == [0, 0]
    _load(fresh, kind, path)
    assert fresh.protonation.getStateVector() == list(vector)
    assert fresh.protonation.getContextStateVector() == list(vector)
    assert fresh.currentStep == 3
    assert _energy(fresh) == pytest.approx(energy, abs=1e-9)

    # runCpHMD pushes the bookkeeping into the Context: that must no longer undo the load.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fresh.runCpHMD(0, 0)
    assert fresh.protonation.getContextStateVector() == list(vector)
    assert _energy(fresh) == pytest.approx(energy, abs=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_a_load_restores_the_protonation_states_into_the_simulation_that_moved_on(tmp_path, kind):
    simulation = _simulation()
    simulation.protonation.setStateVector([1, 2])
    simulation.step(3)
    energy = _energy(simulation)
    path = _save(simulation, kind, tmp_path)

    simulation.protonation.setStateVector([0, 1])
    simulation.step(2)
    _load(simulation, kind, path)
    simulation.runCpHMD(0, 0)
    assert simulation.protonation.getStateVector() == [1, 2]
    assert simulation.protonation.getContextStateVector() == [1, 2]
    assert _energy(simulation) == pytest.approx(energy, abs=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_the_first_sweep_after_a_load_starts_from_the_loaded_states(tmp_path, kind, monkeypatch):
    saved = _simulation()
    saved.protonation.setStateVector([1, 2])
    path = _save(saved, kind, tmp_path)

    fresh = _simulation()
    _load(fresh, kind, path)
    monkeypatch.setattr(fresh.titration, "_acceptMove", lambda *args, **kwargs: False)
    log = str(tmp_path / "states.pro")
    fresh.openProtonationLog(log, overwrite=True)
    assert fresh.runCpHMD(1, 2) == [1, 2]             # every move rejected: the loaded states stand
    fresh.closeProtonationLog()
    assert load_log(log)["records"][0]["states"] == {"0": 1, "1": 2}
    assert fresh.protonation.getTotalProtons() == 2   # what replica exchange reads


@pytest.mark.parametrize("kind", KINDS)
def test_a_load_accepts_an_open_file(tmp_path, kind):
    saved = _simulation()
    saved.protonation.setStateVector([1, 1])
    path = _save(saved, kind, tmp_path)
    fresh = _simulation()
    with open(path, "r" if kind == "state" else "rb") as handle:
        _load(fresh, kind, handle)
    assert fresh.protonation.getStateVector() == [1, 1]


def test_a_real_site_with_many_states_and_exceptions_round_trips(tmp_path):
    """Aspartate's five states with their scaled 1-4 exceptions: energy and state come back."""
    from protonica.tests.test_hybrid import _vacuum_compound

    def build():
        system, topology, positions, sites = _vacuum_compound("AS4")
        simulation = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                                   freeze=None, scheduler=Scheduler(pair_probability=0.0),
                                   perturbation_steps=2, propagation_steps=2)
        simulation.setpH(4.0)
        simulation.context.setPositions(positions)
        return simulation

    saved, fresh = build(), build()
    for kind in KINDS:
        for state in range(5):
            saved.protonation.setStateVector([state])
            energy = _energy(saved)
            _load(fresh, kind, _save(saved, kind, tmp_path))
            fresh.runCpHMD(0, 0)
            assert fresh.protonation.getStateVector() == [state]
            assert _energy(fresh) == pytest.approx(energy, abs=1e-8)


# ---------------------------------------------------------------------------
# A file that cannot be continued from is refused, and nothing changes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_a_file_between_two_states_is_refused_and_leaves_the_simulation_as_it_was(tmp_path, kind):
    window = _simulation()
    window.protonation.setStateVector([1, 2])
    window.step(4)
    window.context.setParameter("protonica_lambda_1_2", 0.4)      # a lambda window of site 1
    path = _save(window, kind, tmp_path)

    target = _simulation()
    target.protonation.setStateVector([0, 1])
    target.step(2)
    before = _fingerprint(target)
    with pytest.raises(ValueError, match=r"site 1 \(HIP, residue 1\) sits between two protonation states"):
        _load(target, kind, path)
    assert _fingerprint(target) == before

    # The base method still loads it as it is, and leaves the sites' states alone.
    (app.Simulation.loadState if kind == "state" else app.Simulation.loadCheckpoint)(target, path)
    assert target.context.getParameter("protonica_lambda_1_2") == 0.4
    assert target.protonation.getStateVector() == [0, 1]


@pytest.mark.parametrize("kind", KINDS)
def test_a_file_written_for_other_sites_is_refused(tmp_path, kind):
    one = _simulation(only_first=True)
    one.protonation.setStateVector([1])
    one.step(2)
    two = _simulation()
    two.protonation.setStateVector([1, 2])
    two.step(2)

    # Fewer sites in the file than in the simulation: without the check, site 1 would silently
    # keep whatever state the simulation happened to be in.
    target = _simulation()
    target.protonation.setStateVector([0, 1])
    before = _fingerprint(target)
    with pytest.raises(ValueError, match="other titration sites"):
        _load(target, kind, _save(one, kind, tmp_path, "one"))
    assert _fingerprint(target) == before

    # More sites in the file than in the simulation. A checkpoint loaded blindly would add the
    # other simulation's parameters to this Context for good, so it is read before it is loaded.
    target = _simulation(only_first=True)
    before = _fingerprint(target)
    with pytest.raises(ValueError, match="other titration sites"):
        _load(target, kind, _save(two, kind, tmp_path, "two"))
    assert _fingerprint(target) == before
    assert sorted(name for name in target.context.getParameters().keys()
                  if name.startswith("protonica_lambda_")) == ["protonica_lambda_0_1"]


def test_the_protonation_states_are_read_from_a_checkpoints_head(tmp_path):
    from protonica.cphsimulation import _checkpointParameters

    simulation = _simulation()
    simulation.protonation.setStateVector([1, 2])
    with open(_save(simulation, "checkpoint", tmp_path), "rb") as handle:
        data = handle.read()
    held = _checkpointParameters(data)
    parameters = simulation.context.getParameters()
    assert held == {name: parameters[name] for name in parameters.keys()}
    assert held["protonica_lambda_0_1"] == 1.0 and held["protonica_lambda_1_2"] == 1.0

    # Bytes that are not laid out as a checkpoint's head are reported as unreadable, not misread.
    assert _checkpointParameters(b"not a checkpoint") is None
    assert _checkpointParameters(data[:40]) is None


def test_a_checkpoint_of_unknown_layout_is_loaded_and_then_checked(tmp_path, monkeypatch):
    """If a later OpenMM lays the head out differently, the checkpoint is loaded to be read: the
    states still come back, and a checkpoint that cannot be continued from is still taken back."""
    import protonica.cphsimulation as module
    monkeypatch.setattr(module, "_checkpointParameters", lambda data: None)

    saved = _simulation()
    saved.protonation.setStateVector([1, 2])
    saved.step(3)
    fresh = _simulation()
    fresh.loadCheckpoint(_save(saved, "checkpoint", tmp_path))
    assert fresh.protonation.getStateVector() == fresh.protonation.getContextStateVector() == [1, 2]

    saved.context.setParameter("protonica_lambda_1_2", 0.4)
    between = _save(saved, "checkpoint", tmp_path, "between")
    one = _simulation(only_first=True)
    one.protonation.setStateVector([1])
    fewer = _save(one, "checkpoint", tmp_path, "fewer")
    for path, message in ((between, "between two protonation states"), (fewer, "other titration sites")):
        target = _simulation()
        target.protonation.setStateVector([0, 1])
        target.step(2)
        before = _fingerprint(target)
        with pytest.raises(ValueError, match=message):
            target.loadCheckpoint(path)
        assert _fingerprint(target) == before


def test_a_state_file_without_protonation_states_is_announced(tmp_path):
    simulation = _simulation()
    simulation.protonation.setStateVector([1, 2])
    other = _simulation()
    other.step(5)
    bare = other.context.getState(getPositions=True, getVelocities=True)   # no parameters
    path = str(tmp_path / "bare.xml")
    with open(path, "w") as handle:
        handle.write(mm.XmlSerializer.serialize(bare))

    with pytest.warns(UserWarning, match="holds no protonation states"):
        simulation.loadState(path)
    assert simulation.currentStep == 5                              # the rest was loaded
    assert simulation.protonation.getStateVector() == [1, 2]        # and the sites kept theirs
    assert simulation.protonation.getContextStateVector() == [1, 2]


# ---------------------------------------------------------------------------
# What belongs to the simulation survives a load
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_a_load_keeps_the_freeze_mask_the_switch_program_and_the_structural_integrator(tmp_path, kind):
    # Written by a simulation that freezes nothing, runs another switch length, and happened to
    # have its propagator selected when it saved.
    writer = _simulation(freeze=None, propagation_steps=4)
    writer.protonation.setStateVector([1, 0])
    writer.compoundIntegrator.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
    path = _save(writer, kind, tmp_path)
    assert _mask(writer) == "MMMMMM"

    reader = _simulation()                                           # freeze="solute", 2 steps
    mask = _mask(reader)
    assert mask == "FFFFFM"
    _load(reader, kind, path)
    propagator = reader.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    assert _mask(reader) == mask
    assert propagator.getGlobalVariableByName(NCMC_STEPS_PER_SEGMENT_VARIABLE) == 2.0
    assert reader.compoundIntegrator.getCurrentIntegrator() == MD_INTEGRATOR_INDEX
    assert reader.protonation.getStateVector() == [1, 0]
    reader.runCpHMD(1, 2)                                            # and a sweep still runs


# ---------------------------------------------------------------------------
# Who wins: the last writer
# ---------------------------------------------------------------------------

def test_states_set_by_hand_and_states_loaded_last_writer_wins(tmp_path):
    saved = _simulation()
    saved.protonation.setStateVector([1, 2])
    path = _save(saved, "state", tmp_path)

    edited_first = _simulation()
    edited_first.titrationSites[0].current_state = 1
    edited_first.titrationSites[1].current_state = 1
    edited_first.loadState(path)
    edited_first.runCpHMD(0, 0)
    assert edited_first.protonation.getContextStateVector() == [1, 2]

    loaded_first = _simulation()
    loaded_first.loadState(path)
    loaded_first.titrationSites[0].current_state = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")                # an edit by hand is not a foreign Context
        loaded_first.runCpHMD(0, 0)
    assert loaded_first.protonation.getContextStateVector() == [0, 2]


def test_a_state_loaded_straight_into_the_context_is_reported_and_can_be_taken_over(tmp_path):
    saved = _simulation()
    saved.protonation.setStateVector([1, 2])
    state = saved.context.getState(getPositions=True, getVelocities=True, getParameters=True)

    # Context.setState bypasses CpHSimulation.loadState: the bookkeeping does not know.
    direct = _simulation()
    direct.context.setState(state)
    assert direct.protonation.getStateVector() == [0, 0]
    assert direct.protonation.getContextStateVector() == [1, 2]
    assert direct.protonation.getStatesSetOutside() == [1, 2]
    with pytest.warns(UserWarning, match="did not put there"):
        direct.runCpHMD(0, 0)                         # the simulation's own states win, loudly
    assert direct.protonation.getContextStateVector() == [0, 0]

    # pullCurrentState takes the Context's states over.
    pulled = _simulation()
    pulled.context.setState(state)
    assert pulled.protonation.pullCurrentState() == [1, 2]
    assert pulled.protonation.getStatesSetOutside() is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pulled.runCpHMD(0, 0)
    assert pulled.protonation.getStateVector() == pulled.protonation.getContextStateVector() == [1, 2]


def test_pulling_refuses_a_context_between_two_states():
    simulation = _simulation()
    simulation.context.setParameter("protonica_lambda_0_1", 0.25)
    with pytest.raises(ValueError, match="site 0 .*protonica_lambda_0_1 = 0.25"):
        simulation.protonation.pullCurrentState()
    assert simulation.protonation.getStateVector() == [0, 0]
    assert simulation.protonation.getStatesSetOutside() is None    # a lambda window is not a state


def test_a_reinitialized_context_is_put_back_on_the_simulations_states():
    """Context.reinitialize() resets the globals to the states of construction; the bookkeeping,
    which is right, must win (a rule that let the Context win at runCpHMD would fail here)."""
    simulation = _simulation()
    simulation.protonation.setStateVector([1, 2])
    simulation.context.reinitialize()
    simulation.context.setPositions(_POSITIONS)
    assert simulation.protonation.getContextStateVector() == [0, 0]
    with pytest.warns(UserWarning, match="did not put there"):
        simulation.runCpHMD(0, 0)
    assert simulation.protonation.getContextStateVector() == [1, 2]


# ---------------------------------------------------------------------------
# Checkpoints written by a reporter during a run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("write_state", [False, True])
def test_a_checkpoint_reporter_writes_files_a_run_continues_from(tmp_path, write_state):
    class Witness:
        """Notes the sites' states whenever the checkpoint reporter fires."""
        def __init__(self):
            self.seen = {}

        def describeNextReport(self, simulation):
            return (4 - simulation.currentStep % 4, False, False, False, False, None)

        def report(self, simulation, state):
            self.seen[simulation.currentStep] = (simulation.protonation.getStateVector(),
                                                 simulation.protonation.getContextStateVector())

    path = str(tmp_path / ("run.xml" if write_state else "run.chk"))
    running = _simulation()
    witness = Witness()
    running.reporters.append(witness)
    running.reporters.append(app.CheckpointReporter(path, 4, writeState=write_state))
    running.runCpHMD(3, 4)

    # Inside a run, a file is only ever written with the Context on the sites' states.
    assert sorted(witness.seen) == [4, 8, 12]
    assert all(book == context for book, context in witness.seen.values())

    fresh = _simulation()
    _load(fresh, "state" if write_state else "checkpoint", path)
    assert fresh.currentStep == 12
    assert fresh.protonation.getStateVector() == witness.seen[12][0]


# ---------------------------------------------------------------------------
# A switch that is interrupted leaves nothing undecided behind
# ---------------------------------------------------------------------------

def _positions(simulation):
    return simulation.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
        unit.nanometer)


def _one_move(simulation):
    """Force the acid's proposal to change state, so that a switch runs."""
    from protonica.moves import Proposal
    return Proposal(sites=[0], old_states=[simulation.titrationSites[0].current_state],
                    new_states=[1 - simulation.titrationSites[0].current_state])


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_an_error_between_the_switch_and_its_decision_rolls_the_move_back(error, monkeypatch):
    simulation = _simulation(freeze=None)
    simulation.runCpHMD(0, 0)
    before = _positions(simulation)

    def decide(*args, **kwargs):
        # The switch has run: the Context is in the proposed state, at moved coordinates.
        assert simulation.protonation.getContextStateVector() == [1, 0]
        raise error("stopped before the decision")

    monkeypatch.setattr(simulation.titration, "_acceptMove", decide)
    with pytest.raises(error):
        simulation.titration._run_proposal(_one_move(simulation))
    assert simulation.protonation.getStateVector() == [0, 0]
    assert simulation.protonation.getContextStateVector() == [0, 0]
    assert np.array_equal(_positions(simulation), before)
    assert simulation.compoundIntegrator.getCurrentIntegrator() == MD_INTEGRATOR_INDEX


def test_an_interrupt_inside_the_switch_rolls_the_move_back(monkeypatch):
    simulation = _simulation(freeze=None)
    simulation.runCpHMD(0, 0)
    before = _positions(simulation)
    driver = simulation.titration.ncmc_move.driver
    run = driver.run

    def interrupted(*args, **kwargs):
        run(*args, **kwargs)                          # the whole switch, then the interrupt lands
        raise KeyboardInterrupt

    monkeypatch.setattr(driver, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        simulation.titration._run_proposal(_one_move(simulation))
    assert simulation.protonation.getStateVector() == [0, 0]
    assert simulation.protonation.getContextStateVector() == [0, 0]
    assert np.array_equal(_positions(simulation), before)


@pytest.mark.parametrize("kind", KINDS)
def test_a_file_saved_after_an_interrupted_sweep_holds_the_last_decided_states(tmp_path, kind, monkeypatch):
    simulation = _simulation(freeze=None)
    simulation.protonation.setStateVector([0, 2])
    monkeypatch.setattr(simulation.titration, "_acceptMove",
                        lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        for _ in range(200):                          # a sweep may propose no change at all
            simulation.runCpHMD(1, 2)
    path = _save(simulation, kind, tmp_path)          # what a script does on its way out
    fresh = _simulation()
    _load(fresh, kind, path)
    assert fresh.protonation.getStateVector() == [0, 2]

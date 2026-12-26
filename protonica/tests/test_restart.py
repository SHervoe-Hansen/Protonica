"""
Restarting a constant-pH simulation from a saved state or a checkpoint.

A saved state holds every site's protonation state, in the global parameters the switches drive,
next to the coordinates. ``CpHSimulation.loadState`` and ``loadCheckpoint`` read those states back
into the sites' bookkeeping, keep what belongs to the simulation and not to the file (the freeze
mask, the switching program, the structural integrator as the current one), and refuse a file they
cannot continue from without changing anything. ``state=`` of the constructor starts a simulation
from such a file, and refuses one before the System is touched. The base methods restore the Context alone, after
which the next ``run`` or ``titrate`` puts every site back into the state the simulation was built in.

Because a load makes the Context's states the simulation's, a switch must never leave an undecided
move in the Context: the last tests interrupt one and check that it is rolled back.
"""
import io
import itertools
import os
import pathlib
import re
import struct
import warnings

import numpy as np
import openmm as mm
import pytest
from openmm import app, unit

from protonica import cphsimulation
from protonica.cphsimulation import CpHSimulation
from protonica.hybrid import HybridGBEngine
from protonica.integrator import (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX, NCMC_MOBILE_VARIABLE,
                                  NCMC_STEPS_PER_SEGMENT_VARIABLE, SEGMENT_ORDER_PERTURB_FIRST,
                                  createCpHMDIntegrator, setFrozenAtoms)
from protonica.io import loadLog
from protonica.moves import MoveSet
from protonica.offsets import SITES_PARAMETER
from protonica.reporters import ProtonationReporter
from protonica.titration import TitrationStatistics
from protonica.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite
from protonica.ncmc import NCMCEngine
from protonica.referenceenergies import ReferenceEnergies
from protonica.tests._one_water import bundledEnergies

REFERENCE = mm.Platform.getPlatformByName("Reference")
KINDS = ("state", "checkpoint")

# Reference energies for the hand-built sites below, so that no test depends on the shipped tables.
_GREF = ReferenceEnergies({"AS4": 0.0, "HIP": {"HD1": 0.0, "HE2": 0.0}})

# Six particles on a line, 0.4 nm apart: far enough for the Lennard-Jones spheres not to overlap.
_POSITIONS = [mm.Vec3(0.4 * i, 0.0, 0.0) for i in range(6)] * unit.nanometer


def _atom(name, index, charge):
    return Atom(name, index, NonBondedParams(charge, 0.3, 0.5))


def _sites(only_first=False):
    """A two-state acid (AS4) and a three-state histidine (HIP), bound to particles 0-1 and 2-4."""
    acid = TitrationSite(residueIndex=0, residueName="AS4", currentState=0, protonationStates=[
        ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], protonCount=0),
        ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], protonCount=1)])
    histidine = TitrationSite(residueIndex=1, residueName="HIP", currentState=0, protonationStates=[
        ProtonationState(atoms=[_atom("NE2", 2, -0.2), _atom("HD1", 3, 0.4), _atom("HE2", 4, 0.4)],
                         protonCount=2),
        ProtonationState(atoms=[_atom("NE2", 2, -0.5), _atom("HD1", 3, 0.4), _atom("HE2", 4, 0.0)],
                         protonCount=1),
        ProtonationState(atoms=[_atom("NE2", 2, -0.6), _atom("HD1", 3, 0.0), _atom("HE2", 4, 0.4)],
                         protonCount=1)])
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
    oxygen = topology.addAtom("OD1", app.element.oxygen, acid)
    topology.addBond(oxygen, topology.addAtom("HD11", app.element.hydrogen, acid))
    histidine = topology.addResidue("HIP", chain, id="2")
    nitrogen = topology.addAtom("NE2", app.element.nitrogen, histidine)
    topology.addBond(nitrogen, topology.addAtom("HD1", app.element.hydrogen, histidine))
    topology.addBond(nitrogen, topology.addAtom("HE2", app.element.hydrogen, histidine))
    water = topology.addResidue("HOH", chain, id="3")
    topology.addAtom("O", app.element.oxygen, water)
    return system, topology


def _built(topology, system, sites, positions=True, freeze="solute", propagationSteps=2, **settings):
    """The simulation of these tests: single-site moves and a short switch, two perturbation steps
    with ``propagationSteps`` of dynamics each, with the ``freeze`` selection held fixed."""
    settings.setdefault("moveSet", MoveSet(pairProbability=0.0))
    settings.setdefault("engine", NCMCEngine(perturbationSteps=2, propagationSteps=propagationSteps,
                                             freeze=freeze))
    settings.setdefault("referenceEnergies", _GREF)
    simulation = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE, **settings)
    simulation.pH = 7.0
    if positions:
        simulation.context.setPositions(_POSITIONS)
        simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, 11)
    return simulation


def _simulation(states=None, only_first=False, **settings):
    """A runnable two-site simulation on the Reference platform, with a four-step switch."""
    system, topology = _pieces()
    sites = _sites(only_first)
    for site, state in zip(sites, states or []):
        site.currentState = state
    return _built(topology, system, sites, **settings)


def _two_acids(order=(0, 1), residues=(0, 1)):
    """
    Two acids of the same shape, so that their globals have the same names whichever way round the
    sites are listed. ``order`` lists them; ``residues`` says which two of the three acids in the
    system (on particles 0-1, 2-3 and 4-5) they are.
    """
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(6):
        system.addParticle(12.0)
        nonbonded.addParticle(0.0, 0.3, 0.5)
    system.addForce(nonbonded)
    topology = app.Topology()
    chain = topology.addChain(id="A")
    for number in range(3):
        residue = topology.addResidue("AS4", chain, id=str(number + 1))
        topology.addAtom("OD1", app.element.oxygen, residue)
        topology.addAtom("HD11", app.element.hydrogen, residue)

    def acid(residueIndex):
        first = 2 * residueIndex
        return TitrationSite(
            residueIndex=residueIndex, residueName="AS4", currentState=0, protonationStates=[
                ProtonationState(atoms=[_atom("OD1", first, -0.8), _atom("HD11", first + 1, 0.0)],
                                 protonCount=0),
                ProtonationState(atoms=[_atom("OD1", first, -0.5), _atom("HD11", first + 1, 0.4)],
                                 protonCount=1)])

    return _built(topology, system, [acid(residues[index]) for index in order], freeze=None)


def _assembled():
    """A simulation on a compound integrator that its caller put together, and the propagator in it. (It
    has no freeze mask, so the simulation is made without a topology.)"""
    propagator = mm.CustomIntegrator(1 * unit.femtosecond)
    propagator.addGlobalVariable("visits", 0.0)
    propagator.addComputePerDof("v", "v+0.5*dt*f/m")
    propagator.addComputePerDof("x", "x+dt*v")
    propagator.addComputePerDof("v", "v+0.5*dt*f/m")
    propagator.addComputeGlobal("visits", "visits+1")
    compound = mm.CompoundIntegrator()
    compound.addIntegrator(mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond))
    compound.addIntegrator(propagator)
    system, _topology = _pieces()
    simulation = CpHSimulation(None, system, compound, _sites(), platform=REFERENCE, pH=7.0,
                               engine=NCMCEngine(perturbationSteps=2, propagationSteps=2, freeze=None),
                               moveSet=MoveSet(pairProbability=0.0), referenceEnergies=_GREF)
    simulation.context.setPositions(_POSITIONS)
    return simulation, simulation.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)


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
    parameters = simulation.context.getParameters()
    propagator = simulation.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    return (state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).tobytes(),
            state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond).tobytes(),
            simulation.currentStep, tuple(sorted((name, parameters[name]) for name in parameters.keys())),
            tuple(simulation.protonation.getStateVector()), tuple(simulation.protonation._written),
            _mask(simulation), simulation.compoundIntegrator.getCurrentIntegrator(),
            tuple((propagator.getGlobalVariableName(i), propagator.getGlobalVariable(i))
                  for i in range(propagator.getNumGlobalVariables())))


def _without(path, kind, names):
    """Rewrite a saved file without some of its global parameters, as a file that never had them."""
    if kind == "state":
        with open(path) as handle:
            xml = handle.read()
        for name in names:
            xml, found = re.subn(rf'\s{name}="[^"]*"', "", xml)
            assert found == 1
        with open(path, "w") as handle:
            handle.write(xml)
        return path
    with open(path, "rb") as handle:
        data = handle.read()

    def integer(offset):
        return struct.unpack_from("=i", data, offset)[0], offset + 4

    length, offset = integer(len(b"OpenMM Binary Checkpoint\n\x00"))
    _, offset = integer(offset + length)                 # past the platform's name: the particles
    counted_at = offset
    count, offset = integer(offset)
    kept = []
    for _ in range(count):
        start = offset
        length, offset = integer(offset)
        name = data[offset:offset + length].decode()
        offset += length + 8
        if name not in names:
            kept.append(data[start:offset])
    assert len(kept) == count - len(names)
    with open(path, "wb") as handle:
        handle.write(data[:counted_at] + struct.pack("=i", len(kept)) + b"".join(kept) + data[offset:])
    return path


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

    # run() pushes the bookkeeping into the Context: that must no longer undo the load.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fresh.run(0)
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
    simulation.run(0)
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
    states = ProtonationReporter(log, 2, sync=False)
    fresh.reporters.append(states)
    fresh.step(2)                                     # the record of the loaded states
    fresh.titrate()
    states.close()
    assert fresh.protonation.getStateVector() == [1, 2]   # every move rejected: the loaded states stand
    assert loadLog(log)["records"][0]["states"] == {"0": 1, "1": 2}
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
        simulation = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                                   engine=NCMCEngine(perturbationSteps=2, propagationSteps=2, freeze=None),
                                   moveSet=MoveSet(pairProbability=0.0),
                                   referenceEnergies=bundledEnergies())
        simulation.pH = 4.0
        simulation.context.setPositions(positions)
        return simulation

    saved, fresh = build(), build()
    for kind in KINDS:
        for state in range(5):
            saved.protonation.setStateVector([state])
            energy = _energy(saved)
            _load(fresh, kind, _save(saved, kind, tmp_path))
            fresh.run(0)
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
    with pytest.raises(ValueError, match=r"site 1, HIP \(residue index 1\), sits between two protonation states"):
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


@pytest.mark.parametrize("kind, readable", [("state", True), ("checkpoint", True), ("checkpoint", False)])
def test_a_file_for_sites_of_the_same_shape_is_told_apart(tmp_path, monkeypatch, kind, readable):
    """The globals are named by position, so two acids listed the other way round, or two other
    acids, have the very same names. The number saved beside them says whose states they are:
    without it the proton would be loaded onto another residue. ``readable=False`` is a checkpoint
    whose head cannot be read, which is loaded, looked at and taken back."""
    if not readable:
        import protonica.cphsimulation as module
        monkeypatch.setattr(module, "_checkpointParameters", lambda data: None)
    saved = _two_acids()
    saved.protonation.setStateVector([1, 0])                   # the proton on residue 0
    saved.step(2)
    path = _save(saved, kind, tmp_path)

    same = _two_acids()
    _load(same, kind, path)
    assert same.protonation.getStateVector() == same.protonation.getContextStateVector() == [1, 0]

    for other in (_two_acids(order=(1, 0)), _two_acids(residues=(0, 2))):
        other.protonation.setStateVector([0, 1])
        before = _fingerprint(other)
        with pytest.raises(ValueError, match="go by the same names"):     # said by the check itself
            _load(other, kind, path)
        assert _fingerprint(other) == before


@pytest.mark.parametrize("kind", KINDS)
def test_a_file_saved_before_the_sites_were_numbered_is_loaded(tmp_path, kind):
    saved = _simulation()
    saved.protonation.setStateVector([1, 2])
    saved.step(3)
    path = _without(_save(saved, kind, tmp_path), kind, [SITES_PARAMETER])
    fresh = _simulation()
    _load(fresh, kind, path)
    assert fresh.currentStep == 3
    assert fresh.protonation.getStateVector() == fresh.protonation.getContextStateVector() == [1, 2]
    assert fresh.context.getParameter(SITES_PARAMETER) == fresh._lambdas.identity()


@pytest.mark.parametrize("kind", KINDS)
def test_a_refused_file_leaves_a_context_without_positions_without_them(tmp_path, kind):
    """The file is checked before anything is loaded, the backup included: a Context that had no
    positions yet is not handed any by the way back."""
    one = _simulation(only_first=True)
    path = _save(one, kind, tmp_path)
    target = _simulation(positions=False)
    with pytest.raises(ValueError, match="other titration sites"):
        _load(target, kind, path)
    with pytest.raises(mm.OpenMMException, match="positions have not been set"):
        target.context.getState(getEnergy=True)


def _rewritten(path, old, new):
    """Change one place of a state file."""
    with open(path) as handle:
        xml = handle.read()
    assert xml.count(old) == 1
    with open(path, "w") as handle:
        handle.write(xml.replace(old, new))
    return path


def test_a_state_file_openmm_refuses_part_way_is_taken_back(tmp_path):
    """OpenMM sets the coordinates and the step count before it reaches the parameters of the
    integrators, here those of one integrator too few; the simulation is put back as it was. (Only a
    compound of the caller's own is handed any.)"""
    saved, _propagator = _assembled()
    saved.protonation.setStateVector([1, 2])
    saved.step(4)
    path = _rewritten(_save(saved, "state", tmp_path), "<IntegratorParameters/>", "")

    target, propagator = _assembled()
    target.protonation.setStateVector([0, 1])
    target.step(2)

    def held():
        state = target.context.getState(getPositions=True, getVelocities=True)
        return (state.getPositions(asNumpy=True)._value.tobytes(), state.getVelocities(asNumpy=True)._value.tobytes(),
                target.currentStep, target.protonation.getStateVector(), target.protonation.getContextStateVector(),
                propagator.getGlobalVariableByName("visits"))
    before = held()
    with pytest.raises(mm.OpenMMException, match="wrong number of integrators"):
        target.loadState(path)
    assert held() == before


# ---------------------------------------------------------------------------
# A file that a simulation with another engine or another switch program wrote
# ---------------------------------------------------------------------------

ENGINES = {
    "ncmc": lambda: NCMCEngine(perturbationSteps=2, propagationSteps=2, freeze="solute"),
    "ncmc, perturb first": lambda: NCMCEngine(perturbationSteps=3, propagationSteps=3, freeze=None,
                                              segmentOrder=SEGMENT_ORDER_PERTURB_FIRST),
    "ncmc, a step per call": lambda: NCMCEngine(perturbationSteps=2, propagationSteps=2, freeze="solute"),   # (see below)
    "hybrid": lambda: HybridGBEngine(relaxationSteps=2),
    "hybrid, no thermostat": lambda: HybridGBEngine(relaxationSteps=2, relaxationThermostat=False),
}


def _program(simulation):
    propagator = simulation.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    return {propagator.getGlobalVariableName(i): propagator.getGlobalVariable(i)
            for i in range(propagator.getNumGlobalVariables())}


@pytest.mark.parametrize("kind", KINDS + ("state=",))
@pytest.mark.parametrize("reader", ENGINES)
@pytest.mark.parametrize("writer", ENGINES)
def test_a_file_written_under_another_engine_or_program_is_loaded(tmp_path, monkeypatch, writer, reader, kind):
    """An equilibration with the hybrid engine that goes on with the other, or a run that moves from a
    CPU to a GPU: the propagators run different programs, with other variables, and a saved state names
    them. The program is the simulation's own; what the file is loaded for are the coordinates, the
    velocities, the step count and the protonation states."""
    def built(name, **settings):
        # The program of a System with virtual sites on a platform that places them late.
        monkeypatch.setattr(cphsimulation, "steppedSwitchNeeded",
                            lambda *arguments: name == "ncmc, a step per call")
        return _simulation(engine=ENGINES[name](), seed=7, **settings)

    saved = built(writer)
    saved.protonation.setStateVector([1, 2])
    saved.step(3)
    saved.titrate()
    states = saved.protonation.getStateVector()
    path = _save(saved, "state" if kind == "state=" else kind, tmp_path)

    if kind == "state=":
        program, mask = _program(built(reader)), _mask(built(reader))
        simulation = built(reader, state=path, positions=False)
    else:
        simulation = built(reader)
        program, mask = _program(simulation), _mask(simulation)
        _load(simulation, kind, path)
    assert np.array_equal(_positions(simulation), _positions(saved)) and simulation.currentStep == 3
    assert simulation.protonation.getStateVector() == simulation.protonation.getContextStateVector() == states
    assert _program(simulation) == program and _mask(simulation) == mask
    for _ in range(5):
        simulation.step(1)
        simulation.titrate()
    assert simulation.getTitrationStatistics().numAttempts > 2
    assert simulation.protonation.getStateVector() == simulation.protonation.getContextStateVector()


@pytest.mark.parametrize("opened", [None, "r", "rb"])
def test_a_state_that_is_loaded_as_a_checkpoint_is_told_apart(tmp_path, opened):
    simulation = _simulation(states=[1, 2])
    path = _save(simulation, "state", tmp_path)
    before = _fingerprint(simulation)
    with pytest.raises(ValueError, match=r"saved\.xml'.* is a state and not a checkpoint: loadState\(\) loads it"):
        if opened is None:
            simulation.loadCheckpoint(path)
        else:
            with open(path, opened) as handle:
                simulation.loadCheckpoint(handle)
    assert _fingerprint(simulation) == before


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


def test_a_checkpoint_that_breaks_off_in_its_head_is_refused_and_leaves_nothing_behind(tmp_path):
    """OpenMM refuses such a file as well, but reads the parameters first: where it breaks off within the
    name of one, the Context is left with a parameter of half a name, which it never loses again, and what
    is saved after that can be loaded by no other."""
    saved = _simulation(states=[1, 2])
    saved.step(3)
    with open(_save(saved, "checkpoint", tmp_path), "rb") as handle:
        data = handle.read()
    head = next(size for size in range(len(data)) if cphsimulation._checkpointParameters(data[:size]) is not None)
    simulation = _simulation(states=[1, 1])
    simulation.step(2)
    before = _fingerprint(simulation)
    # Wherever it breaks off, from the file with nothing in it to the one that lacks its head's last byte.
    for size in range(head):
        with pytest.raises(ValueError, match="is no checkpoint of this version of OpenMM, or it breaks off"):
            simulation.loadCheckpoint(io.BytesIO(data[:size]))
    assert _fingerprint(simulation) == before
    # The file is named, and what this simulation saves is loaded by another.
    cut = _written(tmp_path, data[:head - 1])
    with pytest.raises(ValueError, match=re.escape(f"'{cut}' is no checkpoint")):
        simulation.loadCheckpoint(cut)
    for kind in KINDS:
        other = _simulation()
        _load(other, kind, _save(simulation, kind, tmp_path, "after"))
        assert other.protonation.getStateVector() == [1, 1] and other.currentStep == 2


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


def _custom():
    integrator = mm.CustomIntegrator(1 * unit.femtosecond)
    integrator.addGlobalVariable("count", 3.0)
    integrator.addPerDofVariable("before", 1.0)
    integrator.addComputePerDof("x", "x+dt*v")
    return integrator


def _compound(*integrators):
    compound = mm.CompoundIntegrator()
    for integrator in integrators:
        compound.addIntegrator(integrator)
    return compound


@pytest.mark.parametrize("integrator", [
    lambda: mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond),
    lambda: mm.VerletIntegrator(1 * unit.femtosecond),
    lambda: mm.NoseHooverIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond), _custom,
    lambda: _compound(mm.VerletIntegrator(1 * unit.femtosecond), _custom()),
    lambda: _compound(_custom(), mm.VerletIntegrator(1 * unit.femtosecond), _custom()),
], ids=["LangevinMiddle", "Verlet", "NoseHoover", "Custom", "two in a compound", "three in a compound"])
@pytest.mark.parametrize("opened", [False, True], ids=["by its name", "as an open file"])
def test_a_state_that_a_plain_simulation_saved_is_loaded(tmp_path, integrator, opened):
    """The usual way into a constant-pH run: OpenMM alone equilibrates the system. ``saveState()`` writes
    the parameters of the integrator as well, and those of a single one stopped the compound of a
    constant-pH simulation."""
    system, topology = _pieces()
    plain = app.Simulation(topology, system, integrator(), REFERENCE)
    plain.context.setPositions(_POSITIONS)
    plain.context.setVelocitiesToTemperature(300 * unit.kelvin, 3)
    plain.step(5)
    path = str(tmp_path / "equilibrated.xml")
    plain.saveState(path)

    simulation = _simulation(states=[1, 2])
    mask = _mask(simulation)
    with pytest.warns(UserWarning, match=r"holds no protonation states .* every site keeps the state it has, \[1, 2\]"):
        if opened:
            with open(path) as handle:
                simulation.loadState(handle)
        else:
            simulation.loadState(path)
    saved, loaded = (one.context.getState(getPositions=True, getVelocities=True) for one in (plain, simulation))
    assert np.array_equal(loaded.getPositions(asNumpy=True)._value, saved.getPositions(asNumpy=True)._value)
    assert np.array_equal(loaded.getVelocities(asNumpy=True)._value, saved.getVelocities(asNumpy=True)._value)
    assert simulation.currentStep == 5 and loaded.getTime() == saved.getTime()
    assert simulation.protonation.getStateVector() == simulation.protonation.getContextStateVector() == [1, 2]
    assert _mask(simulation) == mask
    assert simulation.compoundIntegrator.getCurrentIntegrator() == MD_INTEGRATOR_INDEX
    simulation.run(2)
    simulation.titrate()


# ---------------------------------------------------------------------------
# A simulation that starts from a saved state (state= of the constructor)
# ---------------------------------------------------------------------------

def _started(state, system=None, **settings):
    """The simulation of these tests, built to start from ``state``."""
    pieces = _pieces()
    return _built(pieces[1], system or pieces[0], _sites(), positions=False, state=state, **settings)


def _plain(system=None, steps=5):
    """A plain OpenMM simulation of the same system, a few steps after its start."""
    pieces = _pieces()
    simulation = app.Simulation(pieces[1], system or pieces[0], mm.LangevinMiddleIntegrator(
        300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond), REFERENCE)
    simulation.context.setPositions(_POSITIONS)
    simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, 3)
    simulation.step(steps)
    return simulation


@pytest.mark.parametrize("given", ["name", "path", "opened"])
def test_a_simulation_starts_from_a_saved_state(tmp_path, given):
    saved = _simulation(propagationSteps=4, freeze=None)
    saved.setProtonationStates([1, 2])
    saved.step(7)
    name = _save(saved, "state", tmp_path)
    with open(name) as handle:
        started = _started({"name": name, "path": pathlib.Path(name), "opened": handle}[given])
    # As after loadState(), which is tested above: the file's coordinates, step and states, and the
    # freeze mask and the program of this simulation.
    loaded = _simulation()
    loaded.loadState(name)
    assert _fingerprint(started) == _fingerprint(loaded)
    assert started.currentStep == 7 and started.getProtonationStates() == [1, 2]
    assert started.context.getState().getTime() == saved.context.getState().getTime()
    assert _energy(started) == pytest.approx(_energy(saved), rel=1e-12)
    started.run(2)
    started.titrate()


def test_a_simulation_starts_from_the_state_of_a_plain_one(tmp_path):
    plain = _plain()
    path = str(tmp_path / "equilibrated.xml")
    plain.saveState(path)
    system, topology = _pieces()
    sites = _sites()
    sites[1].currentState = 2
    with pytest.warns(UserWarning, match=r"holds no protonation states .* every site keeps the state it has, \[0, 2\]"):
        started = _built(topology, system, sites, positions=False, state=path)
    states = [one.context.getState(getPositions=True, getVelocities=True) for one in (plain, started)]
    assert np.array_equal(*(state.getPositions(asNumpy=True)._value for state in states))
    assert np.array_equal(*(state.getVelocities(asNumpy=True)._value for state in states))
    assert started.currentStep == 5
    assert started.getProtonationStates() == started.protonation.getContextStateVector() == [0, 2]


@pytest.mark.parametrize("states, said", [([0, 0], False), ([0, 2], True), ([1, 0], True)])
def test_the_states_that_a_plain_simulation_ran_in_are_named_where_they_differ(tmp_path, states, said):
    """The System that createSystem() makes has every site in its first state, and the coordinates of a
    plain simulation of it are equilibrated in those. Which system it was the file does not tell, so
    the warning adds it where a site starts in another state, and only there."""
    path = str(tmp_path / "plain.xml")
    _plain().saveState(path)
    with pytest.warns(UserWarning, match="holds no protonation states") as caught:
        _simulation(states=states).loadState(path)
    warning, = caught
    assert str(warning.message).endswith(
        f"every site keeps the state it has, {states}." +
        (" (A plain simulation of the System that createSystem() makes runs with every site in state 0.)" if said else ""))


@pytest.mark.parametrize("integrator", [
    lambda: mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond), _custom,
], ids=["LangevinMiddle", "Custom"])
def test_a_plain_state_reaches_a_compound_that_the_caller_put_together(tmp_path, integrator):
    """What a compound of the caller's own is handed are the parameters of another compound, and never
    those of a single integrator."""
    system, topology = _pieces()
    plain = app.Simulation(topology, system, integrator(), REFERENCE)
    plain.context.setPositions(_POSITIONS)
    plain.step(5)
    path = str(tmp_path / "plain.xml")
    plain.saveState(path)
    simulation, propagator = _assembled()
    with pytest.warns(UserWarning, match="holds no protonation states"):
        simulation.loadState(path)
    assert np.array_equal(_positions(simulation), _positions(plain)) and simulation.currentStep == 5
    assert propagator.getGlobalVariableByName("visits") == 0.0


def _of_another_system(directory):
    system = mm.System()
    system.addParticle(1.0)
    simulation = app.Simulation(app.Topology(), system, mm.VerletIntegrator(0.001), REFERENCE)
    simulation.context.setPositions([mm.Vec3(0, 0, 0)])
    path = str(directory / "another.xml")
    simulation.saveState(path)
    return path


def _with_a_restraint(directory):
    system = _pieces()[0]
    restraint = mm.CustomExternalForce("k_restraint*x^2")
    restraint.addGlobalParameter("k_restraint", 5.0)
    restraint.addParticle(0)
    system.addForce(restraint)
    path = str(directory / "restrained.xml")
    _plain(system).saveState(path)
    return path


def _written(directory, content):
    path = directory / "file"
    path.write_bytes(content)
    return str(path)


def _broken_off(directory, before):
    """A state whose writing was stopped, just before the last ``before`` of the file."""
    text = pathlib.Path(_save(_simulation(), "state", directory)).read_text()
    return _written(directory, text[:text.rindex(before)].encode())


#: What a simulation cannot start from, how it is made, and what the error says.
UNFIT = {
    "missing": (lambda d: str(d / "nothing.xml"), FileNotFoundError, "nothing.xml"),
    "no state": (lambda d: _written(d, b"positions"), ValueError, r"file' holds no state that saveState\(\) wrote"),
    "no text": (lambda d: _written(d, b"\xff\x00\x80"), ValueError, r"file' holds no state that saveState\(\) wrote"),
    **{f"broken off before {tag}": (lambda d, tag=tag: _broken_off(d, tag), ValueError,
                                    "file' breaks off before the end of the state")
       for tag in ("<Position ", "<Velocities>", "<IntegratorParameters", "</IntegratorParameters>", "</State>")},
    "a System": (lambda d: _written(d, mm.XmlSerializer.serialize(_pieces()[0]).encode()), ValueError,
                 "holds a serialized System, and not a state"),
    "a checkpoint": (lambda d: _save(_simulation(), "checkpoint", d), ValueError,
                     r"saved\.chk' is a checkpoint and not a state: loadCheckpoint\(\) loads it"),
    "a State": (lambda d: _simulation().context.getState(getPositions=True), TypeError, "by the name of its file"),
    "another system": (_of_another_system, ValueError, "holds 1 particles, and the System has 6"),
    "other sites": (lambda d: _save(_simulation(only_first=True), "state", d), ValueError, "other titration sites"),
    "a restraint": (_with_a_restraint, ValueError, r"holds k_restraint, which no force of the System has"),
}


@pytest.mark.parametrize("unfit", UNFIT)
def test_what_a_simulation_cannot_start_from_is_refused_before_the_system_is_touched(tmp_path, unfit):
    made, error, message = UNFIT[unfit]
    state = made(tmp_path)
    system, topology = _pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(error, match=message):
        _started(state, system)
    assert mm.XmlSerializer.serialize(system) == untouched
    _built(topology, system, _sites())                      # so that the call can be made again
    # ... and loadState() refuses the same, and leaves the simulation as it was.
    simulation = _simulation(states=[1, 1])
    before = _fingerprint(simulation)
    with pytest.raises(error, match=message):
        simulation.loadState(state)
    assert _fingerprint(simulation) == before


def test_the_parameters_that_the_system_has_come_from_the_file(tmp_path):
    """A barostat names its own, and so does what a CustomCVForce has inside: no list of the forces'
    parameters has them."""
    def pieces(pressure, strength):
        system, _ = _pieces()
        system.setDefaultPeriodicBoxVectors([5, 0, 0], [0, 5, 0], [0, 0, 5])
        system.getForce(0).setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        system.addForce(mm.MonteCarloBarostat(pressure, 300.0))
        inner = mm.CustomBondForce("k_inner*r")
        inner.addGlobalParameter("k_inner", strength)
        inner.addBond(0, 5)
        collective = mm.CustomCVForce("q")
        collective.addCollectiveVariable("q", inner)
        system.addForce(collective)
        return system
    path = str(tmp_path / "npt.xml")
    _plain(pieces(2.0, 0.5)).saveState(path)
    with pytest.warns(UserWarning, match="holds no protonation states"):
        started = _started(path, pieces(1.0, 0.25))
    assert started.context.getParameter("MonteCarloPressure") == 2.0
    assert started.context.getParameter("k_inner") == 0.5


def test_a_checkpoint_of_a_system_with_a_barostat_is_refused_without_one(tmp_path):
    # OpenMM takes it, runs on, and hands the parameters on to every state that is saved from then on: none of
    # these can be loaded again, for no force of the System has them.
    def atPressure(pressure):
        system, topology = _pieces()
        system.setDefaultPeriodicBoxVectors([5, 0, 0], [0, 5, 0], [0, 0, 5])
        system.getForce(0).setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        system.addForce(mm.MonteCarloBarostat(pressure, 300.0))
        return _built(topology, system, _sites())
    path = _save(atPressure(1.0), "checkpoint", tmp_path)
    with_one = atPressure(2.0)
    with_one.loadCheckpoint(path)
    assert with_one.context.getParameter("MonteCarloPressure") == 1.0
    simulation = _simulation(states=[1, 1])
    before = _fingerprint(simulation)
    with pytest.raises(ValueError, match=r"saved\.chk' holds MonteCarloPressure, MonteCarloTemperature, which no force "
                                         r"of the System has \(.*add the force, or go on from a state \(saveState\)"):
        simulation.loadCheckpoint(path)
    assert _fingerprint(simulation) == before


def test_a_system_that_the_probe_cannot_take_is_left_to_openmm(tmp_path):
    from protonica.cphsimulation import _contextParameters
    system, _ = _pieces()
    system.addParticle(1.0)                                  # that the NonbondedForce does not have
    assert _contextParameters(system) is None
    path = _rewritten(_save(_simulation(), "state", tmp_path), "<Parameters ", '<Parameters another="1" ')
    with pytest.raises(mm.OpenMMException, match="NonbondedForce must have exactly as many particles"):
        xml = pathlib.Path(path).read_text().replace("<Positions>", '<Positions><Position x="0" y="0" z="0"/>', 1)
        _started(io.StringIO(xml.replace("<Velocities>", '<Velocities><Velocity x="0" y="0" z="0"/>', 1)), system)


def test_the_warning_of_a_state_without_states_names_the_line_that_loads_it(tmp_path):
    state = str(tmp_path / "plain.xml")
    _plain().saveState(state)
    simulation = _simulation()
    checkpoint = _without(_save(simulation, "checkpoint", tmp_path), "checkpoint",
                          simulation._lambdas.names() + [SITES_PARAMETER])
    for load in (lambda: simulation.loadState(state), lambda: simulation.loadCheckpoint(checkpoint),
                 lambda: CpHSimulation(None, _pieces()[0], createCpHMDIntegrator(), _sites(), platform=REFERENCE,
                                       moveSet=MoveSet(pairProbability=0.0), referenceEnergies=_GREF, state=state)):
        with pytest.warns(UserWarning, match="holds no protonation states") as caught:
            load()
        assert [warning.filename for warning in caught] == [__file__]


@pytest.mark.parametrize("kind", KINDS)
def test_a_path_object_does_for_the_name_of_a_file(tmp_path, kind):
    simulation = _simulation(states=[1, 2])
    path = tmp_path / "saved"
    (simulation.saveState if kind == "state" else simulation.saveCheckpoint)(path)
    simulation.setProtonationStates([0, 0])
    _load(simulation, kind, path)
    assert simulation.getProtonationStates() == [1, 2]


@pytest.mark.parametrize("kind, readable", [("state", True), ("checkpoint", True), ("checkpoint", False)])
def test_a_file_without_protonation_states_is_announced_before_it_is_loaded(tmp_path, monkeypatch,
                                                                             kind, readable):
    """A file of the same system that holds no states (and no number for its sites): the rest is
    loaded, the sites keep theirs, and the warning comes first, so that a run which turns warnings
    into errors is left as it was. ``readable=False`` is a checkpoint whose head cannot be read, which
    has to be loaded to be looked at and is taken back."""
    if not readable:
        import protonica.cphsimulation as module
        monkeypatch.setattr(module, "_checkpointParameters", lambda data: None)
    other = _simulation()
    other.step(5)
    path = _without(_save(other, kind, tmp_path), kind, other._lambdas.names() + [SITES_PARAMETER])

    simulation = _simulation()
    simulation.protonation.setStateVector([1, 2])
    before = _fingerprint(simulation)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="holds no protonation states"):
            _load(simulation, kind, path)
    assert _fingerprint(simulation) == before

    with pytest.warns(UserWarning, match="holds no protonation states"):
        _load(simulation, kind, path)
    assert simulation.currentStep == 5                              # the rest was loaded
    assert simulation.protonation.getStateVector() == [1, 2]        # and the sites kept theirs
    assert simulation.protonation.getContextStateVector() == [1, 2]
    assert simulation.context.getParameter(SITES_PARAMETER) == simulation._lambdas.identity()


@pytest.mark.parametrize("kind", KINDS)
def test_a_file_without_states_does_not_leave_another_simulations_number_behind(tmp_path, kind):
    """Such a file may still carry the number of the sites it was written for. The sites keep their
    states, so the Context must go on saying that they are this simulation's, or the next file
    this simulation saves would be refused by itself."""
    other = _two_acids(order=(1, 0))
    path = _without(_save(other, kind, tmp_path), kind, other._lambdas.names())
    simulation = _two_acids()
    simulation.protonation.setStateVector([1, 0])
    with pytest.warns(UserWarning, match="holds no protonation states"):
        _load(simulation, kind, path)
    assert simulation.context.getParameter(SITES_PARAMETER) == simulation._lambdas.identity()
    _load(simulation, kind, _save(simulation, kind, tmp_path, "again"))
    assert simulation.protonation.getStateVector() == [1, 0]


# ---------------------------------------------------------------------------
# What belongs to the simulation survives a load
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_a_load_keeps_the_freeze_mask_the_switch_program_and_the_structural_integrator(tmp_path, kind):
    # Written by a simulation that freezes nothing, runs another switch length, and happened to
    # have its propagator selected when it saved.
    writer = _simulation(freeze=None, propagationSteps=4)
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
    reader.step(2)
    reader.titrate()                                                 # and a sweep still runs


@pytest.mark.parametrize("kind", KINDS)
def test_a_load_gives_a_propagator_of_the_callers_own_the_variables_of_the_file(tmp_path, kind):
    """Nothing of such a propagator is the simulation's to keep, so the file's integrator parameters
    have to reach it."""
    simulation, propagator = _assembled()
    propagator.setGlobalVariableByName("visits", 7.0)
    path = _save(simulation, kind, tmp_path)
    simulation, propagator = _assembled()
    _load(simulation, kind, path)
    assert propagator.getGlobalVariableByName("visits") == 7.0


@pytest.mark.parametrize("kind", KINDS)
def test_a_load_keeps_a_freeze_mask_and_a_program_variable_set_after_construction(tmp_path, kind):
    """What a load keeps is what was in force just before it, not what the simulation was built
    with: a mask set later with the public call survives the simulation's own file and another's."""
    writer = _simulation(freeze=None, propagationSteps=4)
    writer.protonation.setStateVector([1, 0])
    foreign = _save(writer, kind, tmp_path, "foreign")

    simulation = _simulation()                                       # freeze="solute": FFFFFM
    propagator = simulation.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    setFrozenAtoms(propagator, [0, 1], 6)
    own = _save(simulation, kind, tmp_path, "own")
    setFrozenAtoms(propagator, [0, 1, 2], 6)                         # once more, after saving
    variables = {propagator.getGlobalVariableName(i): propagator.getGlobalVariable(i)
                 for i in range(propagator.getNumGlobalVariables())}
    for path in (own, foreign):
        _load(simulation, kind, path)
        assert _mask(simulation) == "FFFMMM"
        assert {propagator.getGlobalVariableName(i): propagator.getGlobalVariable(i)
                for i in range(propagator.getNumGlobalVariables())} == variables
    assert simulation.protonation.getStateVector() == [1, 0]
    simulation.step(2)
    simulation.titrate()                                             # and a sweep still runs


# ---------------------------------------------------------------------------
# Who wins: the last writer
# ---------------------------------------------------------------------------

def test_states_set_by_hand_and_states_loaded_last_writer_wins(tmp_path):
    saved = _simulation()
    saved.protonation.setStateVector([1, 2])
    path = _save(saved, "state", tmp_path)

    edited_first = _simulation()
    edited_first.titrationSites[0].currentState = 1
    edited_first.titrationSites[1].currentState = 1
    edited_first.loadState(path)
    edited_first.run(0)
    assert edited_first.protonation.getContextStateVector() == [1, 2]

    loaded_first = _simulation()
    loaded_first.loadState(path)
    loaded_first.titrationSites[0].currentState = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")                # an edit by hand is not a foreign Context
        loaded_first.run(0)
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
        direct.run(0)                         # the simulation's own states win, loudly
    assert direct.protonation.getContextStateVector() == [0, 0]

    # pullCurrentState takes the Context's states over.
    pulled = _simulation()
    pulled.context.setState(state)
    assert pulled.protonation.pullCurrentState() == [1, 2]
    assert pulled.protonation.getStatesSetOutside() is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pulled.run(0)
    assert pulled.protonation.getStateVector() == pulled.protonation.getContextStateVector() == [1, 2]


def test_pulling_refuses_the_states_of_other_sites():
    saved = _two_acids()
    saved.protonation.setStateVector([1, 0])
    state = saved.context.getState(getPositions=True, getVelocities=True, getParameters=True)

    swapped = _two_acids(order=(1, 0))
    swapped.context.setState(state)
    with pytest.raises(ValueError, match="other titration sites"):
        swapped.protonation.pullCurrentState()
    assert swapped.protonation.getStateVector() == [0, 0]
    with pytest.warns(UserWarning, match="did not put there"):
        swapped.run(0)                        # the simulation's own states win, loudly
    assert swapped.protonation.getContextStateVector() == [0, 0]
    # ... and the Context says again whose states it holds, so that what is saved now loads back.
    assert swapped.context.getParameter(SITES_PARAMETER) == swapped._lambdas.identity()
    # Also where a state was changed by hand, so that what is pushed is not what was written last.
    swapped.context.setState(state)
    swapped.titrationSites[1].currentState = 1
    swapped.protonation.pushCurrentState()
    assert swapped.context.getParameter(SITES_PARAMETER) == swapped._lambdas.identity()


def test_states_written_after_a_foreign_file_make_the_context_this_simulations_again(tmp_path):
    """The base class's method loads a file as it is, the number of its sites included. Once this
    simulation writes states of its own the Context is its own again, or the next file it saves
    would be refused, by itself."""
    saved = _two_acids()
    saved.protonation.setStateVector([1, 0])
    path = _save(saved, "state", tmp_path)

    swapped = _two_acids(order=(1, 0))
    app.Simulation.loadState(swapped, path)
    assert swapped.context.getParameter(SITES_PARAMETER) == saved._lambdas.identity()
    swapped.protonation.setStateVector([0, 1])
    swapped.step(2)
    for kind in KINDS:
        again = _save(swapped, kind, tmp_path, "again")
        _load(swapped, kind, again)
        fresh = _two_acids(order=(1, 0))
        _load(fresh, kind, again)
        assert fresh.protonation.getStateVector() == [0, 1]


def test_one_site_that_is_set_leaves_a_foreign_file_foreign_until_the_others_are():
    """The other site still holds a state that was another residue's: nothing may read it back as this
    simulation's, and nothing may save it as such."""
    saved = _two_acids()
    saved.setProtonationStates([1, 0])                                # the proton on residue 0
    swapped = _two_acids(order=(1, 0))
    swapped.context.setState(saved.context.getState(getPositions=True, getVelocities=True, getParameters=True))
    swapped.setProtonationState(1, 0)                                 # as the Context has it already
    with pytest.raises(ValueError, match="other titration sites"):
        swapped.protonation.pullCurrentState()
    assert swapped.context.getParameter(SITES_PARAMETER) == saved._lambdas.identity()
    swapped.setProtonationState(0, 1)
    assert swapped.context.getParameter(SITES_PARAMETER) == swapped._lambdas.identity()
    assert swapped.protonation.pullCurrentState() == [1, 0]


def test_a_push_makes_the_pushed_states_the_ones_the_controller_wrote():
    simulation = _simulation()
    simulation.titrationSites[0].currentState = 1    # by hand, as a script may
    assert simulation.protonation.getStatesSetOutside() is None    # the Context still holds [0, 0]
    simulation.protonation.pushCurrentState()
    assert simulation.protonation.getContextStateVector() == [1, 0]
    assert simulation.protonation.getStatesSetOutside() is None    # and now what was pushed


def test_pulling_refuses_a_context_between_two_states():
    simulation = _simulation()
    simulation.context.setParameter("protonica_lambda_0_1", 0.25)
    with pytest.raises(ValueError, match=r"state for site 0, AS4 \(residue index 0\): protonica_lambda_0_1 = 0\.25\. Its parameters"):
        simulation.protonation.pullCurrentState()
    assert simulation.protonation.getStateVector() == [0, 0]
    assert simulation.protonation.getStatesSetOutside() is None    # a lambda window is not a state


def test_a_reinitialized_context_is_put_back_on_the_simulations_states():
    """Context.reinitialize() resets the globals to the states of construction; the bookkeeping,
    which is right, must win (a rule that let the Context win at the next run would fail here)."""
    simulation = _simulation()
    simulation.protonation.setStateVector([1, 2])
    simulation.context.reinitialize()
    simulation.context.setPositions(_POSITIONS)
    assert simulation.protonation.getContextStateVector() == [0, 0]
    with pytest.warns(UserWarning, match="did not put there"):
        simulation.run(0)
    assert simulation.protonation.getContextStateVector() == [1, 2]


def test_a_reinitialized_context_holds_the_same_atoms_fixed():
    # What a switch holds fixed is a variable of the propagator, which reinitialize() resets to what it was
    # when the Context was made. With every atom mobile, a proton transfer would be proposed with one
    # probability before its switch and with another one after it, and nothing would tell.
    simulation = _simulation()
    propagator = simulation.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)

    def held():
        return {i for i, mobile in enumerate(propagator.getPerDofVariableByName("mobile")) if mobile[0] == 0}

    assert held() == set(simulation.frozenAtoms) != set()
    simulation.context.reinitialize()
    assert held() == set(simulation.frozenAtoms)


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
    running.titrationInterval = 4
    running.run(12)                                   # the reporters at 4, 8 and 12, each before its sweep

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
    return Proposal(sites=[0], oldStates=[simulation.titrationSites[0].currentState],
                    newStates=[1 - simulation.titrationSites[0].currentState])


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_an_error_between_the_switch_and_its_decision_rolls_the_move_back(error, monkeypatch):
    simulation = _simulation(freeze=None)
    simulation.run(0)
    before = _positions(simulation)

    def decide(*args, **kwargs):
        # The switch has run: the Context is in the proposed state, at moved coordinates.
        assert simulation.protonation.getContextStateVector() == [1, 0]
        raise error("stopped before the decision")

    monkeypatch.setattr(simulation.titration, "_acceptMove", decide)
    with pytest.raises(error):
        simulation.titration._run_proposal(_one_move(simulation))
    assert simulation.getTitrationStatistics() == TitrationStatistics()          # taken back, and not counted
    assert simulation.protonation.getStateVector() == [0, 0]
    assert simulation.protonation.getContextStateVector() == [0, 0]
    assert np.array_equal(_positions(simulation), before)
    assert simulation.compoundIntegrator.getCurrentIntegrator() == MD_INTEGRATOR_INDEX


def test_an_interrupt_inside_the_switch_rolls_the_move_back(monkeypatch):
    simulation = _simulation(freeze=None)
    simulation.run(0)
    before = _positions(simulation)
    driver = simulation.titration.ncmcMove.driver
    run = driver.run

    def interrupted(*args, **kwargs):
        run(*args, **kwargs)                          # the whole switch, then the interrupt lands
        raise KeyboardInterrupt

    monkeypatch.setattr(driver, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        simulation.titration._run_proposal(_one_move(simulation))
    assert simulation.getTitrationStatistics() == TitrationStatistics()
    assert simulation.protonation.getStateVector() == [0, 0]
    assert simulation.protonation.getContextStateVector() == [0, 0]
    assert np.array_equal(_positions(simulation), before)


def test_an_interrupt_while_the_switch_takes_over_the_velocities_puts_them_back(monkeypatch):
    """The first thing a switch changes is the velocities (a leapfrog integrator's are converted to
    synchronous ones); an interrupt right there is undone like one later in the switch."""
    simulation = _simulation(freeze=None)
    simulation.run(0)
    move = simulation.titration.ncmcMove
    assert move._converts()                           # or the test would have nothing to interrupt

    def velocities():
        return simulation.context.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
            unit.nanometer / unit.picosecond)

    before = velocities()
    set_velocities = move._set_velocities

    def interrupted(values):
        set_velocities(values)
        raise KeyboardInterrupt

    monkeypatch.setattr(move, "_set_velocities", interrupted)
    with pytest.raises(KeyboardInterrupt):
        simulation.titration._run_proposal(_one_move(simulation))
    assert np.array_equal(velocities(), before)
    assert simulation.protonation.getStateVector() == [0, 0]
    assert simulation.protonation.getContextStateVector() == [0, 0]


@pytest.mark.parametrize("make", [lambda: _simulation(freeze=None), lambda: _assembled()[0]],
                         ids=["one call", "segment by segment"])
def test_an_interrupt_as_the_switch_selects_its_integrator_selects_the_other_again(make, monkeypatch):
    """An interrupt that arrives as the switching integrator has just been selected: the dynamics that
    follow would otherwise run with it, and nothing would tell."""
    simulation = make()
    simulation.run(0)
    before = _positions(simulation)
    select, selected = mm.CompoundIntegrator.setCurrentIntegrator, []

    def interrupted(compound, index):
        select(compound, index)
        selected.append(index)
        if index == NCMC_INTEGRATOR_INDEX:
            raise KeyboardInterrupt

    monkeypatch.setattr(mm.CompoundIntegrator, "setCurrentIntegrator", interrupted)
    with pytest.raises(KeyboardInterrupt):
        simulation.titration._run_proposal(_one_move(simulation))
    assert selected[-2:] == [NCMC_INTEGRATOR_INDEX, MD_INTEGRATOR_INDEX]
    assert simulation.compoundIntegrator.getCurrentIntegrator() == MD_INTEGRATOR_INDEX
    assert simulation.protonation.getContextStateVector() == [0, 0]
    assert np.array_equal(_positions(simulation), before)


def test_an_interrupt_after_an_acceptance_was_carried_out_keeps_the_move(monkeypatch):
    """Once the accepted move is in the Context it is decided: an interrupt in the bookkeeping that
    follows finishes the bookkeeping, it does not take the move back."""
    simulation = _simulation(freeze=None)
    simulation.run(0)
    before = _positions(simulation)
    monkeypatch.setattr(simulation.titration, "_acceptMove", lambda *args, **kwargs: True)
    apply, calls = simulation.titration._applyProposal, []

    def interrupted(proposal):
        calls.append(proposal)
        if len(calls) == 1:
            raise KeyboardInterrupt
        apply(proposal)

    monkeypatch.setattr(simulation.titration, "_applyProposal", interrupted)
    with pytest.raises(KeyboardInterrupt):
        simulation.titration._run_proposal(_one_move(simulation))
    assert simulation.getTitrationStatistics() == TitrationStatistics(1, 1, 1)
    assert simulation.protonation.getStateVector() == [1, 0]
    assert simulation.protonation.getContextStateVector() == [1, 0]
    assert not np.array_equal(_positions(simulation), before)       # the end point of the switch


@pytest.mark.parametrize("kind", KINDS)
def test_a_file_saved_after_an_interrupted_sweep_holds_the_last_decided_states(tmp_path, kind, monkeypatch):
    simulation = _simulation(freeze=None)
    simulation.protonation.setStateVector([0, 2])
    monkeypatch.setattr(simulation.titration, "_acceptMove",
                        lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        for _ in range(200):                          # a sweep may propose no change at all
            simulation.step(2)
            simulation.titrate()
    path = _save(simulation, kind, tmp_path)          # what a script does on its way out
    fresh = _simulation()
    _load(fresh, kind, path)
    assert fresh.protonation.getStateVector() == [0, 2]

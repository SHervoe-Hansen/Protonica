"""
Restarting a constant-pH simulation from a saved state or a checkpoint.

A saved state holds the protonation state of every site, in the global parameters that the switches
drive, together with the coordinates. ``CpHSimulation.loadState`` and ``loadCheckpoint`` read these
states back into the bookkeeping of the sites. They keep what belongs to the simulation and not to
the file: the freeze mask, the switching program and the structural integrator as the current one.
They refuse a file that they cannot continue from, without changing anything. The ``state=``
argument of the constructor starts a simulation from such a file, and refuses one before the System
is touched. The base methods restore only the Context. The next ``run`` or ``titrate`` then puts
every site back into the state that the simulation was built in.

A load makes the states of the Context those of the simulation. A switch must therefore never leave
an undecided move in the Context. The last tests interrupt a switch and check that it is rolled
back.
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

# Reference energies for the hand-built sites below, so no test depends on the shipped tables.
_GREF = ReferenceEnergies({"AS4": 0.0, "HIP": {"HD1": 0.0, "HE2": 0.0}})

# Six particles on a line, 0.4 nm apart, so the Lennard-Jones spheres do not overlap.
_POSITIONS = [mm.Vec3(0.4 * i, 0.0, 0.0) for i in range(6)] * unit.nanometer


def _atom(name, index, charge):
    return Atom(name, index, NonBondedParams(charge, 0.3, 0.5))


def _sites(only_first=False):
    """Return a two-state acid (AS4) and a three-state histidine (HIP).

    The acid is bound to particles 0-1 and the histidine to particles 2-4."""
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
    """Return the simulation used by these tests.

    It has single-site moves and a short switch of two perturbation steps with ``propagationSteps``
    of dynamics each. The ``freeze`` selection is held fixed."""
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
    """Return a two-site simulation on the Reference platform that can run, with a four-step switch."""
    system, topology = _pieces()
    sites = _sites(only_first)
    for site, state in zip(sites, states or []):
        site.currentState = state
    return _built(topology, system, sites, **settings)


def _two_acids(order=(0, 1), residues=(0, 1)):
    """
    Return two acids of the same shape.

    Their globals have the same names in either order of the sites. ``order`` gives the order of the
    sites. ``residues`` selects two of the three acids of the system, which sit on particles 0-1,
    2-3 and 4-5.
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
    """Return a simulation on a compound integrator assembled by the user, and its propagator.

    The propagator has no freeze mask, so the simulation is created without a topology."""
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
    """Return everything that a refused load must leave unchanged."""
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
    """Remove some global parameters from a saved file, as if it never had them."""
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
    _, offset = integer(offset + length)                 # skip the platform name, then the particles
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
# The states are restored, in a new simulation and in the one that had moved on
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("vector", list(itertools.product(range(2), range(3))))
def test_load_restores_states_into_fresh_simulation(tmp_path, kind, vector):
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

    # run() writes the bookkeeping into the Context, which must not undo the load.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fresh.run(0)
    assert fresh.protonation.getContextStateVector() == list(vector)
    assert _energy(fresh) == pytest.approx(energy, abs=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_load_restores_states_after_further_moves(tmp_path, kind):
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
def test_first_sweep_after_load_starts_from_loaded_states(tmp_path, kind, monkeypatch):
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
    assert fresh.protonation.getStateVector() == [1, 2]   # every move is rejected, so the loaded states remain
    assert loadLog(log)["records"][0]["states"] == {"0": 1, "1": 2}
    assert fresh.protonation.getTotalProtons() == 2   # what replica exchange reads


@pytest.mark.parametrize("kind", KINDS)
def test_load_accepts_open_file(tmp_path, kind):
    saved = _simulation()
    saved.protonation.setStateVector([1, 1])
    path = _save(saved, kind, tmp_path)
    fresh = _simulation()
    with open(path, "r" if kind == "state" else "rb") as handle:
        _load(fresh, kind, handle)
    assert fresh.protonation.getStateVector() == [1, 1]


def test_site_with_many_states_and_exceptions_round_trips(tmp_path):
    """Check that the five states of aspartate, with scaled 1-4 exceptions, keep energy and state."""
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
def test_file_saved_between_states_is_refused(tmp_path, kind):
    window = _simulation()
    window.protonation.setStateVector([1, 2])
    window.step(4)
    window.context.setParameter("protonica_lambda_1_2", 0.4)      # a lambda window of site 1
    path = _save(window, kind, tmp_path)

    target = _simulation()
    target.protonation.setStateVector([0, 1])
    target.step(2)
    before = _fingerprint(target)
    with pytest.raises(ValueError, match=r"site 1, HIP \(residue index 1\), is between two protonation states"):
        _load(target, kind, path)
    assert _fingerprint(target) == before

    # The base method still loads the file as it is and does not change the states of the sites.
    (app.Simulation.loadState if kind == "state" else app.Simulation.loadCheckpoint)(target, path)
    assert target.context.getParameter("protonica_lambda_1_2") == 0.4
    assert target.protonation.getStateVector() == [0, 1]


@pytest.mark.parametrize("kind", KINDS)
def test_file_for_other_sites_is_refused(tmp_path, kind):
    one = _simulation(only_first=True)
    one.protonation.setStateVector([1])
    one.step(2)
    two = _simulation()
    two.protonation.setStateVector([1, 2])
    two.step(2)

    # The file has fewer sites than the simulation. Without the check, site 1 would silently keep
    # its current state.
    target = _simulation()
    target.protonation.setStateVector([0, 1])
    before = _fingerprint(target)
    with pytest.raises(ValueError, match="other titration sites"):
        _load(target, kind, _save(one, kind, tmp_path, "one"))
    assert _fingerprint(target) == before

    # The file has more sites than the simulation. Loading such a checkpoint directly would
    # permanently add the other simulation's parameters to this Context, so it is read before it is
    # loaded.
    target = _simulation(only_first=True)
    before = _fingerprint(target)
    with pytest.raises(ValueError, match="other titration sites"):
        _load(target, kind, _save(two, kind, tmp_path, "two"))
    assert _fingerprint(target) == before
    assert sorted(name for name in target.context.getParameters().keys()
                  if name.startswith("protonica_lambda_")) == ["protonica_lambda_0_1"]


@pytest.mark.parametrize("kind, readable", [("state", True), ("checkpoint", True), ("checkpoint", False)])
def test_file_for_same_shaped_sites_is_detected(tmp_path, monkeypatch, kind, readable):
    """Check that a file of sites of the same shape is recognized.

    The globals are named by position. Two acids listed in the other order, or two other acids, have
    the same names. A number saved with them identifies the sites. Without it the proton would be
    loaded onto another residue. With ``readable=False`` the head of the checkpoint cannot be read.
    The checkpoint is then loaded, inspected and undone."""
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
        with pytest.raises(ValueError, match="have the same names"):     # reported by the check itself
            _load(other, kind, path)
        assert _fingerprint(other) == before


@pytest.mark.parametrize("kind", KINDS)
def test_file_without_site_number_is_loaded(tmp_path, kind):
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
def test_refused_file_does_not_give_context_positions(tmp_path, kind):
    """Check that a refused file does not give positions to a Context without them.

    The file is checked before anything is loaded, also before the backup is made. A Context that
    had no positions does not get any when the load is undone."""
    one = _simulation(only_first=True)
    path = _save(one, kind, tmp_path)
    target = _simulation(positions=False)
    with pytest.raises(ValueError, match="other titration sites"):
        _load(target, kind, path)
    with pytest.raises(mm.OpenMMException, match="positions have not been set"):
        target.context.getState(getEnergy=True)


def _rewritten(path, old, new):
    """Change one part of a state file."""
    with open(path) as handle:
        xml = handle.read()
    assert xml.count(old) == 1
    with open(path, "w") as handle:
        handle.write(xml.replace(old, new))
    return path


def test_partly_loaded_state_file_is_rolled_back(tmp_path):
    """Check that a state file that OpenMM rejects part way is undone.

    OpenMM sets the coordinates and the step count before it reads the parameters of the
    integrators. Here these are for one integrator too few, and the simulation is restored. Only a
    compound assembled by the user receives such parameters."""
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
# A file written by a simulation with another engine or switch program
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
def test_file_from_another_engine_or_program_is_loaded(tmp_path, monkeypatch, writer, reader, kind):
    """Check that a file written with another engine or program is loaded.

    An equilibration with the hybrid engine may continue with the other one, or a run may move from
    a CPU to a GPU. The propagators then run different programs with different variables, which a
    saved state names. The program belongs to the simulation. From the file it takes the
    coordinates, velocities, step count and protonation states."""
    def built(name, **settings):
        # The program for a System with virtual sites on a platform that places them late.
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
def test_state_file_loaded_as_checkpoint_is_refused(tmp_path, opened):
    simulation = _simulation(states=[1, 2])
    path = _save(simulation, "state", tmp_path)
    before = _fingerprint(simulation)
    with pytest.raises(ValueError, match=r"saved\.xml'.*is a state and not a checkpoint\. Load it with loadState\(\)"):
        if opened is None:
            simulation.loadCheckpoint(path)
        else:
            with open(path, opened) as handle:
                simulation.loadCheckpoint(handle)
    assert _fingerprint(simulation) == before


def test_protonation_states_are_read_from_checkpoint_header(tmp_path):
    from protonica.cphsimulation import _checkpointParameters

    simulation = _simulation()
    simulation.protonation.setStateVector([1, 2])
    with open(_save(simulation, "checkpoint", tmp_path), "rb") as handle:
        data = handle.read()
    held = _checkpointParameters(data)
    parameters = simulation.context.getParameters()
    assert held == {name: parameters[name] for name in parameters.keys()}
    assert held["protonica_lambda_0_1"] == 1.0 and held["protonica_lambda_1_2"] == 1.0

    # Bytes without the layout of a checkpoint head are reported as unreadable and not misread.
    assert _checkpointParameters(b"not a checkpoint") is None
    assert _checkpointParameters(data[:40]) is None


def test_checkpoint_truncated_in_header_is_refused_cleanly(tmp_path):
    """Check that a checkpoint cut off in its head is refused without side effects.

    OpenMM also refuses such a file, but it reads the parameters first. If the file ends within a
    parameter name, the Context keeps a parameter with half a name permanently. States saved
    afterwards can then not be loaded by any other simulation."""
    saved = _simulation(states=[1, 2])
    saved.step(3)
    with open(_save(saved, "checkpoint", tmp_path), "rb") as handle:
        data = handle.read()
    head = next(size for size in range(len(data)) if cphsimulation._checkpointParameters(data[:size]) is not None)
    simulation = _simulation(states=[1, 1])
    simulation.step(2)
    before = _fingerprint(simulation)
    # Every cut-off point, from an empty file to a file that lacks only the last byte of its head.
    for size in range(head):
        with pytest.raises(ValueError, match="is not a checkpoint of this version of OpenMM, or it is incomplete"):
            simulation.loadCheckpoint(io.BytesIO(data[:size]))
    assert _fingerprint(simulation) == before
    # The error names the file, and another simulation can load what this one saves.
    cut = _written(tmp_path, data[:head - 1])
    with pytest.raises(ValueError, match=re.escape(f"'{cut}' is not a checkpoint")):
        simulation.loadCheckpoint(cut)
    for kind in KINDS:
        other = _simulation()
        _load(other, kind, _save(simulation, kind, tmp_path, "after"))
        assert other.protonation.getStateVector() == [1, 1] and other.currentStep == 2


def test_checkpoint_of_unknown_layout_is_checked_after_load(tmp_path, monkeypatch):
    """Check that a checkpoint of unknown layout is loaded and then checked.

    A later OpenMM may change the layout of the head. The checkpoint is then loaded in order to read
    it. The states are still restored, and a checkpoint that cannot be continued from is still
    undone."""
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


def test_state_file_without_protonation_states_warns(tmp_path):
    simulation = _simulation()
    simulation.protonation.setStateVector([1, 2])
    other = _simulation()
    other.step(5)
    bare = other.context.getState(getPositions=True, getVelocities=True)   # no parameters
    path = str(tmp_path / "bare.xml")
    with open(path, "w") as handle:
        handle.write(mm.XmlSerializer.serialize(bare))

    with pytest.warns(UserWarning, match="contains no protonation states"):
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
def test_state_saved_by_plain_simulation_is_loaded(tmp_path, integrator, opened):
    """Check that a state saved by a plain simulation is loaded.

    A common way to start a constant-pH run is to equilibrate the system with OpenMM alone.
    ``saveState()`` then also writes the parameters of the integrator. Those of a single integrator
    must not stop the compound of a constant-pH simulation."""
    system, topology = _pieces()
    plain = app.Simulation(topology, system, integrator(), REFERENCE)
    plain.context.setPositions(_POSITIONS)
    plain.context.setVelocitiesToTemperature(300 * unit.kelvin, 3)
    plain.step(5)
    path = str(tmp_path / "equilibrated.xml")
    plain.saveState(path)

    simulation = _simulation(states=[1, 2])
    mask = _mask(simulation)
    with pytest.warns(UserWarning, match=r"contains no protonation states.*every site keeps its current state, \[1, 2\]"):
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
# Starting a simulation from a saved state (the state= argument of the constructor)
# ---------------------------------------------------------------------------

def _started(state, system=None, **settings):
    """Return the simulation used by these tests, started from ``state``."""
    pieces = _pieces()
    return _built(pieces[1], system or pieces[0], _sites(), positions=False, state=state, **settings)


def _plain(system=None, steps=5):
    """Return a plain OpenMM simulation of the same system, a few steps after its start."""
    pieces = _pieces()
    simulation = app.Simulation(pieces[1], system or pieces[0], mm.LangevinMiddleIntegrator(
        300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond), REFERENCE)
    simulation.context.setPositions(_POSITIONS)
    simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, 3)
    simulation.step(steps)
    return simulation


@pytest.mark.parametrize("given", ["name", "path", "opened"])
def test_simulation_starts_from_saved_state(tmp_path, given):
    saved = _simulation(propagationSteps=4, freeze=None)
    saved.setProtonationStates([1, 2])
    saved.step(7)
    name = _save(saved, "state", tmp_path)
    with open(name) as handle:
        started = _started({"name": name, "path": pathlib.Path(name), "opened": handle}[given])
    # As after loadState(), tested above. The coordinates, step and states come from the file, the
    # freeze mask and program from this simulation.
    loaded = _simulation()
    loaded.loadState(name)
    assert _fingerprint(started) == _fingerprint(loaded)
    assert started.currentStep == 7 and started.getProtonationStates() == [1, 2]
    assert started.context.getState().getTime() == saved.context.getState().getTime()
    assert _energy(started) == pytest.approx(_energy(saved), rel=1e-12)
    started.run(2)
    started.titrate()


def test_simulation_starts_from_plain_simulation_state(tmp_path):
    plain = _plain()
    path = str(tmp_path / "equilibrated.xml")
    plain.saveState(path)
    system, topology = _pieces()
    sites = _sites()
    sites[1].currentState = 2
    with pytest.warns(UserWarning, match=r"contains no protonation states.*every site keeps its current state, \[0, 2\]"):
        started = _built(topology, system, sites, positions=False, state=path)
    states = [one.context.getState(getPositions=True, getVelocities=True) for one in (plain, started)]
    assert np.array_equal(*(state.getPositions(asNumpy=True)._value for state in states))
    assert np.array_equal(*(state.getVelocities(asNumpy=True)._value for state in states))
    assert started.currentStep == 5
    assert started.getProtonationStates() == started.protonation.getContextStateVector() == [0, 2]


@pytest.mark.parametrize("states, said", [([0, 0], False), ([0, 2], True), ([1, 0], True)])
def test_warning_names_plain_states_only_where_they_differ(tmp_path, states, said):
    """Check that the warning names the states of a plain simulation only where they differ.

    createSystem() gives a System with every site in its first state, and a plain simulation of it
    equilibrates the coordinates in these states. The file does not record which System was used.
    The warning therefore mentions this only where a site starts in another state."""
    path = str(tmp_path / "plain.xml")
    _plain().saveState(path)
    with pytest.warns(UserWarning, match="contains no protonation states") as caught:
        _simulation(states=states).loadState(path)
    warning, = caught
    assert str(warning.message).endswith(
        f"every site keeps its current state, {states}." +
        (" In an ordinary simulation of a System from createSystem(), every site is in state 0." if said else ""))


@pytest.mark.parametrize("integrator", [
    lambda: mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond), _custom,
], ids=["LangevinMiddle", "Custom"])
def test_plain_state_is_loaded_into_user_compound(tmp_path, integrator):
    """Check that a plain state loads into a compound assembled by the user.

    Such a compound receives only the parameters of another compound and never those of a single
    integrator."""
    system, topology = _pieces()
    plain = app.Simulation(topology, system, integrator(), REFERENCE)
    plain.context.setPositions(_POSITIONS)
    plain.step(5)
    path = str(tmp_path / "plain.xml")
    plain.saveState(path)
    simulation, propagator = _assembled()
    with pytest.warns(UserWarning, match="contains no protonation states"):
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
    """Return a state file whose writing stopped just before the last ``before`` in it."""
    text = pathlib.Path(_save(_simulation(), "state", directory)).read_text()
    return _written(directory, text[:text.rindex(before)].encode())


#: Files that a simulation cannot start from, how each is made and what the error says.
UNFIT = {
    "missing": (lambda d: str(d / "nothing.xml"), FileNotFoundError, "nothing.xml"),
    "no state": (lambda d: _written(d, b"positions"), ValueError, r"file' does not contain a state from saveState\(\)"),
    "no text": (lambda d: _written(d, b"\xff\x00\x80"), ValueError, r"file' does not contain a state from saveState\(\)"),
    **{f"broken off before {tag}": (lambda d, tag=tag: _broken_off(d, tag), ValueError,
                                    "file' ends in the middle of the state")
       for tag in ("<Position ", "<Velocities>", "<IntegratorParameters", "</IntegratorParameters>", "</State>")},
    "a System": (lambda d: _written(d, mm.XmlSerializer.serialize(_pieces()[0]).encode()), ValueError,
                 "contains a serialized System and not a state"),
    "a checkpoint": (lambda d: _save(_simulation(), "checkpoint", d), ValueError,
                     r"saved\.chk' is a checkpoint and not a state\. Load it with loadCheckpoint\(\)"),
    "a State": (lambda d: _simulation().context.getState(getPositions=True), TypeError, "as a file name"),
    "another system": (_of_another_system, ValueError, "contains 1 particles, but the System has 6"),
    "other sites": (lambda d: _save(_simulation(only_first=True), "state", d), ValueError, "other titration sites"),
    "a restraint": (_with_a_restraint, ValueError, "contains k_restraint, which no force of the System has"),
}


@pytest.mark.parametrize("unfit", UNFIT)
def test_unusable_start_state_is_refused(tmp_path, unfit):
    made, error, message = UNFIT[unfit]
    state = made(tmp_path)
    system, topology = _pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(error, match=message):
        _started(state, system)
    assert mm.XmlSerializer.serialize(system) == untouched
    _built(topology, system, _sites())                      # so that the call can be made again
    # loadState() also refuses it and leaves the simulation unchanged.
    simulation = _simulation(states=[1, 1])
    before = _fingerprint(simulation)
    with pytest.raises(error, match=message):
        simulation.loadState(state)
    assert _fingerprint(simulation) == before


def test_system_parameters_are_taken_from_file(tmp_path):
    """Check that the parameters of the system are taken from the file.

    A barostat names its own parameters, and so does the content of a CustomCVForce. No list of the
    forces' parameters contains them."""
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
    with pytest.warns(UserWarning, match="contains no protonation states"):
        started = _started(path, pieces(1.0, 0.25))
    assert started.context.getParameter("MonteCarloPressure") == 2.0
    assert started.context.getParameter("k_inner") == 0.5


def test_barostat_checkpoint_is_refused_without_barostat(tmp_path):
    # OpenMM accepts such parameters, runs on and writes them into every state saved afterwards. No
    # force of the System has them, so none of these states can be loaded again.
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
    with pytest.raises(ValueError, match=r"saved\.chk' contains MonteCarloPressure, MonteCarloTemperature, which no force of the System "
                                         r"has\..*Add the force, or continue from a state \(saveState\)"):
        simulation.loadCheckpoint(path)
    assert _fingerprint(simulation) == before


def test_invalid_system_error_is_left_to_openmm(tmp_path):
    from protonica.cphsimulation import _contextParameters
    system, _ = _pieces()
    system.addParticle(1.0)                                  # that the NonbondedForce does not have
    assert _contextParameters(system) is None
    path = _rewritten(_save(_simulation(), "state", tmp_path), "<Parameters ", '<Parameters another="1" ')
    with pytest.raises(mm.OpenMMException, match="NonbondedForce must have exactly as many particles"):
        xml = pathlib.Path(path).read_text().replace("<Positions>", '<Positions><Position x="0" y="0" z="0"/>', 1)
        _started(io.StringIO(xml.replace("<Velocities>", '<Velocities><Velocity x="0" y="0" z="0"/>', 1)), system)


def test_missing_states_warning_points_to_load_call(tmp_path):
    state = str(tmp_path / "plain.xml")
    _plain().saveState(state)
    simulation = _simulation()
    checkpoint = _without(_save(simulation, "checkpoint", tmp_path), "checkpoint",
                          simulation._lambdas.names() + [SITES_PARAMETER])
    for load in (lambda: simulation.loadState(state), lambda: simulation.loadCheckpoint(checkpoint),
                 lambda: CpHSimulation(None, _pieces()[0], createCpHMDIntegrator(), _sites(), platform=REFERENCE,
                                       moveSet=MoveSet(pairProbability=0.0), referenceEnergies=_GREF, state=state)):
        with pytest.warns(UserWarning, match="contains no protonation states") as caught:
            load()
        assert [warning.filename for warning in caught] == [__file__]


@pytest.mark.parametrize("kind", KINDS)
def test_path_object_is_accepted_as_file_name(tmp_path, kind):
    simulation = _simulation(states=[1, 2])
    path = tmp_path / "saved"
    (simulation.saveState if kind == "state" else simulation.saveCheckpoint)(path)
    simulation.setProtonationStates([0, 0])
    _load(simulation, kind, path)
    assert simulation.getProtonationStates() == [1, 2]


@pytest.mark.parametrize("kind, readable", [("state", True), ("checkpoint", True), ("checkpoint", False)])
def test_missing_states_warning_precedes_load(tmp_path, monkeypatch,
                                                                             kind, readable):
    """Check that a file without protonation states gives a warning before it is loaded.

    The file is of the same system but contains no states and no number for its sites. The rest is
    loaded and the sites keep their states. The warning comes first, so a run that turns warnings
    into errors stays unchanged. With ``readable=False`` the head of the checkpoint cannot be read.
    It then has to be loaded to be inspected, and the load is undone."""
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
        with pytest.raises(UserWarning, match="contains no protonation states"):
            _load(simulation, kind, path)
    assert _fingerprint(simulation) == before

    with pytest.warns(UserWarning, match="contains no protonation states"):
        _load(simulation, kind, path)
    assert simulation.currentStep == 5                              # the rest was loaded
    assert simulation.protonation.getStateVector() == [1, 2]        # and the sites kept theirs
    assert simulation.protonation.getContextStateVector() == [1, 2]
    assert simulation.context.getParameter(SITES_PARAMETER) == simulation._lambdas.identity()


@pytest.mark.parametrize("kind", KINDS)
def test_file_without_states_keeps_own_site_number(tmp_path, kind):
    """Check that a file without states does not keep the site number of another simulation.

    Such a file may still contain the number of the sites it was written for. The sites keep their
    states, so the Context must still mark them as those of this simulation. Otherwise this
    simulation would refuse the next file that it saves itself."""
    other = _two_acids(order=(1, 0))
    path = _without(_save(other, kind, tmp_path), kind, other._lambdas.names())
    simulation = _two_acids()
    simulation.protonation.setStateVector([1, 0])
    with pytest.warns(UserWarning, match="contains no protonation states"):
        _load(simulation, kind, path)
    assert simulation.context.getParameter(SITES_PARAMETER) == simulation._lambdas.identity()
    _load(simulation, kind, _save(simulation, kind, tmp_path, "again"))
    assert simulation.protonation.getStateVector() == [1, 0]


# ---------------------------------------------------------------------------
# What belongs to the simulation is kept after a load
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_load_keeps_freeze_mask_switch_and_md_integrator(tmp_path, kind):
    # The file is written by a simulation that freezes nothing, uses another switch length and had
    # its propagator selected when it saved.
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
def test_load_restores_user_propagator_variables(tmp_path, kind):
    """Check that a load gives a user's propagator the variables from the file.

    The simulation keeps nothing of such a propagator, so the integrator parameters of the file must
    reach it."""
    simulation, propagator = _assembled()
    propagator.setGlobalVariableByName("visits", 7.0)
    path = _save(simulation, kind, tmp_path)
    simulation, propagator = _assembled()
    _load(simulation, kind, path)
    assert propagator.getGlobalVariableByName("visits") == 7.0


@pytest.mark.parametrize("kind", KINDS)
def test_load_keeps_mask_and_variables_set_later(tmp_path, kind):
    """Check that a load keeps a freeze mask and program variable set after construction.

    A load keeps what was active just before it, not what the simulation was built with. A mask set
    later with the public call therefore survives loading the simulation's own file or another one."""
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
# Precedence of the last writer
# ---------------------------------------------------------------------------

def test_later_of_manual_set_and_load_wins(tmp_path):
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
        warnings.simplefilter("error")                # a manual change does not count as a change from outside
        loaded_first.run(0)
    assert loaded_first.protonation.getContextStateVector() == [0, 2]


def test_states_loaded_into_context_are_reported_and_adopted(tmp_path):
    saved = _simulation()
    saved.protonation.setStateVector([1, 2])
    state = saved.context.getState(getPositions=True, getVelocities=True, getParameters=True)

    # Context.setState bypasses CpHSimulation.loadState, so the bookkeeping does not know about it.
    direct = _simulation()
    direct.context.setState(state)
    assert direct.protonation.getStateVector() == [0, 0]
    assert direct.protonation.getContextStateVector() == [1, 2]
    assert direct.protonation.getStatesSetOutside() == [1, 2]
    with pytest.warns(UserWarning, match="did not set"):
        direct.run(0)                         # the simulation's states take precedence, with a warning
    assert direct.protonation.getContextStateVector() == [0, 0]

    # pullCurrentState takes over the states of the Context.
    pulled = _simulation()
    pulled.context.setState(state)
    assert pulled.protonation.pullCurrentState() == [1, 2]
    assert pulled.protonation.getStatesSetOutside() is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pulled.run(0)
    assert pulled.protonation.getStateVector() == pulled.protonation.getContextStateVector() == [1, 2]


def test_pull_refuses_states_of_other_sites():
    saved = _two_acids()
    saved.protonation.setStateVector([1, 0])
    state = saved.context.getState(getPositions=True, getVelocities=True, getParameters=True)

    swapped = _two_acids(order=(1, 0))
    swapped.context.setState(state)
    with pytest.raises(ValueError, match="other titration sites"):
        swapped.protonation.pullCurrentState()
    assert swapped.protonation.getStateVector() == [0, 0]
    with pytest.warns(UserWarning, match="did not set"):
        swapped.run(0)                        # the simulation's states take precedence, with a warning
    assert swapped.protonation.getContextStateVector() == [0, 0]
    # The Context also records again whose states it holds, so a file saved now can be loaded again.
    assert swapped.context.getParameter(SITES_PARAMETER) == swapped._lambdas.identity()
    # The same applies if a state was changed by hand, so that the value written differs from the
    # last one.
    swapped.context.setState(state)
    swapped.titrationSites[1].currentState = 1
    swapped.protonation.pushCurrentState()
    assert swapped.context.getParameter(SITES_PARAMETER) == swapped._lambdas.identity()


def test_writing_states_takes_context_back_from_foreign_file(tmp_path):
    """Check that writing own states after a foreign file makes the Context own again.

    The method of the base class loads a file as it is, including the number of its sites. Once this
    simulation writes its own states, the Context belongs to it again. Otherwise it would refuse the
    next file that it saves itself."""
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


def test_context_stays_foreign_until_all_sites_are_set():
    """Check that setting one site keeps a foreign file foreign until all sites are set.

    The other site still holds a state of another residue. It must not be read back as a state of
    this simulation, or saved as one."""
    saved = _two_acids()
    saved.setProtonationStates([1, 0])                                # the proton on residue 0
    swapped = _two_acids(order=(1, 0))
    swapped.context.setState(saved.context.getState(getPositions=True, getVelocities=True, getParameters=True))
    swapped.setProtonationState(1, 0)                                 # the value that the Context already has
    with pytest.raises(ValueError, match="other titration sites"):
        swapped.protonation.pullCurrentState()
    assert swapped.context.getParameter(SITES_PARAMETER) == saved._lambdas.identity()
    swapped.setProtonationState(0, 1)
    assert swapped.context.getParameter(SITES_PARAMETER) == swapped._lambdas.identity()
    assert swapped.protonation.pullCurrentState() == [1, 0]


def test_pushed_states_count_as_written_by_controller():
    simulation = _simulation()
    simulation.titrationSites[0].currentState = 1    # a manual change, as a script may make
    assert simulation.protonation.getStatesSetOutside() is None    # the Context still holds [0, 0]
    simulation.protonation.pushCurrentState()
    assert simulation.protonation.getContextStateVector() == [1, 0]
    assert simulation.protonation.getStatesSetOutside() is None    # and now the value that was written


def test_pull_refuses_context_between_states():
    simulation = _simulation()
    simulation.context.setParameter("protonica_lambda_0_1", 0.25)
    with pytest.raises(ValueError, match=r"state for site 0, AS4 \(residue index 0\) \(protonica_lambda_0_1 = 0\.25\)\. Its parameters"):
        simulation.protonation.pullCurrentState()
    assert simulation.protonation.getStateVector() == [0, 0]
    assert simulation.protonation.getStatesSetOutside() is None    # a lambda window is not a state change


def test_reinitialized_context_gets_simulation_states_back():
    """Check that a reinitialized Context is put back into the simulation's states.

    Context.reinitialize() resets the globals to the states at construction. The bookkeeping is
    correct and must take precedence. A rule that lets the Context take precedence at the next run
    would fail this test."""
    simulation = _simulation()
    simulation.protonation.setStateVector([1, 2])
    simulation.context.reinitialize()
    simulation.context.setPositions(_POSITIONS)
    assert simulation.protonation.getContextStateVector() == [0, 0]
    with pytest.warns(UserWarning, match="did not set"):
        simulation.run(0)
    assert simulation.protonation.getContextStateVector() == [1, 2]


def test_reinitialized_context_keeps_frozen_atoms():
    # The frozen atoms of a switch are set by a propagator variable, which reinitialize() resets to
    # its value at the creation of the Context. With every atom mobile, a proton transfer would be
    # proposed with one probability before its switch and another one after it, without any message.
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
def test_checkpoint_reporter_writes_restartable_files(tmp_path, write_state):
    class Witness:
        """Record the states of the sites whenever the checkpoint reporter is called."""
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
    running.run(12)                                   # the reporters run at 4, 8 and 12, each before its sweep

    # Within a run, a file is only written while the Context has the states of the sites.
    assert sorted(witness.seen) == [4, 8, 12]
    assert all(book == context for book, context in witness.seen.values())

    fresh = _simulation()
    _load(fresh, "state" if write_state else "checkpoint", path)
    assert fresh.currentStep == 12
    assert fresh.protonation.getStateVector() == witness.seen[12][0]


# ---------------------------------------------------------------------------
# An interrupted switch leaves no undecided move
# ---------------------------------------------------------------------------

def _positions(simulation):
    return simulation.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
        unit.nanometer)


def _one_move(simulation):
    """Force the proposal for the acid to change state, so that a switch runs."""
    from protonica.moves import Proposal
    return Proposal(sites=[0], oldStates=[simulation.titrationSites[0].currentState],
                    newStates=[1 - simulation.titrationSites[0].currentState])


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_an_error_between_the_switch_and_its_decision_rolls_the_move_back(error, monkeypatch):
    simulation = _simulation(freeze=None)
    simulation.run(0)
    before = _positions(simulation)

    def decide(*args, **kwargs):
        # The switch has run. The Context is in the proposed state, with moved coordinates.
        assert simulation.protonation.getContextStateVector() == [1, 0]
        raise error("stopped before the decision")

    monkeypatch.setattr(simulation.titration, "_acceptMove", decide)
    with pytest.raises(error):
        simulation.titration._run_proposal(_one_move(simulation))
    assert simulation.getTitrationStatistics() == TitrationStatistics()          # undone and not counted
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
        run(*args, **kwargs)                          # the interrupt arrives after the whole switch
        raise KeyboardInterrupt

    monkeypatch.setattr(driver, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        simulation.titration._run_proposal(_one_move(simulation))
    assert simulation.getTitrationStatistics() == TitrationStatistics()
    assert simulation.protonation.getStateVector() == [0, 0]
    assert simulation.protonation.getContextStateVector() == [0, 0]
    assert np.array_equal(_positions(simulation), before)


def test_interrupt_during_velocity_conversion_restores_them(monkeypatch):
    """Check that an interrupt during the velocity conversion restores the velocities.

    A switch changes the velocities first, because the leapfrog velocities of an integrator are
    converted to synchronous ones. An interrupt at this point is undone like a later one in the
    switch."""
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
def test_interrupt_at_switch_start_reselects_md_integrator(make, monkeypatch):
    """Check that an interrupt while the switch selects its integrator reselects the other one.

    The interrupt arrives right after the switching integrator was selected. Without this, the
    following dynamics would run with it without any message."""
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


def test_interrupt_after_acceptance_keeps_the_move(monkeypatch):
    """Check that an interrupt after an accepted move was carried out keeps the move.

    Once the accepted move is in the Context, it is decided. An interrupt in the following
    bookkeeping completes the bookkeeping and does not undo the move."""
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
def test_save_after_interrupted_sweep_has_decided_states(tmp_path, kind, monkeypatch):
    simulation = _simulation(freeze=None)
    simulation.protonation.setStateVector([0, 2])
    monkeypatch.setattr(simulation.titration, "_acceptMove",
                        lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        for _ in range(200):                          # a sweep may propose no change at all
            simulation.step(2)
            simulation.titrate()
    path = _save(simulation, kind, tmp_path)          # what a script does before it exits
    fresh = _simulation()
    _load(fresh, kind, path)
    assert fresh.protonation.getStateVector() == [0, 2]

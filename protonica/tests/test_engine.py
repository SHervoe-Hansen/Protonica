"""
The engines: the description of how a titration move is carried out.

``NCMCEngine`` and the legacy ``HybridGBEngine`` took the place of six loose keywords of
``CpHSimulation`` (``ncmcDriver``, ``perturbationSteps``, ``propagationSteps``, ``freeze``,
``rejectionVelocities`` and ``hybrid``). The first half holds the NCMC engine on its own; the second
builds simulations with an engine and checks that they are what the engine says.
"""
import numpy as np
import pytest

from protonica.integrator import (FREEZE_SELECTIONS, SEGMENT_ORDER_PERTURB_FIRST,
                                  SEGMENT_ORDER_SYMMETRIC)
from protonica.ncmc import NCMCDriver, NCMCEngine, PropagationKernel


def test_the_defaults_are_the_validated_switch_with_the_solute_frozen():
    engine = NCMCEngine()
    assert (engine.perturbationSteps, engine.propagationSteps) == (400, 50)
    assert engine.segmentOrder == SEGMENT_ORDER_SYMMETRIC
    assert engine.freeze == "solute" and engine.rejectionVelocities == "reverse"
    assert engine.driver is None
    # They are the defaults of the driver and its kernel, which the keywords of CpHSimulation
    # have led to so far.
    stock = NCMCDriver()
    assert (engine.perturbationSteps, engine.propagationSteps, engine.segmentOrder) == (
        stock.numSegments, stock.propagationKernel.stepsPerSegment, stock.propagationKernel.segmentOrder)


def test_one_count_leaves_the_other_at_its_default():
    assert (NCMCEngine(perturbationSteps=28).perturbationSteps,
            NCMCEngine(perturbationSteps=28).propagationSteps) == (28, 50)
    assert (NCMCEngine(propagationSteps=20).perturbationSteps,
            NCMCEngine(propagationSteps=20).propagationSteps) == (400, 20)
    assert NCMCEngine(perturbationSteps=np.int64(7)).perturbationSteps == 7     # any whole number
    written = NCMCEngine(perturbationSteps=4e2, propagationSteps=50.0)          # also written as a float
    assert (written.perturbationSteps, written.propagationSteps) == (400, 50)
    assert type(written.perturbationSteps) is int and type(written.propagationSteps) is int
    assert written == NCMCEngine(perturbationSteps=400, propagationSteps=50)
    assert NCMCEngine(perturbationSteps=1, propagationSteps=0).propagationSteps == 0   # instantaneous


def test_every_simulation_gets_a_driver_of_its_own_from_the_counts():
    engine = NCMCEngine(perturbationSteps=6, propagationSteps=4, segmentOrder=SEGMENT_ORDER_SYMMETRIC)
    first, second = engine.createDriver(), engine.createDriver()
    assert first is not second
    for driver in (first, second):
        assert type(driver) is NCMCDriver and driver.numSegments == 6
        assert driver.propagationKernel == PropagationKernel(stepsPerSegment=4)
    first.numSegments = 99                           # what a driver of one simulation is made into
    assert engine.perturbationSteps == 6 and engine.createDriver().numSegments == 6


def test_a_driver_of_the_callers_own_is_kept_as_it_is_and_read_from():
    class Recording(NCMCDriver):
        pass

    driver = Recording(numSegments=4, propagationKernel=PropagationKernel(
        stepsPerSegment=3, segmentOrder=SEGMENT_ORDER_PERTURB_FIRST))
    engine = NCMCEngine(driver=driver, freeze="titratable")
    assert engine.driver is driver and engine.createDriver() is driver and engine.createDriver() is driver
    assert (engine.perturbationSteps, engine.propagationSteps, engine.segmentOrder) == (
        4, 3, SEGMENT_ORDER_PERTURB_FIRST)
    driver.numSegments = 8                           # the driver is the caller's, and is read live
    assert engine.perturbationSteps == 8


@pytest.mark.parametrize("counts", [{"perturbationSteps": 400}, {"propagationSteps": 50},
                                    {"segmentOrder": SEGMENT_ORDER_SYMMETRIC}])
def test_a_driver_excludes_the_counts_and_the_order_even_at_their_defaults(counts):
    # With literal defaults in the signature a count passed at its default could not be told from
    # one left out; a driver and a count are two answers to one question.
    with pytest.raises(ValueError, match="either driver or"):
        NCMCEngine(driver=NCMCDriver(), **counts)


def test_an_odd_propagation_count_needs_the_original_order():
    with pytest.raises(ValueError, match="odd.*segmentOrder='perturb-first'"):
        NCMCEngine(propagationSteps=3)
    engine = NCMCEngine(propagationSteps=3, segmentOrder=SEGMENT_ORDER_PERTURB_FIRST)
    assert engine.propagationSteps == 3 and engine.createDriver().propagationKernel.split == (0, 3)


@pytest.mark.parametrize("arguments, error, message", [
    ({"perturbationSteps": 0}, ValueError, "perturbationSteps has to be at least 1"),
    ({"perturbationSteps": -3}, ValueError, "perturbationSteps has to be at least 1"),
    ({"perturbationSteps": 2.5}, TypeError, "perturbationSteps has to be a whole number"),
    ({"perturbationSteps": True}, TypeError, "perturbationSteps has to be a whole number"),
    ({"perturbationSteps": "400"}, TypeError, "perturbationSteps has to be a whole number"),
    ({"propagationSteps": -2}, ValueError, "propagationSteps has to be at least 0"),
    ({"propagationSteps": 50.5}, TypeError, "propagationSteps has to be a whole number"),
    ({"segmentOrder": "backwards"}, ValueError, "backwards"),
    ({"freeze": "protein"}, ValueError, "Unknown freeze selection 'protein'"),
    ({"freeze": np.array(["solute"])}, ValueError, "Unknown freeze selection"),
    ({"rejectionVelocities": np.array(["reverse"])}, ValueError, "rejectionVelocities must be"),
    ({"freeze": "none"}, ValueError, "Unknown freeze selection 'none'"),
    ({"rejectionVelocities": "keep"}, ValueError, "rejectionVelocities must be 'reverse' or 'reinitialize'"),
    ({"driver": "hybrid"}, TypeError, "driver has to be an NCMCDriver"),
    ({"driver": PropagationKernel()}, TypeError, "driver has to be an NCMCDriver"),
])
def test_an_engine_refuses_what_it_cannot_run_when_it_is_built(arguments, error, message):
    # Before any System exists: nothing has been changed that a second attempt would trip over.
    with pytest.raises(error, match=message):
        NCMCEngine(**arguments)


def test_the_freeze_selections_are_the_ones_the_mask_is_built_from():
    assert FREEZE_SELECTIONS == ("solute", "titratable", None)
    for selection in FREEZE_SELECTIONS:
        assert NCMCEngine(freeze=selection).freeze == selection


def test_an_engine_cannot_be_changed_once_it_is_built():
    engine = NCMCEngine(perturbationSteps=10, propagationSteps=2)
    for name, value in (("perturbationSteps", 5), ("freeze", None), ("rejectionVelocities", "reinitialize"),
                        ("driver", NCMCDriver()), ("somethingElse", 1), ("_numSegments", 5)):
        with pytest.raises(AttributeError, match="cannot be changed"):
            setattr(engine, name, value)
    with pytest.raises(AttributeError, match="cannot be changed"):
        del engine.freeze
    assert (engine.perturbationSteps, engine.freeze) == (10, "solute")


def test_an_engine_can_be_copied_and_sent_to_another_process():
    # Nothing can be assigned to an engine, so it is built again from its arguments.
    import copy
    import pickle
    engine = NCMCEngine(perturbationSteps=6, propagationSteps=3, freeze=None,
                        rejectionVelocities="reinitialize", segmentOrder=SEGMENT_ORDER_PERTURB_FIRST)
    for twin in (copy.copy(engine), copy.deepcopy(engine), pickle.loads(pickle.dumps(engine))):
        assert twin == engine and twin is not engine and repr(twin) == repr(engine)
    # With a driver of the caller's, a shallow copy keeps that driver and a deep one copies it.
    driver = NCMCDriver(numSegments=3)
    with_driver = NCMCEngine(driver=driver, freeze="titratable", rejectionVelocities="reinitialize")
    assert copy.copy(with_driver) == with_driver and copy.copy(with_driver).driver is driver
    assert pickle.loads(pickle.dumps(with_driver)).rejectionVelocities == "reinitialize"
    deep = copy.deepcopy(with_driver)
    assert deep.driver is not driver and deep.driver == driver
    assert (deep.freeze, deep.rejectionVelocities) == ("titratable", "reinitialize")


def test_engines_compare_by_what_they_describe_and_show_it():
    assert NCMCEngine() == NCMCEngine(perturbationSteps=400, propagationSteps=50)
    assert hash(NCMCEngine()) == hash(NCMCEngine(perturbationSteps=400))
    assert NCMCEngine() != NCMCEngine(freeze=None) and NCMCEngine() != NCMCEngine(perturbationSteps=2)
    assert NCMCEngine() != NCMCEngine(rejectionVelocities="reinitialize") and NCMCEngine() != "solute"
    driver = NCMCDriver(numSegments=3)
    assert NCMCEngine(driver=driver) == NCMCEngine(driver=driver)
    assert NCMCEngine(driver=driver) != NCMCEngine(driver=NCMCDriver(numSegments=3))   # another object
    assert repr(NCMCEngine(perturbationSteps=6, propagationSteps=4, freeze=None)) == (
        "NCMCEngine(perturbationSteps=6, propagationSteps=4, segmentOrder='symmetric', freeze=None, "
        "rejectionVelocities='reverse')")
    assert repr(NCMCEngine(driver=driver)).startswith("NCMCEngine(driver=NCMCDriver(")


# ---------------------------------------------------------------------------
# A simulation built with an engine
# ---------------------------------------------------------------------------

import dataclasses
import inspect

import openmm as mm
from openmm import Platform, unit

from protonica.cphsimulation import CpHSimulation
from protonica.hybrid import HybridGBEngine
from protonica.integrator import NCMC_INTEGRATOR_INDEX, createCpHMDIntegrator, ncmcOnDeviceSwitch
from protonica.moves import MoveSet
from protonica.referenceenergies import ReferenceEnergies
from protonica.tests.test_cphsimulation import _LINE, _as4_pieces

_REFERENCE = Platform.getPlatformByName("Reference")


def _as4(**settings):
    """The three-particle AS4 simulation of test_cphsimulation (the site's two atoms and a water),
    single-site moves, seeded."""
    system, top, site = _as4_pieces()
    settings.setdefault("referenceEnergies", ReferenceEnergies())
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=_REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0), pH=7.0, seed=11, **settings)
    sim.setReferenceEnergy("AS4", 0.0)
    return sim


def _run(sim):
    """Eight sweeps with dynamics between them: the states visited, the final positions and the
    number of switches run."""
    sim.context.setPositions(_LINE)
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, sim.random.randrange(1, 2**31))
    states = []
    for _ in range(8):
        sim.step(4)
        sim.titrate()
        states.append(sim.protonation.getStateVector()[0])
    return states, sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
        unit.nanometer).tobytes(), sim.titration.numSwitches


@pytest.mark.parametrize("arguments, frozen", [
    ({}, {0, 1}),                                                   # the solute: the site's two atoms
    ({"perturbationSteps": 4, "propagationSteps": 2}, {0, 1}),
    ({"perturbationSteps": 3, "freeze": None, "rejectionVelocities": "reinitialize"}, set()),
    ({"propagationSteps": 6, "freeze": "titratable"}, {0, 1}),
    ({"perturbationSteps": 2, "propagationSteps": 3, "segmentOrder": SEGMENT_ORDER_PERTURB_FIRST}, {0, 1}),
])
def test_a_simulation_is_built_and_runs_as_its_engine_says(arguments, frozen):
    engine = NCMCEngine(**arguments)
    sim = _as4(engine=engine)
    assert sim.engine is engine
    # The driver of its moves, and the program written into its propagator, carry the engine's
    # counts and order; the selection is resolved into the atoms held fixed; a rejection does to
    # the velocities what the engine says.
    driver = sim.titration.ncmcMove.driver
    assert (driver.numSegments, driver.propagationKernel.stepsPerSegment,
            driver.propagationKernel.segmentOrder) == (
        engine.perturbationSteps, engine.propagationSteps, engine.segmentOrder)
    switch = ncmcOnDeviceSwitch(sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert (switch.stepsPerSegment, switch.segmentOrder) == (engine.propagationSteps, engine.segmentOrder)
    assert set(sim.frozenAtoms or ()) == frozen
    assert sim.titration.ncmcMove.rejectionVelocities == engine.rejectionVelocities
    # And it runs, the same way from the same seed. One simulation after the other: on the
    # Reference platform a Context seeds, when it is created, the one generator all Contexts draw
    # from, so a simulation is built and run before the next is built.
    ran = _run(sim)
    again = _run(_as4(engine=engine))
    assert ran == again and ran[2] > 0                             # switches were run


def test_no_engine_is_the_default_engine():
    sim = _as4()
    assert sim.engine == NCMCEngine() and type(sim.engine) is NCMCEngine
    driver = sim.titration.ncmcMove.driver
    assert (driver.numSegments, driver.propagationKernel.stepsPerSegment) == (400, 50)


def test_the_engine_passed_is_the_simulations_and_each_simulation_has_its_own_driver():
    engine = NCMCEngine(perturbationSteps=4, propagationSteps=2)
    first, second = _as4(engine=engine), _as4(engine=engine)
    assert first.engine is engine and second.engine is engine
    assert first.titration.ncmcMove.driver is not second.titration.ncmcMove.driver
    # A driver of the caller's own is used as it is.
    driver = NCMCDriver(numSegments=5, propagationKernel=PropagationKernel(stepsPerSegment=2))
    assert _as4(engine=NCMCEngine(driver=driver)).titration.ncmcMove.driver is driver
    # The engine says what a simulation was built with; a driver changed afterwards (which is what
    # the protocol scans do with the number of segments) is that simulation's alone.
    first.titration.ncmcMove.driver.numSegments = 9
    assert engine.perturbationSteps == 4 and second.titration.ncmcMove.driver.numSegments == 4


def test_a_simulations_engine_is_read_and_not_assigned():
    # The engine says how the simulation was built, its integrator and its freeze mask among them.
    # Another one assigned afterwards would say what the simulation is not: the check of every
    # sweep reads the engine's freeze, and would read "solute" over a mask that holds nothing.
    engine = NCMCEngine(perturbationSteps=4, propagationSteps=2, freeze=None)
    sim = _as4(engine=engine)
    with pytest.raises(AttributeError):
        sim.engine = NCMCEngine()
    with pytest.raises(AttributeError):
        del sim.engine
    assert sim.engine is engine and sim.engine.freeze is None and not sim.frozenAtoms


def test_the_keywords_an_engine_replaced_are_gone():
    # A clean break before the first release: no aliases. What they said is an engine's to say.
    from protonica.calibration import buildSolvatedModelCompound
    from protonica.titration import TitrationManager
    old = {"freeze", "rejectionVelocities", "ncmcDriver", "perturbationSteps", "propagationSteps", "hybrid"}
    for function in (CpHSimulation.__init__, buildSolvatedModelCompound, TitrationManager.__init__):
        assert not old & set(inspect.signature(function).parameters), function.__qualname__
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    for keyword in sorted(old):
        with pytest.raises(TypeError, match=f"unexpected keyword argument '{keyword}'"):
            CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=_REFERENCE, **{keyword: None})
    assert mm.XmlSerializer.serialize(system) == untouched
    sim = _as4()
    assert not hasattr(sim, "freeze") and not hasattr(sim.titration, "hybrid")


@pytest.mark.parametrize("engine", ["hybrid", "ncmc", NCMCDriver(), PropagationKernel(), 400, NCMCEngine])
def test_what_is_not_an_engine_is_refused_before_the_system_is_touched(engine):
    # The examples keep the string "hybrid" in a variable called engine.
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(TypeError, match="engine has to be an NCMCEngine or a HybridGBEngine"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=_REFERENCE, engine=engine)
    assert mm.XmlSerializer.serialize(system) == untouched


def test_the_hybrid_engine_holds_fixed_what_its_own_freeze_says():
    from protonica.tests.test_hybrid import _vacuum_compound
    table = ReferenceEnergies({"AS4": 0.0})

    def hybrid(engine):
        system, topology, positions, sites = _vacuum_compound("AS4")
        sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=_REFERENCE,
                            moveSet=MoveSet(pairProbability=0.0), referenceEnergies=table, pH=4.0,
                            seed=5, engine=engine)
        sim.context.setPositions(positions)
        sim.context.setVelocitiesToTemperature(sim.temperature, 3)
        return sim

    def ran(sim):
        for _ in range(4):
            sim.step(2)
            sim.titrate()
        return (sim.protonation.getStateVector(), sim.titration.numAttempts, sim.titration.numAccepted,
                sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
                    unit.nanometer).tobytes())

    frozen = {}
    for freeze in ("solute", "titratable", None):
        engine = HybridGBEngine(relaxationSteps=2, freeze=freeze)
        sim = hybrid(engine)                                       # built and run, then the next
        assert sim.engine is engine and not hasattr(sim, "freeze")
        frozen[freeze] = set(sim.frozenAtoms or ())
        first = ran(sim)
        assert ran(hybrid(engine)) == first and first[1] > 0
    # In vacuum the solute is every atom; the titratable residue is the capped aspartate's own.
    everything = set(range(hybrid(HybridGBEngine()).system.getNumParticles()))
    assert frozen["solute"] == everything and set() < frozen["titratable"] < everything
    assert frozen[None] == set()

    # Like the NCMC engine it checks its selection when it is built, and cannot be changed.
    with pytest.raises(ValueError, match="Unknown freeze selection 'protein'"):
        HybridGBEngine(freeze="protein")
    with pytest.raises(ValueError, match="Unknown freeze selection"):
        HybridGBEngine(freeze=np.array(["solute"]))
    engine = HybridGBEngine(relaxationSteps=2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        engine.freeze = None
    with pytest.raises(dataclasses.FrozenInstanceError):
        engine.saltConcentration = 0.3
    other = dataclasses.replace(engine, freeze="titratable", saltConcentration=0.15 * unit.molar)
    assert (other.freeze, other.saltConcentration, other.relaxationSteps) == ("titratable", 0.15, 2)
    assert (engine.freeze, engine.saltConcentration) == ("solute", 0.1)


def test_the_hybrid_engine_with_nothing_fixed_refuses_a_move_set_that_pairs():
    # The check of freeze=None against the move set is the simulation's, whichever engine it is,
    # and what it advises has to keep the engine: it names a freeze, not the NCMC engine.
    from protonica.tests.test_hybrid import _vacuum_compound
    system, topology, _positions, sites = _vacuum_compound("AS4")
    untouched = mm.XmlSerializer.serialize(system)
    for moveSet in (None, MoveSet(pairProbability=0.25)):
        with pytest.raises(ValueError, match="give the engine freeze='titratable'") as refused:
            CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=_REFERENCE,
                          moveSet=moveSet, engine=HybridGBEngine(relaxationSteps=2, freeze=None))
        assert "NCMCEngine" not in str(refused.value)
    assert mm.XmlSerializer.serialize(system) == untouched


@pytest.mark.parametrize("arguments, error, message", [
    ({"relaxationSteps": 2.5}, TypeError, "relaxationSteps has to be a whole number"),
    ({"relaxationSteps": True}, TypeError, "relaxationSteps has to be a whole number"),
    ({"relaxationSteps": "200"}, TypeError, "relaxationSteps has to be a whole number"),
    ({"relaxationSteps": -1}, ValueError, "relaxationSteps has to be at least 0"),
    ({"relaxationThermostat": "no"}, TypeError, "relaxationThermostat is True or False"),
    ({"relaxationThermostat": 0}, TypeError, "relaxationThermostat is True or False"),
    ({"relaxationThermostat": None}, TypeError, "relaxationThermostat is True or False"),
])
def test_the_hybrid_engine_refuses_what_it_cannot_run_when_it_is_built(arguments, error, message):
    with pytest.raises(error, match=message):
        HybridGBEngine(**arguments)


def test_the_hybrid_engine_holds_plain_values_of_its_own():
    properties = {"Threads": "1"}
    engine = HybridGBEngine(relaxationSteps=np.int64(3), relaxationThermostat=np.False_,
                            platformProperties=properties)
    assert type(engine.relaxationSteps) is int and engine.relaxationSteps == 3
    assert engine.relaxationThermostat is False
    # The caller's dictionary changing afterwards does not change the engine.
    properties["Threads"] = "8"
    assert engine.platformProperties == {"Threads": "1"}
    assert HybridGBEngine(relaxationSteps=0).relaxationSteps == 0      # a switch with no relaxation
    assert type(HybridGBEngine(relaxationSteps=2e2).relaxationSteps) is int
    assert HybridGBEngine(relaxationSteps=2e2) == HybridGBEngine(relaxationSteps=200)


def test_the_model_compound_builder_takes_an_engine():
    import os
    import random
    from openmm import app
    from protonica import DATA_DIR
    from protonica.calibration import buildSolvatedModelCompound, discoverModelCompounds
    from protonica.cphforcefield import CpHForceField
    data = str(DATA_DIR)

    def cysteine(**settings):
        random.seed(7)                                             # Modeller places the hydrogens
        return buildSolvatedModelCompound(
            app.PDBFile(discoverModelCompounds(os.path.join(data, "pdbs"))["CYS"]),
            CpHForceField(os.path.join(data, "amber10-constph.xml")),
            extraForcefieldFiles=["tip3p.xml"],
            padding=0.8, nonbondedCutoff=0.7, minimize=False, platform=_REFERENCE, seed=7,
            referenceEnergies=ReferenceEnergies(), **settings)

    engine = NCMCEngine(perturbationSteps=4, propagationSteps=2, freeze=None)
    sim = cysteine(engine=engine, moveSet=MoveSet(pairProbability=0.0))
    driver = sim.titration.ncmcMove.driver
    assert sim.engine is engine and not sim.frozenAtoms
    assert (driver.numSegments, driver.propagationKernel.stepsPerSegment) == (4, 2)
    # Without one it is the default engine, with the solute (the capped cysteine) held fixed.
    default = cysteine()
    assert default.engine == NCMCEngine()
    solute = {atom.index for atom in default.topology.atoms() if atom.residue.name != "HOH"}
    assert default.frozenAtoms == solute and 0 < len(solute) < default.system.getNumParticles()
    # What is not an engine is refused before anything is built: neither the structure nor the
    # force field is looked at.
    with pytest.raises(TypeError, match="engine has to be an NCMCEngine or a HybridGBEngine"):
        buildSolvatedModelCompound(object(), object(), engine="hybrid")


# ---------------------------------------------------------------------------
# The precision that the work of a switch needs
# ---------------------------------------------------------------------------

import types
import warnings

from protonica import cphsimulation


class _GPU:
    """A platform with these properties, for which there is no hardware here. As OpenMM's, it
    raises where it is asked for the value of a property that it does not have."""

    def __init__(self, **properties):
        self.properties = properties

    def getPropertyNames(self):
        return tuple(self.properties)

    def getPropertyValue(self, context, name):
        if name not in self.properties:
            raise mm.OpenMMException("getPropertyValue: Illegal property name")
        return self.properties[name]


@pytest.mark.parametrize("properties, single", [
    ({"DeviceIndex": "0", "Precision": "single"}, True),
    ({"DeviceIndex": "0", "Precision": "mixed"}, False),
    ({"DeviceIndex": "0", "Precision": "double"}, False),
    ({"Threads": "4"}, False),                                      # as the CPU platform
    ({}, False),                                                    # as the Reference platform
])
def test_single_precision_is_read_from_the_context(properties, single):
    context = types.SimpleNamespace(getPlatform=lambda: _GPU(**properties))
    assert cphsimulation._runsInSinglePrecision(context) is single


def test_a_simulation_in_single_precision_says_what_to_ask_for(monkeypatch):
    # Nothing is said on the platforms there are here (asked of real Contexts) ...
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _as4()
    # ... and on a GPU that was asked for nothing, at the line that builds the simulation.
    asked = []
    monkeypatch.setattr(cphsimulation, "_runsInSinglePrecision", lambda context: asked.append(context) or True)
    with pytest.warns(UserWarning, match="computes in single precision") as caught:
        sim = _as4(engine=NCMCEngine(perturbationSteps=4, propagationSteps=2))
    warning, = caught
    assert warning.filename == __file__ and asked == [sim.context]
    assert ('Pass platform=Platform.getPlatformByName("Reference") and '
            'platformProperties={"Precision": "mixed"}.') in str(warning.message)


def test_the_hybrid_engine_is_not_told_about_single_precision(monkeypatch):
    # Its moves are decided on the energy of the solute alone, and not on the work of a switch.
    from protonica.tests.test_hybrid import _vacuum_compound
    monkeypatch.setattr(cphsimulation, "_runsInSinglePrecision", lambda context: True)
    system, topology, _, sites = _vacuum_compound("AS4")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=_REFERENCE, pH=4.0,
                      referenceEnergies=ReferenceEnergies({"AS4": 0.0}), engine=HybridGBEngine())

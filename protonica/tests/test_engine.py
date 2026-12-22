"""
The NCMC engine: the description of how a titration move is switched.

``NCMCEngine`` is the object the six loose keywords of ``CpHSimulation`` (``ncmcDriver``,
``perturbationSteps``, ``propagationSteps``, ``freeze``, ``rejectionVelocities``, and ``hybrid`` for
the other engine) are to become. These tests hold the class on its own; that a simulation built
with it runs what the keywords run is tested where the simulation takes it.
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
    ({"perturbationSteps": 0}, ValueError, "perturbationSteps must be >= 1"),
    ({"perturbationSteps": -3}, ValueError, "perturbationSteps must be >= 1"),
    ({"perturbationSteps": 2.5}, TypeError, "perturbationSteps has to be a whole number"),
    ({"perturbationSteps": True}, TypeError, "perturbationSteps has to be a whole number"),
    ({"perturbationSteps": "400"}, TypeError, "perturbationSteps has to be a whole number"),
    ({"propagationSteps": -2}, ValueError, "propagationSteps must be >= 0"),
    ({"propagationSteps": 50.0}, TypeError, "propagationSteps has to be a whole number"),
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
    # The marker of a keyword that was not passed stays one object through both.
    from protonica.ncmc import _NOT_GIVEN
    assert copy.deepcopy(_NOT_GIVEN) is _NOT_GIVEN and pickle.loads(pickle.dumps(_NOT_GIVEN)) is _NOT_GIVEN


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
# CpHSimulation(engine=)
#
# The engine and the six keywords it replaces both exist for now, and they have to say the same
# thing: these tests build one simulation each way and compare what was built and what it runs.
# ---------------------------------------------------------------------------

import openmm as mm
from openmm import Platform, unit

from protonica.cphsimulation import CpHSimulation
from protonica.hybrid import HybridGBEngine
from protonica.integrator import MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX, createCpHMDIntegrator, ncmcOnDeviceSwitch
from protonica.moves import MoveSet
from protonica.tests.test_cphsimulation import _LINE, _as4_pieces

_REFERENCE = Platform.getPlatformByName("Reference")


def _as4(**settings):
    """The three-particle AS4 simulation of test_cphsimulation, single-site moves, seeded."""
    system, top, site = _as4_pieces()
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=_REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0), pH=7.0, seed=11, **settings)
    sim.titration.grefMap["residues"]["AS4"] = {"default": 0.0}
    return sim


def _built(sim):
    """What a simulation was built into: its System, its frozen atoms, its switch and its driver."""
    driver = sim.titration.ncmcMove.driver
    switch = ncmcOnDeviceSwitch(sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX))
    return (mm.XmlSerializer.serialize(sim.system), sim.frozenAtoms, switch, driver.numSegments,
            driver.propagationKernel, sim.titration.ncmcMove.rejectionVelocities)


def _run(sim):
    """Eight sweeps with dynamics between them: the states visited and the final positions."""
    sim.context.setPositions(_LINE)
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, sim.random.randrange(1, 2**31))
    states = []
    for _ in range(8):
        sim.runCpHMD(1, 4)
        states.append(sim.protonation.getStateVector()[0])
    return states, sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
        unit.nanometer).tobytes(), sim.titration.numSwitches


@pytest.mark.parametrize("keywords", [
    {},
    {"perturbationSteps": 4, "propagationSteps": 2},
    {"perturbationSteps": 3, "freeze": None, "rejectionVelocities": "reinitialize"},
    {"propagationSteps": 6, "freeze": "titratable"},
])
def test_an_engine_builds_and_runs_what_the_keywords_it_replaces_do(keywords):
    # One after the other: on the Reference platform a Context seeds, when it is created, the one
    # generator all Contexts draw from, so a simulation is built and run before the next is built.
    old = _as4(**keywords)
    built_old, engine_old, ran_old = _built(old), old.engine, _run(old)
    new = _as4(engine=NCMCEngine(**keywords))
    assert _built(new) == built_old
    assert new.engine == NCMCEngine(**keywords) == engine_old      # the same engine either way
    ran_new = _run(new)
    assert ran_old == ran_new and ran_new[2] > 0                   # switches were run


def test_the_engine_passed_is_the_simulations_and_each_simulation_has_its_own_driver():
    engine = NCMCEngine(perturbationSteps=4, propagationSteps=2)
    first, second = _as4(engine=engine), _as4(engine=engine)
    assert first.engine is engine and second.engine is engine
    assert first.titration.ncmcMove.driver is not second.titration.ncmcMove.driver
    # A driver of the caller's own is used as it is, and the old keyword for it says the same.
    driver = NCMCDriver(numSegments=5, propagationKernel=PropagationKernel(stepsPerSegment=2))
    assert _as4(engine=NCMCEngine(driver=driver)).titration.ncmcMove.driver is driver
    by_keyword = _as4(ncmcDriver=driver)
    assert by_keyword.titration.ncmcMove.driver is driver and by_keyword.engine == NCMCEngine(driver=driver)


def test_the_keywords_keep_taking_what_they_took():
    # The engine that says what the keywords said is read from what they were resolved into: a
    # count given as a float, which the keywords take and an engine does not, still builds.
    sim = _as4(perturbationSteps=4.0, propagationSteps=2.0)
    assert sim.engine == NCMCEngine(perturbationSteps=4, propagationSteps=2)
    assert (sim.titration.ncmcMove.driver.numSegments, sim.titration.ncmcMove.driver.propagationKernel.stepsPerSegment) == (4, 2)
    # An odd count comes with a driver of the original order, as before.
    driver = NCMCDriver(numSegments=2, propagationKernel=PropagationKernel(
        stepsPerSegment=3, segmentOrder=SEGMENT_ORDER_PERTURB_FIRST))
    odd = _as4(ncmcDriver=driver)
    assert odd.engine.driver is driver and odd.engine.segmentOrder == SEGMENT_ORDER_PERTURB_FIRST
    assert _as4().engine == NCMCEngine() and _as4().engine.driver is None
    # What goes with a driver passed by keyword is the engine's too.
    assert _as4(ncmcDriver=driver, freeze=None, rejectionVelocities="reinitialize").engine == NCMCEngine(
        driver=driver, freeze=None, rejectionVelocities="reinitialize")

    # A stand-in for a driver, which the keyword takes, runs as it is; the engine then says what
    # it was resolved into.
    class Proxy:
        def __init__(self, target):
            self._target = target

        def __getattr__(self, name):
            return getattr(self._target, name)

    proxy = Proxy(NCMCDriver(numSegments=5, propagationKernel=PropagationKernel(stepsPerSegment=2)))
    stood_in = _as4(ncmcDriver=proxy, freeze="titratable")
    assert stood_in.titration.ncmcMove.driver is proxy
    assert stood_in.engine == NCMCEngine(perturbationSteps=5, propagationSteps=2, freeze="titratable")


@pytest.mark.parametrize("keywords, named", [
    ({"freeze": "solute"}, "freeze"),                               # even at its default
    ({"rejectionVelocities": "reverse"}, "rejectionVelocities"),
    ({"perturbationSteps": 3}, "perturbationSteps"),
    ({"propagationSteps": 2, "freeze": None}, "freeze, propagationSteps"),
    ({"ncmcDriver": NCMCDriver()}, "ncmcDriver"),
    ({"hybrid": HybridGBEngine()}, "hybrid"),
])
def test_an_engine_and_a_keyword_it_replaces_are_refused_before_the_system_is_touched(keywords, named):
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(TypeError, match=f"engine= takes the place of {named}:"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=_REFERENCE,
                      moveSet=MoveSet(pairProbability=0.0), engine=NCMCEngine(), **keywords)
    assert mm.XmlSerializer.serialize(system) == untouched


@pytest.mark.parametrize("engine", ["hybrid", "ncmc", NCMCDriver(), PropagationKernel(), 400, NCMCEngine])
def test_what_is_not_an_engine_is_refused_before_the_system_is_touched(engine):
    # The examples keep the string "hybrid" in a variable called engine.
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(TypeError, match="engine has to be an NCMCEngine or a HybridGBEngine"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=_REFERENCE, engine=engine)
    assert mm.XmlSerializer.serialize(system) == untouched


def test_the_hybrid_engine_is_taken_as_an_engine_with_its_own_freeze():
    from protonica.tests.test_hybrid import _vacuum_compound
    table = {"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": 0.0}}}

    def hybrid(**settings):
        system, topology, positions, sites = _vacuum_compound("AS4")
        sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=_REFERENCE,
                            referenceEnergies=table, pH=4.0, seed=5, **settings)
        sim.context.setPositions(positions)
        sim.context.setVelocitiesToTemperature(sim.temperature, 3)
        return sim

    def ran(sim):
        sim.runCpHMD(4, 2)
        return (sim.protonation.getStateVector(), sim.titration.numAttempts, sim.titration.numAccepted,
                sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
                    unit.nanometer).tobytes())

    for freeze in ("solute", "titratable"):
        engine = HybridGBEngine(relaxationSteps=2, freeze=freeze)
        old = hybrid(hybrid=HybridGBEngine(relaxationSteps=2), freeze=freeze)   # built and run, then the next
        assert old.engine == engine and old.engine.freeze == freeze
        frozen, system, ran_old = old.frozenAtoms, mm.XmlSerializer.serialize(old.system), ran(old)
        new = hybrid(engine=engine)
        assert new.engine is engine
        assert new.frozenAtoms == frozen and len(frozen) > 0
        assert mm.XmlSerializer.serialize(new.system) == system
        assert ran(new) == ran_old
    # Passed the old way without the keyword, the engine's own selection is the one in force.
    assert hybrid(hybrid=HybridGBEngine(relaxationSteps=2, freeze="titratable")).engine.freeze == "titratable"
    with pytest.raises(ValueError, match="Unknown freeze selection 'protein'"):
        HybridGBEngine(freeze="protein")
    with pytest.raises(ValueError, match="Unknown freeze selection"):
        HybridGBEngine(freeze=np.array(["solute"]))
    with pytest.raises(TypeError, match="engine= takes the place of freeze:"):
        hybrid(engine=HybridGBEngine(relaxationSteps=2), freeze="solute")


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
            hydrodefXML=os.path.join(data, "carboxylprotons.xml"), extraForcefieldFiles=["tip3p.xml"],
            padding=0.8, nonbondedCutoff=0.7, minimize=False, platform=_REFERENCE, seed=7,
            referenceEnergies={"metadata": {"units": "kJ/mol"}, "residues": {}}, **settings)

    old = cysteine(perturbationSteps=4, propagationSteps=2, freeze=None, moveSet=MoveSet(pairProbability=0.0))
    engine = NCMCEngine(perturbationSteps=4, propagationSteps=2, freeze=None)
    new = cysteine(engine=engine, moveSet=MoveSet(pairProbability=0.0))
    assert new.engine is engine and old.engine == engine
    assert _built(old) == _built(new)
    with pytest.raises(TypeError, match="engine= takes the place of perturbationSteps:"):
        cysteine(engine=engine, perturbationSteps=4)
    # Refused before anything is built: neither the structure nor the force field is looked at.
    for settings, message in (({"engine": engine, "freeze": "solute"}, "engine= takes the place of freeze:"),
                              ({"engine": "hybrid"}, "engine has to be an NCMCEngine or a HybridGBEngine")):
        with pytest.raises(TypeError, match=message):
            buildSolvatedModelCompound(object(), object(), **settings)

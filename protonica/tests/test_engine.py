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
    with_driver = NCMCEngine(driver=driver, freeze="titratable")
    assert copy.copy(with_driver) == with_driver and copy.copy(with_driver).driver is driver
    deep = copy.deepcopy(with_driver)
    assert deep.driver is not driver and deep.driver == driver and deep.freeze == "titratable"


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

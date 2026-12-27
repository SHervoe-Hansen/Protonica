"""
Tests of the segment order of the NCMC switch, which sets where in a segment the perturbation is.

The reverse move of the chain is the reversed protocol, run from the end point with reversed
momenta. The Metropolis test is exact only if that move is the exact time reversal of the forward
switch (docs/theory/ncmc-detailed-balance.md). A perturbation changes the Hamiltonian and not the
point in phase space. A switch is therefore a sequence of propagation blocks at successive lambda
values, and the reversed protocol retraces it exactly only if this sequence is a palindrome. The
symmetric segment (propagate half, perturb, propagate half) gives a palindrome. The original
segment, which perturbs first, leaves one block shifted by one segment. These tests check:

- how a segment is split and validated (an odd count cannot be made symmetric),
- the layout of the on-device program for both orders,
- the round trip of forward switch, momentum flip and reverse switch. It is exact with the symmetric
  order, where positions, velocities and work all return, and measurably not exact with
  perturb-first,
- the same on a system with constraints (RATTLE),
- that the hybrid engine keeps the perturb-first order, which its instantaneous move requires.
"""
import numpy as np
import pytest
import openmm as mm
from openmm import unit as u

from protonica.integrator import (
    MD_INTEGRATOR_INDEX,
    createCpHMDIntegrator,
    ncmcOnDeviceSwitch,
    splitPropagation,
    NCMC_INTEGRATOR_INDEX,
    SEGMENT_ORDERS,
    SEGMENT_ORDER_PERTURB_FIRST,
    SEGMENT_ORDER_SYMMETRIC,
)
from protonica.ncmc import NCMCDriver, NCMCMove, PropagationKernel, leapfrogReversedVelocities
from protonica.offsets import ProtonationLambdas
from protonica.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite
from protonica.moves import Proposal

_REFERENCE = mm.Platform.getPlatformByName("Reference")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _atom(name, index, charge, sigma=0.3, epsilon=0.5):
    return Atom(name, index, NonBondedParams(charge, sigma, epsilon))


def _three_state_site():
    return TitrationSite(
        residueIndex=0, residueName="X", currentState=0,
        protonationStates=[
            # Each state has different charge products (0.64, -0.18, -0.10), so the dynamics differ
            # at every lambda and a misplaced propagation block cannot cancel by accident.
            ProtonationState(atoms=[_atom("A", 0, 0.8), _atom("B", 1, 0.8)], protonCount=1),
            ProtonationState(atoms=[_atom("A", 0, -0.6), _atom("B", 1, 0.3)], protonCount=0),
            ProtonationState(atoms=[_atom("A", 0, 0.2), _atom("B", 1, -0.5)], protonCount=0),
        ],
    )


def _move_context(segmentOrder, stepsPerSegment, numSegments, on_device, constrained=False,
                  constraint_tolerance=1e-10):
    """
    Return a context with two titrating particles and, if ``constrained``, a rigid charged
    triatomic.

    The titrating particles are the three-state site above. The context uses the Reference platform
    in double precision. With ``on_device`` the switch is inside the propagator. Otherwise the host
    loop of the driver runs it. The constraint tolerance is tight, so that RATTLE does not limit the
    reversibility that the tests measure.
    """
    site = _three_state_site()
    system = mm.System()
    nb = mm.NonbondedForce()
    positions = [mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0)]
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    if constrained:
        # A rigid charged triatomic (three distance constraints), 0.5 nm away.
        for q, pos in ((-0.8, mm.Vec3(0.2, 0.5, 0.0)), (0.4, mm.Vec3(0.3, 0.5, 0.0)),
                       (0.4, mm.Vec3(0.2, 0.6, 0.0))):
            system.addParticle(8.0)
            nb.addParticle(q, 0.3, 0.5)
            positions.append(pos)
        system.addConstraint(2, 3, 0.1)
        system.addConstraint(2, 4, 0.1)
        system.addConstraint(3, 4, 0.1 * np.sqrt(2.0))
    lambdas = ProtonationLambdas([site])
    lambdas.register(nb)
    system.addForce(nb)
    kwargs = dict(vvConstraintTolerance=constraint_tolerance,
                  langevinConstraintTolerance=constraint_tolerance)
    if on_device:
        integ = createCpHMDIntegrator(titrationSites=[site], stepsPerSegment=stepsPerSegment,
                                      segmentOrder=segmentOrder, **kwargs)
    else:
        integ = createCpHMDIntegrator(**kwargs)
    ctx = mm.Context(system, integ, _REFERENCE)
    ctx.setPositions(positions * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1234)
    if constrained:
        ctx.applyConstraints(constraint_tolerance)
        ctx.applyVelocityConstraints(constraint_tolerance)
    lambdas.setStateVector(ctx, [site.currentState])
    move = NCMCMove(ctx, integ, lambdas, driver=NCMCDriver(
        numSegments=numSegments,
        propagationKernel=PropagationKernel(stepsPerSegment=stepsPerSegment,
                                             segmentOrder=segmentOrder)))
    return ctx, lambdas, move


def _phase_point(ctx):
    state = ctx.getState(getPositions=True, getVelocities=True)
    return (np.array(state.getPositions(asNumpy=True).value_in_unit(u.nanometer)),
            np.array(state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)))


def _reverse(ctx, move):
    """Reverse the momenta of the state of the structural (leapfrog) integrator in place, with
    projection."""
    md = move.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX)
    v = ctx.getState(getVelocities=True).getVelocities(asNumpy=True)
    ctx.setVelocities(leapfrogReversedVelocities(ctx, v, md.getStepSize(), groups=md.getIntegrationForceGroups()))
    ctx.applyVelocityConstraints(md.getConstraintTolerance())


def _reversed_velocities(ctx, move):
    """Return the reversed velocities for the current positions and state, without changing the
    context."""
    v = ctx.getState(getVelocities=True).getVelocities(asNumpy=True)
    _reverse(ctx, move)
    reversed_v = _phase_point(ctx)[1]
    ctx.setVelocities(v)
    return reversed_v


def _round_trip(segmentOrder, stepsPerSegment, numSegments, on_device, constrained=False):
    """
    Run a round trip and return its position and velocity mismatch and the sum of the two works.

    The round trip is a forward switch 0 -> 1 from (x0, v0), the momentum reversal and the reverse
    switch 1 -> 0 with the same program. Both switches are kept. It is done in the variables of the
    structural integrator, whose half-step velocities the switch converts at its ends. The end point
    is compared with the reversal of the start, R(x0, v0). All three results are zero for an exact
    time reversal.
    """
    ctx, lambdas, move = _move_context(segmentOrder, stepsPerSegment, numSegments, on_device,
                                       constrained=constrained)
    x0, v0 = _phase_point(ctx)
    target = _reversed_velocities(ctx, move)
    forward, back = (Proposal(sites=[0], oldStates=[0], newStates=[1]),
                     Proposal(sites=[0], oldStates=[1], newStates=[0]))
    workForward, cached = move.run(forward)
    move.accept(forward, cached)
    _reverse(ctx, move)
    work_back, cached = move.run(back)
    move.accept(back, cached)
    x2, v2 = _phase_point(ctx)
    return (np.abs(x2 - x0).max(), np.abs(v2 - target).max(),
            (workForward + work_back).value_in_unit(u.kilojoule_per_mole))


def _program(integrator):
    return [integrator.getComputationStep(i)[0] for i in range(integrator.getNumComputations())]


# ---------------------------------------------------------------------------
# The split and its validation
# ---------------------------------------------------------------------------

def test_split_is_symmetric_by_default_and_rejects_an_odd_count():
    assert SEGMENT_ORDER_SYMMETRIC in SEGMENT_ORDERS and SEGMENT_ORDER_PERTURB_FIRST in SEGMENT_ORDERS
    assert splitPropagation(50, SEGMENT_ORDER_SYMMETRIC) == (25, 25)
    assert splitPropagation(0, SEGMENT_ORDER_SYMMETRIC) == (0, 0)
    assert splitPropagation(5, SEGMENT_ORDER_PERTURB_FIRST) == (0, 5)
    with pytest.raises(ValueError, match="odd"):
        splitPropagation(5, SEGMENT_ORDER_SYMMETRIC)
    with pytest.raises(ValueError, match="segmentOrder"):
        splitPropagation(4, "sideways")
    with pytest.raises(ValueError, match="must not be negative"):
        splitPropagation(-2, SEGMENT_ORDER_SYMMETRIC)


def test_propagation_kernel_validates_its_order_at_construction():
    assert PropagationKernel().segmentOrder == SEGMENT_ORDER_SYMMETRIC
    assert PropagationKernel().split == (25, 25)
    assert PropagationKernel(stepsPerSegment=5, segmentOrder=SEGMENT_ORDER_PERTURB_FIRST).split == (0, 5)
    with pytest.raises(ValueError, match="odd"):
        PropagationKernel(stepsPerSegment=5)
    with pytest.raises(ValueError, match="segmentOrder"):
        PropagationKernel(stepsPerSegment=4, segmentOrder="sideways")


def test_createCpHMDIntegrator_rejects_an_odd_symmetric_segment():
    with pytest.raises(ValueError, match="odd"):
        createCpHMDIntegrator(titrationSites=[_three_state_site()], stepsPerSegment=3)
    with pytest.raises(ValueError, match="segmentOrder"):
        createCpHMDIntegrator(titrationSites=[_three_state_site()], stepsPerSegment=4,
                              segmentOrder="sideways")
    # The perturb-first order still accepts any count, and the plain propagator accepts no order.
    createCpHMDIntegrator(titrationSites=[_three_state_site()], stepsPerSegment=3,
                          segmentOrder=SEGMENT_ORDER_PERTURB_FIRST)
    createCpHMDIntegrator(segmentOrder=SEGMENT_ORDER_PERTURB_FIRST)


# ---------------------------------------------------------------------------
# The layout of the on-device program
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("segmentOrder, stepsPerSegment, before", [
    (SEGMENT_ORDER_SYMMETRIC, 6, 3), (SEGMENT_ORDER_SYMMETRIC, 20, 10), (SEGMENT_ORDER_SYMMETRIC, 0, 0),
    (SEGMENT_ORDER_PERTURB_FIRST, 6, 0), (SEGMENT_ORDER_PERTURB_FIRST, 5, 0)])
def test_program_places_perturbation_by_segment_order(segmentOrder, stepsPerSegment, before):
    # The work read is the first global computation of the program, and the propagation steps are
    # the ConstrainPositions calls. With the symmetric order half of them come before the read, and
    # with perturb-first none. The total is one segment in both cases.
    compound = createCpHMDIntegrator(titrationSites=[_three_state_site()],
                                     stepsPerSegment=stepsPerSegment, segmentOrder=segmentOrder)
    program = _program(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))
    first_global = program.index(mm.CustomIntegrator.ComputeGlobal)
    assert program[:first_global].count(mm.CustomIntegrator.ConstrainPositions) == before
    assert program.count(mm.CustomIntegrator.ConstrainPositions) == stepsPerSegment
    assert ncmcOnDeviceSwitch(compound.getIntegrator(NCMC_INTEGRATOR_INDEX)).segmentOrder == segmentOrder


# ---------------------------------------------------------------------------
# The round trip: forward switch, momentum flip, reverse switch
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("on_device", [False, True])
@pytest.mark.parametrize("stepsPerSegment, numSegments", [(2, 8), (20, 8), (10, 1), (0, 8)])
def test_symmetric_switch_is_its_own_time_reversal(on_device, stepsPerSegment, numSegments):
    # Velocity Verlet is time-reversible and the symmetric program is a palindrome. The reverse
    # switch from the momentum-reversed end point therefore returns to the reversal of the start to
    # round-off, and its work is exactly minus the forward work. In double precision on this small
    # system only floating-point noise remains.
    dx, dv, dw = _round_trip(SEGMENT_ORDER_SYMMETRIC, stepsPerSegment, numSegments, on_device)
    assert dx < 1e-12
    assert dv < 1e-11
    assert abs(dw) < 1e-9


@pytest.mark.parametrize("on_device", [False, True])
@pytest.mark.parametrize("stepsPerSegment, numSegments", [(2, 8), (20, 8), (10, 1)])
def test_perturb_first_switch_is_not_its_own_time_reversal(on_device, stepsPerSegment, numSegments):
    # The original order propagates a full block at every lambda except the first, and its reversed
    # protocol at every lambda except the last. The two differ by one block that moved from one end
    # of the switch to the other. The round trip then misses the start by far more than round-off,
    # and the back work is not minus the forward work. The symmetric segment removes this defect,
    # and the test makes sure that it cannot return unnoticed.
    dx, dv, dw = _round_trip(SEGMENT_ORDER_PERTURB_FIRST, stepsPerSegment, numSegments, on_device)
    assert dx > 1e-6
    assert abs(dw) > 1e-3


def test_perturb_first_without_propagation_is_reversible():
    # Without propagation there is no block that could be misplaced. The instantaneous switch is
    # reversible with either order, and the work equals the energy difference.
    dx, dv, dw = _round_trip(SEGMENT_ORDER_PERTURB_FIRST, 0, 8, on_device=True)
    assert dx == 0.0 and dv < 1e-12 and abs(dw) < 1e-9


@pytest.mark.parametrize("on_device", [False, True])
def test_symmetric_switch_round_trip_holds_with_constraints(on_device):
    # RATTLE is time-reversible to its tolerance. A system with a rigid molecule therefore returns
    # to within the tight constraint tolerance. The perturb-first order misses by orders of
    # magnitude more.
    dx_sym, dv_sym, dw_sym = _round_trip(SEGMENT_ORDER_SYMMETRIC, 10, 6, on_device, constrained=True)
    dx_leg, dv_leg, dw_leg = _round_trip(SEGMENT_ORDER_PERTURB_FIRST, 10, 6, on_device, constrained=True)
    assert dx_sym < 1e-7 and dv_sym < 1e-5 and abs(dw_sym) < 1e-5
    assert dx_leg > 1e3 * dx_sym and abs(dw_leg) > 1e-3


@pytest.mark.parametrize("segmentOrder", SEGMENT_ORDERS)
def test_host_and_device_paths_agree_with_constraints(segmentOrder):
    # The on-device program and the host loop are the same protocol for either order, with
    # constraints too. On Reference they give the same work and end point to round-off.
    results = []
    for on_device in (False, True):
        ctx, _, move = _move_context(segmentOrder, 10, 6, on_device, constrained=True)
        work, _ = move.run(Proposal(sites=[0], oldStates=[0], newStates=[2]))
        x, v = _phase_point(ctx)
        results.append((work.value_in_unit(u.kilojoule_per_mole), x, v))
    assert results[0][0] == pytest.approx(results[1][0], abs=1e-9)
    assert np.allclose(results[0][1], results[1][1], atol=1e-12)
    assert np.allclose(results[0][2], results[1][2], atol=1e-10)


# ---------------------------------------------------------------------------
# The hybrid engine keeps the perturb-first order
# ---------------------------------------------------------------------------

def test_hybrid_relaxation_driver_is_perturb_first():
    # The hybrid move is an instantaneous jump followed by a relaxation whose work is discarded. The
    # relaxation must therefore come after the perturbation, whatever the default is.
    from protonica.hybrid import HybridGBEngine
    driver = HybridGBEngine().relaxationDriver()
    assert driver.numSegments == 1
    assert driver.propagationKernel.segmentOrder == SEGMENT_ORDER_PERTURB_FIRST
    assert driver.propagationKernel.split == (0, HybridGBEngine().relaxationSteps)

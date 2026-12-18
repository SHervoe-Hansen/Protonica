"""
Tests of the segment order of the NCMC switch: where in a segment the perturbation sits.

The chain's reverse move is the reversed protocol run from the momentum-reversed end point, and
the Metropolis test is exact only if that move is the exact time reversal of the forward switch
(docs/theory/ncmc-detailed-balance.md). A perturbation changes the Hamiltonian, not the phase-space
point, so a switch is the composition of its propagation blocks at successive lambda values, and the
reversed protocol retraces it exactly only if the sequence of blocks is a palindrome. The symmetric
segment (propagate half, perturb, propagate half) makes it one; the original perturb-first segment
leaves one block shifted by one segment. These tests pin:

- the split of a segment and its validation (an odd count cannot be made symmetric),
- the layout of the on-device program under either order,
- the round trip: forward switch, momentum flip, reverse switch -- exact under the symmetric order
  (positions, velocities and work all return), and measurably not under perturb-first,
- the same on a system with constraints (RATTLE), and
- that the hybrid engine keeps the perturb-first order its instantaneous move requires.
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
from protonica.ncmc import NCMCDriver, NCMCMove, PropagationKernel, leapfrog_reversed_velocities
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
        residue_index=0, residue_name="X", current_state=0,
        protonation_states=[
            # Distinct charge products in every state (0.64, -0.18, -0.10), so that the dynamics
            # differ at every lambda and a misplaced propagation block cannot cancel by accident.
            ProtonationState(atoms=[_atom("A", 0, 0.8), _atom("B", 1, 0.8)], proton_count=1),
            ProtonationState(atoms=[_atom("A", 0, -0.6), _atom("B", 1, 0.3)], proton_count=0),
            ProtonationState(atoms=[_atom("A", 0, 0.2), _atom("B", 1, -0.5)], proton_count=0),
        ],
    )


def _move_context(segment_order, steps_per_segment, n_segments, on_device, constrained=False,
                  constraint_tolerance=1e-10):
    """
    Two titrating particles (the three-state site above) and, if ``constrained``, a rigid charged
    triatomic next to them, on the Reference platform (double precision). ``on_device`` puts the
    switch inside the propagator; otherwise the driver's host loop runs it. The constraint tolerance
    is tightened so that RATTLE does not limit the reversibility the tests measure.
    """
    site = _three_state_site()
    system = mm.System()
    nb = mm.NonbondedForce()
    positions = [mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0)]
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    if constrained:
        # A rigid triatomic (three distance constraints) carrying charges, 0.5 nm away.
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
    kwargs = dict(vv_constraint_tolerance=constraint_tolerance,
                  langevin_constraint_tolerance=constraint_tolerance)
    if on_device:
        integ = createCpHMDIntegrator(titration_sites=[site], steps_per_segment=steps_per_segment,
                                      segment_order=segment_order, **kwargs)
    else:
        integ = createCpHMDIntegrator(**kwargs)
    ctx = mm.Context(system, integ, _REFERENCE)
    ctx.setPositions(positions * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1234)
    if constrained:
        ctx.applyConstraints(constraint_tolerance)
        ctx.applyVelocityConstraints(constraint_tolerance)
    lambdas.set_state_vector(ctx, [site.current_state])
    move = NCMCMove(ctx, integ, lambdas, driver=NCMCDriver(
        n_segments=n_segments,
        propagation_kernel=PropagationKernel(steps_per_segment=steps_per_segment,
                                             segment_order=segment_order)))
    return ctx, lambdas, move


def _phase_point(ctx):
    state = ctx.getState(getPositions=True, getVelocities=True)
    return (np.array(state.getPositions(asNumpy=True).value_in_unit(u.nanometer)),
            np.array(state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)))


def _reverse(ctx, move):
    """The momentum reversal of the structural (leapfrog) integrator's state, in place, projected."""
    md = move.compound_integrator.getIntegrator(MD_INTEGRATOR_INDEX)
    v = ctx.getState(getVelocities=True).getVelocities(asNumpy=True)
    ctx.setVelocities(leapfrog_reversed_velocities(ctx, v, md.getStepSize(), groups=md.getIntegrationForceGroups()))
    ctx.applyVelocityConstraints(md.getConstraintTolerance())


def _reversed_velocities(ctx, move):
    """The reversal of the context's velocities at its positions and state, leaving the context as it is."""
    v = ctx.getState(getVelocities=True).getVelocities(asNumpy=True)
    _reverse(ctx, move)
    reversed_v = _phase_point(ctx)[1]
    ctx.setVelocities(v)
    return reversed_v


def _round_trip(segment_order, steps_per_segment, n_segments, on_device, constrained=False):
    """
    Forward switch 0 -> 1 from (x0, v0), kept, the momentum reversal, the reverse switch 1 -> 0 with
    the same program, kept -- in the variables of the structural integrator, whose half-step velocities
    the switch converts at its ends. Returns the position and velocity mismatch of the end point against
    the reversal of the start, R(x0, v0), and the sum of the two works, zero for an exact time reversal.
    """
    ctx, lambdas, move = _move_context(segment_order, steps_per_segment, n_segments, on_device,
                                       constrained=constrained)
    x0, v0 = _phase_point(ctx)
    target = _reversed_velocities(ctx, move)
    forward, back = (Proposal(sites=[0], old_states=[0], new_states=[1]),
                     Proposal(sites=[0], old_states=[1], new_states=[0]))
    work_forward, cached = move.run(forward)
    move.accept(forward, cached)
    _reverse(ctx, move)
    work_back, cached = move.run(back)
    move.accept(back, cached)
    x2, v2 = _phase_point(ctx)
    return (np.abs(x2 - x0).max(), np.abs(v2 - target).max(),
            (work_forward + work_back).value_in_unit(u.kilojoule_per_mole))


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
    with pytest.raises(ValueError, match="segment_order"):
        splitPropagation(4, "sideways")
    with pytest.raises(ValueError, match=">= 0"):
        splitPropagation(-2, SEGMENT_ORDER_SYMMETRIC)


def test_propagation_kernel_validates_its_order_at_construction():
    assert PropagationKernel().segment_order == SEGMENT_ORDER_SYMMETRIC
    assert PropagationKernel().split == (25, 25)
    assert PropagationKernel(steps_per_segment=5, segment_order=SEGMENT_ORDER_PERTURB_FIRST).split == (0, 5)
    with pytest.raises(ValueError, match="odd"):
        PropagationKernel(steps_per_segment=5)
    with pytest.raises(ValueError, match="segment_order"):
        PropagationKernel(steps_per_segment=4, segment_order="sideways")


def test_createCpHMDIntegrator_rejects_an_odd_symmetric_segment():
    with pytest.raises(ValueError, match="odd"):
        createCpHMDIntegrator(titration_sites=[_three_state_site()], steps_per_segment=3)
    with pytest.raises(ValueError, match="segment_order"):
        createCpHMDIntegrator(titration_sites=[_three_state_site()], steps_per_segment=4,
                              segment_order="sideways")
    # The legacy order still takes any count, and the plain propagator takes no order at all.
    createCpHMDIntegrator(titration_sites=[_three_state_site()], steps_per_segment=3,
                          segment_order=SEGMENT_ORDER_PERTURB_FIRST)
    createCpHMDIntegrator(segment_order=SEGMENT_ORDER_PERTURB_FIRST)


# ---------------------------------------------------------------------------
# The layout of the on-device program
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("segment_order, steps_per_segment, before", [
    (SEGMENT_ORDER_SYMMETRIC, 6, 3), (SEGMENT_ORDER_SYMMETRIC, 20, 10), (SEGMENT_ORDER_SYMMETRIC, 0, 0),
    (SEGMENT_ORDER_PERTURB_FIRST, 6, 0), (SEGMENT_ORDER_PERTURB_FIRST, 5, 0)])
def test_program_places_the_perturbation_where_the_order_says(segment_order, steps_per_segment, before):
    # The work read is the first global computation of the program; the propagation steps are
    # the ConstrainPositions calls. Half of them precede the read under the symmetric order, none
    # under perturb-first, and the total is the segment either way.
    compound = createCpHMDIntegrator(titration_sites=[_three_state_site()],
                                     steps_per_segment=steps_per_segment, segment_order=segment_order)
    program = _program(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))
    first_global = program.index(mm.CustomIntegrator.ComputeGlobal)
    assert program[:first_global].count(mm.CustomIntegrator.ConstrainPositions) == before
    assert program.count(mm.CustomIntegrator.ConstrainPositions) == steps_per_segment
    assert ncmcOnDeviceSwitch(compound.getIntegrator(NCMC_INTEGRATOR_INDEX)).segment_order == segment_order


# ---------------------------------------------------------------------------
# The round trip: forward switch, momentum flip, reverse switch
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("on_device", [False, True])
@pytest.mark.parametrize("steps_per_segment, n_segments", [(2, 8), (20, 8), (10, 1), (0, 8)])
def test_symmetric_switch_is_its_own_time_reversal(on_device, steps_per_segment, n_segments):
    # Velocity Verlet is time-reversible and the symmetric program is a palindrome, so the reverse
    # switch from the momentum-reversed end point lands back on the reversal of the start to
    # round-off, and its work is exactly minus the forward work. In double precision on this small system the only
    # residue is floating-point noise.
    dx, dv, dw = _round_trip(SEGMENT_ORDER_SYMMETRIC, steps_per_segment, n_segments, on_device)
    assert dx < 1e-12
    assert dv < 1e-11
    assert abs(dw) < 1e-9


@pytest.mark.parametrize("on_device", [False, True])
@pytest.mark.parametrize("steps_per_segment, n_segments", [(2, 8), (20, 8), (10, 1)])
def test_perturb_first_switch_is_not_its_own_time_reversal(on_device, steps_per_segment, n_segments):
    # The original order propagates a full block at every lambda but the initial one, and its
    # reversed protocol at every lambda but the final one, so the two differ by one block moved
    # from one end of the switch to the other. The round trip then misses the start by far more
    # than round-off, and the back work is not minus the forward work. This is the defect the
    # symmetric segment removes; the test documents it so that it cannot creep back unnoticed.
    dx, dv, dw = _round_trip(SEGMENT_ORDER_PERTURB_FIRST, steps_per_segment, n_segments, on_device)
    assert dx > 1e-6
    assert abs(dw) > 1e-3


def test_perturb_first_with_no_propagation_is_trivially_reversible():
    # Without propagation there is no block to misplace: the instantaneous switch is reversible
    # under either order (and the work telescopes to the energy difference).
    dx, dv, dw = _round_trip(SEGMENT_ORDER_PERTURB_FIRST, 0, 8, on_device=True)
    assert dx == 0.0 and dv < 1e-12 and abs(dw) < 1e-9


@pytest.mark.parametrize("on_device", [False, True])
def test_symmetric_switch_round_trip_holds_with_constraints(on_device):
    # RATTLE is time-reversible to its tolerance, so the round trip of a system with a rigid
    # molecule returns to within the (tightened) constraint tolerance, while the perturb-first
    # order misses by orders of magnitude more.
    dx_sym, dv_sym, dw_sym = _round_trip(SEGMENT_ORDER_SYMMETRIC, 10, 6, on_device, constrained=True)
    dx_leg, dv_leg, dw_leg = _round_trip(SEGMENT_ORDER_PERTURB_FIRST, 10, 6, on_device, constrained=True)
    assert dx_sym < 1e-7 and dv_sym < 1e-5 and abs(dw_sym) < 1e-5
    assert dx_leg > 1e3 * dx_sym and abs(dw_leg) > 1e-3


@pytest.mark.parametrize("segment_order", SEGMENT_ORDERS)
def test_host_and_device_paths_agree_with_constraints(segment_order):
    # The on-device program and the host-driven loop are the same protocol under either order,
    # constraints included: same work and same end point to round-off on Reference.
    results = []
    for on_device in (False, True):
        ctx, _, move = _move_context(segment_order, 10, 6, on_device, constrained=True)
        work, _ = move.run(Proposal(sites=[0], old_states=[0], new_states=[2]))
        x, v = _phase_point(ctx)
        results.append((work.value_in_unit(u.kilojoule_per_mole), x, v))
    assert results[0][0] == pytest.approx(results[1][0], abs=1e-9)
    assert np.allclose(results[0][1], results[1][1], atol=1e-12)
    assert np.allclose(results[0][2], results[1][2], atol=1e-10)


# ---------------------------------------------------------------------------
# The hybrid engine keeps the perturb-first order
# ---------------------------------------------------------------------------

def test_hybrid_relaxation_driver_is_perturb_first():
    # The hybrid move is an instantaneous jump followed by a relaxation whose work is discarded,
    # so the relaxation has to come after the perturbation whatever the default is.
    from protonica.hybrid import HybridGBOptions
    driver = HybridGBOptions().relaxationDriver()
    assert driver.n_segments == 1
    assert driver.propagation_kernel.segment_order == SEGMENT_ORDER_PERTURB_FIRST
    assert driver.propagation_kernel.split == (0, HybridGBOptions().relaxation_steps)

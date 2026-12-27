"""
Tests of the NCMC switch on a System with virtual sites (a four-site water such as OPC or TIP4P-Ew).

On the Reference and CPU platforms, OpenMM's ``CustomIntegrator`` places virtual sites only at the
end of each ``step()`` call. The on-device program writes a whole segment into one call. Every force
evaluation after the first drift would then see the massless M sites, which carry the negative
charge of a four-site water, where their parent atoms were before. OPC boxes would become NaN within
a switch. Even one velocity Verlet step per call would heat them, because its last kick comes after
the drift. The GPU platforms place virtual sites when a program applies constraints and are not
affected.

On the Reference and CPU platforms a System with virtual sites therefore gets the stepped program,
with one propagation step per call and every force evaluated before the drift of the call
(``stepped`` in ``protonica.integrator._createNCMCPropagator``). These tests check:

- its layout and bookkeeping (the counters and the number of calls of a switch),
- when it is needed, and that CpHSimulation writes it exactly then,
- that without virtual sites it matches the unrolled program to round-off, for velocity Verlet and
  the Langevin propagator and for either order,
- that with virtual sites it is its own time reversal (forward switch, momentum flip, reverse
  switch), which the unrolled program is not,
- that the unrolled and the plain propagators refuse a System with virtual sites on those platforms.
"""
import numpy as np
import pytest
import openmm as mm
from openmm import unit as u

from protonica.integrator import (
    LATE_VIRTUAL_SITE_PLATFORMS,
    NCMC_INTEGRATOR_INDEX,
    NCMC_SUBSTEPS_VARIABLE,
    NCMC_SUBSTEP_VARIABLE,
    SEGMENT_ORDERS,
    SEGMENT_ORDER_PERTURB_FIRST,
    SEGMENT_ORDER_SYMMETRIC,
    armNCMCSwitch,
    createCpHMDIntegrator,
    ncmcOnDeviceSwitch,
    steppedSwitchNeeded,
)
from protonica.moves import Proposal
from protonica.ncmc import NCMCDriver, NCMCMove, PropagationKernel, NCMCEngine
from protonica.offsets import ProtonationLambdas
from protonica.tests.test_segment_order import _phase_point, _reverse, _reversed_velocities, _three_state_site
from protonica.referenceenergies import ReferenceEnergies

_REFERENCE = mm.Platform.getPlatformByName("Reference")
#: four-site water with O-H 0.09572 nm, H-O-H 104.52 deg and M on the bisector (weights of TIP4P-Ew)
_OH, _HOH = 0.09572, np.radians(104.52)
_M_WEIGHTS = (0.786646558, 0.106676721, 0.106676721)


def _water_positions(origin, rotation):
    """Return O, H1 and H2 of a water at ``origin`` (nm), with its plane rotated by ``rotation``
    (radians) about z."""
    c, s = np.cos(rotation), np.sin(rotation)
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    h1 = turn @ np.array([_OH * np.sin(_HOH / 2), _OH * np.cos(_HOH / 2), 0.0])
    h2 = turn @ np.array([-_OH * np.sin(_HOH / 2), _OH * np.cos(_HOH / 2), 0.0])
    origin = np.asarray(origin, dtype=float)
    return [origin, origin + h1, origin + h2]


def _system(four_site):
    """
    Return ``(system, positions, nonbonded force)`` for the two particles of the three-state site
    among six rigid waters.

    The nonbonded method is NoCutoff. With ``four_site`` the negative charge of the waters is on a
    massless M site (a virtual site), otherwise on the oxygen.
    """
    system = mm.System()
    nb = mm.NonbondedForce()
    positions = [mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0)]
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    centers = [(0.2, 0.45, 0.0), (0.2, -0.45, 0.05), (-0.35, 0.1, 0.1), (0.75, -0.1, -0.1),
               (0.2, 0.05, 0.42), (0.2, -0.05, -0.42)]
    for k, center in enumerate(centers):
        o, h1, h2 = (system.addParticle(m) for m in (16.0, 1.008, 1.008))
        nb.addParticle(0.0 if four_site else -1.04, 0.3164, 0.68)
        nb.addParticle(0.52, 1.0, 0.0)
        nb.addParticle(0.52, 1.0, 0.0)
        water = _water_positions(center, 0.9 * k)
        positions += [mm.Vec3(*p) for p in water]
        system.addConstraint(o, h1, _OH)
        system.addConstraint(o, h2, _OH)
        system.addConstraint(h1, h2, 2 * _OH * np.sin(_HOH / 2))
        members = [o, h1, h2]
        if four_site:
            msite = system.addParticle(0.0)
            nb.addParticle(-1.04, 1.0, 0.0)
            system.setVirtualSite(msite, mm.ThreeParticleAverageSite(o, h1, h2, *_M_WEIGHTS))
            positions.append(mm.Vec3(*sum(w * p for w, p in zip(_M_WEIGHTS, water))))
            members.append(msite)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                nb.addException(members[i], members[j], 0.0, 1.0, 0.0)
    system.addForce(nb)
    return system, positions, nb


def _context(segmentOrder=SEGMENT_ORDER_SYMMETRIC, stepsPerSegment=10, numSegments=6, *, four_site=True,
             stepped=None, on_device=True, constraint_tolerance=1e-10, friction=None):
    """
    Return :func:`_system` on the Reference platform with an NCMC move on its site.

    ``stepped`` overrides the choice of the program. By default it is stepped exactly when there are
    virtual sites, as CpHSimulation decides.
    """
    site = _three_state_site()
    system, positions, nb = _system(four_site)
    lambdas = ProtonationLambdas([site])
    lambdas.register(nb)
    kwargs = dict(vvConstraintTolerance=constraint_tolerance, langevinConstraintTolerance=constraint_tolerance,
                  propagatorFriction=friction)
    if on_device:
        integ = createCpHMDIntegrator(titrationSites=[site], stepsPerSegment=stepsPerSegment,
                                      segmentOrder=segmentOrder,
                                      virtualSites=four_site if stepped is None else stepped, **kwargs)
    else:
        integ = createCpHMDIntegrator(**kwargs)
    ctx = mm.Context(system, integ, _REFERENCE)
    ctx.setPositions(positions * u.nanometer)
    ctx.applyConstraints(constraint_tolerance)
    ctx.computeVirtualSites()
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 4321)
    ctx.applyVelocityConstraints(constraint_tolerance)
    lambdas.setStateVector(ctx, [site.currentState])
    move = NCMCMove(ctx, integ, lambdas, driver=NCMCDriver(
        numSegments=numSegments,
        propagationKernel=PropagationKernel(stepsPerSegment=stepsPerSegment, segmentOrder=segmentOrder)))
    return ctx, move


def _round_trip(ctx, move):
    """Return the mismatch between the end point and the reversed start of a round trip, and the sum
    of the two works.

    The round trip is a kept forward switch 0 -> 1, a momentum reversal and a kept switch back 1 ->
    0. All values are zero for an exact time reversal."""
    x0, _ = _phase_point(ctx)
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


# ---------------------------------------------------------------------------
# Layout and bookkeeping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("segmentOrder", SEGMENT_ORDERS)
def test_stepped_program_takes_one_propagation_step_per_call(segmentOrder):
    compound = createCpHMDIntegrator(titrationSites=[_three_state_site()], stepsPerSegment=10,
                                     segmentOrder=segmentOrder, virtualSites=True)
    propagator = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    program = [propagator.getComputationStep(i)[0] for i in range(propagator.getNumComputations())]
    assert program.count(mm.CustomIntegrator.ConstrainPositions) == 1
    switch = ncmcOnDeviceSwitch(propagator)
    assert switch.stepped and switch.stepsPerSegment == 10 and switch.segmentOrder == segmentOrder
    assert switch.calls(400) == 4001                       # one step per call, and one more to close the last step
    armNCMCSwitch(propagator, {}, 7)
    assert propagator.getGlobalVariableByName(NCMC_SUBSTEPS_VARIABLE) == 70.0
    assert propagator.getGlobalVariableByName(NCMC_SUBSTEP_VARIABLE) == 0.0


def test_unrolled_and_zero_propagation_programs_not_stepped():
    # Each compound is kept alive while its propagator is read, because it owns the propagator.
    compound = createCpHMDIntegrator(titrationSites=[_three_state_site()], stepsPerSegment=10)
    unrolled = ncmcOnDeviceSwitch(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert not unrolled.stepped and unrolled.calls(400) == 400
    compound = createCpHMDIntegrator(titrationSites=[_three_state_site()], stepsPerSegment=0,
                                     virtualSites=True)
    instantaneous = ncmcOnDeviceSwitch(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert not instantaneous.stepped and instantaneous.calls(400) == 400


class _Platform:
    def __init__(self, name):
        self.name = name

    def getName(self):
        return self.name


def test_stepped_program_needed_on_late_virtual_site_platforms():
    with_sites, without = _system(True)[0], _system(False)[0]
    assert set(LATE_VIRTUAL_SITE_PLATFORMS) == {"Reference", "CPU"}
    for name in ("Reference", "CPU"):
        assert steppedSwitchNeeded(with_sites, _Platform(name))
        assert not steppedSwitchNeeded(without, _Platform(name))
    for name in ("CUDA", "OpenCL", "HIP"):              # these place virtual sites when they apply constraints
        assert not steppedSwitchNeeded(with_sites, _Platform(name))
    assert steppedSwitchNeeded(with_sites, None)          # OpenMM chooses the platform, so it must be exact on every one


@pytest.mark.parametrize("four_site", [False, True])
def test_cphsimulation_uses_stepped_program_for_virtual_sites(four_site):
    from protonica.cphsimulation import CpHSimulation
    from protonica.moves import MoveSet
    system, _positions, _nb = _system(four_site)
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [_three_state_site()], platform=_REFERENCE,
                        engine=NCMCEngine(freeze=None), moveSet=MoveSet(pairProbability=0.0),
                        referenceEnergies=ReferenceEnergies())
    switch = ncmcOnDeviceSwitch(sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert switch.stepped is four_site


# ---------------------------------------------------------------------------
# Without virtual sites: the unrolled switch, to round-off
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("friction", [None, 0.0 / u.picosecond])
@pytest.mark.parametrize("segmentOrder", SEGMENT_ORDERS)
def test_stepped_matches_unrolled_without_virtual_sites(segmentOrder, friction):
    # Velocity Verlet, and the Langevin (LFMiddle) propagator used in the relaxation of the hybrid
    # engine, made deterministic with zero friction.
    results = []
    for stepped in (False, True):
        ctx, move = _context(segmentOrder, 10, 6, four_site=False, stepped=stepped, friction=friction)
        work, _ = move.run(Proposal(sites=[0], oldStates=[0], newStates=[2]))
        x, v = _phase_point(ctx)
        results.append((work.value_in_unit(u.kilojoule_per_mole), x, v))
    (w0, x0, v0), (w1, x1, v1) = results
    assert w1 == pytest.approx(w0, abs=1e-8)
    assert np.abs(x1 - x0).max() < 1e-10
    assert np.abs(v1 - v0).max() < 1e-8


# ---------------------------------------------------------------------------
# With virtual sites: time reversal
# ---------------------------------------------------------------------------

def test_stepped_switch_is_reversible_with_virtual_sites():
    dx, dv, dw = _round_trip(*_context(SEGMENT_ORDER_SYMMETRIC, 10, 6, four_site=True))
    assert dx < 1e-7 and dv < 1e-5 and abs(dw) < 1e-5


def test_unrolled_switch_is_irreversible_with_virtual_sites(monkeypatch):
    # The stepped program removes this defect. Forces evaluated at M sites that are still where
    # their waters were at the start of the call make the propagation depend on how it is split into
    # calls. No reversed protocol can retrace that. The test bypasses the guard that now refuses it.
    import protonica.ncmc
    dx_stepped, _, dw_stepped = _round_trip(*_context(SEGMENT_ORDER_SYMMETRIC, 10, 6, four_site=True))
    monkeypatch.setattr(protonica.ncmc, "_refuseStaleVirtualSites", lambda *args, **kwargs: None)
    dx_unrolled, _, dw_unrolled = _round_trip(*_context(SEGMENT_ORDER_SYMMETRIC, 10, 6, four_site=True,
                                                       stepped=False))
    assert not np.isfinite(dx_unrolled) or dx_unrolled > 1e3 * max(dx_stepped, 1e-12)
    assert not np.isfinite(dw_unrolled) or abs(dw_unrolled) > 1e3 * max(abs(dw_stepped), 1e-12)


@pytest.mark.parametrize("on_device", [True, False])
def test_unrolled_and_host_switch_refuse_virtual_sites(on_device):
    ctx, move = _context(four_site=True, on_device=on_device, stepped=False)
    with pytest.raises(ValueError, match="virtual sites"):
        move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    # ... and leave the context at the start state
    assert ctx.getParameter(move._lambdas.globalName(0, 1)) == pytest.approx(0.0)


@pytest.mark.parametrize("mask", [False, True])
def test_user_propagator_is_accepted_with_virtual_sites(mask):
    # A stock OpenMM integrator places the virtual sites itself, and a user-written program is the
    # responsibility of its author. This also holds if it has the variable that keeps atoms fixed.
    own = mm.VerletIntegrator(0.001)
    if mask:
        own = mm.CustomIntegrator(0.001)
        own.addPerDofVariable("mobile", 1.0)
        own.addComputePerDof("v", "v + mobile*dt*f/m")       # one force evaluation, before anything moves
        own.addComputePerDof("x", "x + mobile*dt*v")
        own.addConstrainPositions()
    site = _three_state_site()
    system, positions, nb = _system(four_site=True)
    lambdas = ProtonationLambdas([site])
    lambdas.register(nb)
    compound = mm.CompoundIntegrator()
    compound.addIntegrator(mm.LangevinMiddleIntegrator(300, 1, 0.001))
    compound.addIntegrator(own)
    context = mm.Context(system, compound, _REFERENCE)
    context.setPositions(positions * u.nanometer)
    context.setVelocitiesToTemperature(300 * u.kelvin, 4321)
    lambdas.setStateVector(context, [site.currentState])
    driver = NCMCDriver(numSegments=4, propagationKernel=PropagationKernel(stepsPerSegment=2))
    start, _ = _phase_point(context)
    work, _ = NCMCMove(context, compound, lambdas, driver=driver).run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    assert np.isfinite(work.value_in_unit(u.kilojoule_per_mole))
    assert (_phase_point(context)[0] != start).any()         # it did propagate


def test_switch_without_propagation_accepts_virtual_sites():
    ctx, move = _context(SEGMENT_ORDER_PERTURB_FIRST, 0, 4, four_site=True, stepped=False)
    work, _ = move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    assert np.isfinite(work.value_in_unit(u.kilojoule_per_mole))

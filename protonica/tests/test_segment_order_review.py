"""
Review tests for the segment order of the NCMC switch, complementing ``test_segment_order.py``.

These pin what the first round of tests left open:

- the round trip with the per-DOF freeze mask in force (the production arrangement: the titrating
  residue pinned, the surroundings relaxing), on the host-driven and the on-device path;
- the host-driven loop and the on-device program agreeing with the mask on, under either order;
- chaining armed pieces (``armNCMCSwitch`` / ``step``, as a driver of one's own may do):
  two pieces reproduce one switch under either order, and the chain stays its own time reversal
  under the symmetric order;
- the on-device work after the structural integrator has moved the atoms, with no
  ``Context.setParameter`` in between (no stale cached energy);
- a legacy on-device program without the ``ncmc_symmetric`` marker reads as perturb-first, is
  refused by a symmetric driver, and runs identically to the current perturb-first program;
- the first law for the bookkeeping: the change of the total energy over a switch is the protocol
  work up to the shadow work of the integrator, under either order;
- Crooks/Jarzynski consistency of the default switch sampled from equilibrium on a cheap system;
- a live ``CpHSimulation`` titration with the default order on a system with constraints, and the
  round trip of its own move (freeze mask set by the simulation, program built by the simulation).
"""
import numpy as np
import pytest
import openmm as mm
import openmm.app as app
from openmm import unit as u

from protonica.cphsimulation import CpHSimulation
from protonica.integrator import (
    createCpHMDIntegrator,
    armNCMCSwitch,
    ncmcOnDeviceSwitch,
    readNCMCWork,
    setFrozenAtoms,
    _startVariable,
    _deltaVariable,
    MD_INTEGRATOR_INDEX,
    NCMC_INTEGRATOR_INDEX,
    NCMC_INDEX_VARIABLE,
    NCMC_LAMBDA_VARIABLE,
    NCMC_MOBILE_VARIABLE,
    NCMC_SEGMENTS_VARIABLE,
    NCMC_STEPS_PER_SEGMENT_VARIABLE,
    NCMC_SYMMETRIC_VARIABLE,
    NCMC_WORK_VARIABLE,
    SEGMENT_ORDERS,
    SEGMENT_ORDER_PERTURB_FIRST,
    SEGMENT_ORDER_SYMMETRIC,
)
from protonica.moves import Proposal, MoveSet
from protonica.ncmc import (NCMCDriver, NCMCMove, PropagationKernel, cacheState, restoreState,
                            leapfrogKick, leapfrogReversedVelocities, NCMCEngine)
from protonica.offsets import ProtonationLambdas
from protonica.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite
from protonica.tests._one_water import bundledEnergies

_REFERENCE = mm.Platform.getPlatformByName("Reference")
_KJ = u.kilojoule_per_mole
_NM = u.nanometer
_NMPS = u.nanometer / u.picosecond
_TOL = 1e-10
_KT = (u.MOLAR_GAS_CONSTANT_R * 300 * u.kelvin).value_in_unit(_KJ)


# ---------------------------------------------------------------------------
# A cluster: a rigid titrating diatomic in a shell of charged Lennard-Jones particles, one of them a
# rigid pair, all held together by a harmonic confinement. Nonperiodic, double precision.
# ---------------------------------------------------------------------------

def _site(dq):
    """Two states: the diatomic's dipole shrinks by ``dq`` on each atom in state 1."""
    return TitrationSite(residueIndex=0, residueName="T", currentState=0, protonationStates=[
        ProtonationState(atoms=[Atom("A", 0, NonBondedParams(0.5, 0.3, 0.4)),
                                Atom("B", 1, NonBondedParams(-0.5, 0.3, 0.4))], protonCount=1),
        ProtonationState(atoms=[Atom("A", 0, NonBondedParams(0.5 - dq, 0.3, 0.4)),
                                Atom("B", 1, NonBondedParams(-0.5 + dq, 0.3, 0.4))], protonCount=0),
    ])


def _cluster(dq=0.4, n_solvent=8, stepsPerSegment=None, segmentOrder=SEGMENT_ORDER_SYMMETRIC,
             vv_dt_fs=1.0, friction=5.0, seed=5):
    """
    Returns ``(system, site, lambdas, compound, context)``. ``stepsPerSegment=None`` gives the plain
    propagator (the host-driven loop); otherwise the on-device program for that segment and order.
    """
    rng = np.random.RandomState(3)
    site = _site(dq)
    system = mm.System()
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    positions = [mm.Vec3(0.0, 0.0, 0.0), mm.Vec3(0.25, 0.0, 0.0)]
    for _ in range(2):
        system.addParticle(14.0)
        nb.addParticle(0.0, 0.3, 0.4)
    system.addConstraint(0, 1, 0.25)
    for i in range(n_solvent):
        system.addParticle(18.0)
        nb.addParticle(0.3 if i % 2 else -0.3, 0.31, 0.6)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        positions.append(mm.Vec3(*(0.125 + d * rng.uniform(0.45, 0.6))))
    positions[3] = positions[2] + mm.Vec3(0.2, 0.0, 0.0)
    system.addConstraint(2, 3, 0.2)
    confine = mm.CustomExternalForce("0.5*k*((x-0.125)^2+y^2+z^2)")
    confine.addGlobalParameter("k", 200.0)
    for i in range(system.getNumParticles()):
        confine.addParticle(i, [])
    lambdas = ProtonationLambdas([site])
    lambdas.register(nb)
    system.addForce(nb)
    system.addForce(confine)
    kwargs = dict(vvStepSize=vv_dt_fs * u.femtosecond, langevinStepSize=1.0 * u.femtosecond,
                  vvConstraintTolerance=_TOL, langevinConstraintTolerance=_TOL,
                  langevinTemperature=300 * u.kelvin,
                  langevinFrictionCoefficient=friction / u.picosecond)
    if stepsPerSegment is None:
        compound = createCpHMDIntegrator(**kwargs)
    else:
        compound = createCpHMDIntegrator(titrationSites=[site], stepsPerSegment=stepsPerSegment,
                                         segmentOrder=segmentOrder, **kwargs)
    # The Reference platform serves every integrator from one random-number generator, which each
    # stochastic integrator reseeds when the context is created, and a seed of zero means a fresh
    # random one; so every sub-integrator gets a fixed seed here, before the context exists.
    for i in range(compound.getNumIntegrators()):
        setter = getattr(compound.getIntegrator(i), "setRandomNumberSeed", None)
        if setter is not None:
            setter(seed + i)
    context = mm.Context(system, compound, _REFERENCE)
    context.setPositions(positions * _NM)
    context.applyConstraints(_TOL)
    context.setVelocitiesToTemperature(300 * u.kelvin, 11)
    context.applyVelocityConstraints(_TOL)
    lambdas.setStateVector(context, [0])
    return system, site, lambdas, compound, context


def _phase(context):
    state = context.getState(getPositions=True, getVelocities=True)
    return (np.array(state.getPositions(asNumpy=True).value_in_unit(_NM)),
            np.array(state.getVelocities(asNumpy=True).value_in_unit(_NMPS)))


def _total_energy(context):
    state = context.getState(getEnergy=True)
    return (state.getPotentialEnergy() + state.getKineticEnergy()).value_in_unit(_KJ)


def _move(context, compound, lambdas, stepsPerSegment, numSegments, segmentOrder):
    return NCMCMove(context, compound, lambdas, driver=NCMCDriver(
        numSegments=numSegments,
        propagationKernel=PropagationKernel(stepsPerSegment=stepsPerSegment,
                                             segmentOrder=segmentOrder)))


def _reverse(context, move):
    """The momentum reversal of the structural (leapfrog) integrator's state, in place, projected."""
    md = move.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX)
    v = context.getState(getVelocities=True).getVelocities(asNumpy=True)
    context.setVelocities(leapfrogReversedVelocities(context, v, md.getStepSize(),
                                                       groups=md.getIntegrationForceGroups()))
    context.applyVelocityConstraints(md.getConstraintTolerance())


def _reversed_velocities(context, move):
    """The reversal of the context's velocities where it stands, leaving the context as it is."""
    v = context.getState(getVelocities=True).getVelocities(asNumpy=True)
    _reverse(context, move)
    reversed_v = _phase(context)[1]
    context.setVelocities(v)
    return reversed_v


def _round_trip(move, context):
    """
    Forward 0 -> 1 kept, momentum reversal, reverse 1 -> 0 kept, in the structural integrator's
    variables (the switch converts its half-step velocities at both ends); returns
    (dx, dv, W_F + W_R, x0, x2), dv against the reversal of the start.
    """
    x0, v0 = _phase(context)
    target = _reversed_velocities(context, move)
    forward, back = (Proposal(sites=[0], oldStates=[0], newStates=[1]),
                     Proposal(sites=[0], oldStates=[1], newStates=[0]))
    work_f, cached = move.run(forward)
    move.accept(forward, cached)
    _reverse(context, move)
    work_r, cached = move.run(back)
    move.accept(back, cached)
    x2, v2 = _phase(context)
    return (np.abs(x2 - x0).max(), np.abs(v2 - target).max(),
            (work_f + work_r).value_in_unit(_KJ), x0, x2)


# ---------------------------------------------------------------------------
# The freeze mask
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("on_device", [False, True])
@pytest.mark.parametrize("segmentOrder", SEGMENT_ORDERS)
def test_round_trip_with_the_freeze_mask(on_device, segmentOrder):
    # The production arrangement: the titrating residue (and one solvent particle) pinned by the
    # per-DOF mask while the rest relaxes. The pinned atoms never move under either order; the
    # round trip is exact only under the symmetric order.
    frozen = (0, 1, 4)
    stepsPerSegment, numSegments = 6, 5
    system, site, lambdas, compound, context = _cluster(
        stepsPerSegment=stepsPerSegment if on_device else None, segmentOrder=segmentOrder)
    setFrozenAtoms(compound.getIntegrator(NCMC_INTEGRATOR_INDEX), frozen, system.getNumParticles())
    move = _move(context, compound, lambdas, stepsPerSegment, numSegments, segmentOrder)
    dx, dv, dw, x0, x2 = _round_trip(move, context)
    assert np.array_equal(x2[list(frozen)], x0[list(frozen)])          # pinned atoms: not a bit
    if segmentOrder == SEGMENT_ORDER_SYMMETRIC:
        assert dx < 1e-12 and dv < 1e-10 and abs(dw) < 1e-9
    else:
        assert dx > 1e-6 and abs(dw) > 1e-3


@pytest.mark.parametrize("segmentOrder", SEGMENT_ORDERS)
def test_host_and_device_paths_agree_with_the_freeze_mask(segmentOrder):
    frozen = (0, 1, 4)
    results = []
    for on_device in (False, True):
        system, site, lambdas, compound, context = _cluster(
            stepsPerSegment=6 if on_device else None, segmentOrder=segmentOrder)
        setFrozenAtoms(compound.getIntegrator(NCMC_INTEGRATOR_INDEX), frozen, system.getNumParticles())
        move = _move(context, compound, lambdas, 6, 5, segmentOrder)
        work, _ = move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
        x, v = _phase(context)
        results.append((work.value_in_unit(_KJ), x, v))
    assert results[0][0] == pytest.approx(results[1][0], abs=1e-9)
    assert np.allclose(results[0][1], results[1][1], atol=1e-12)
    assert np.allclose(results[0][2], results[1][2], atol=1e-10)


# ---------------------------------------------------------------------------
# Chaining armed pieces
# ---------------------------------------------------------------------------

def _chained_switch(context, compound, lambdas, pieces, fromState, toState):
    """
    ``pieces``: fractions of the edge, in order, each with its segment count. Arm, step, read the
    work, and arm again from where the globals stand.
    """
    propagator = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    edge = lambdas.edge(0, fromState, toState)
    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
    work, lam = 0.0, 0.0
    try:
        lambdas.setState(context, 0, fromState)
        for frac, n_seg in pieces:
            coefficients = {name: (start + lam * delta, frac * delta) for name, (start, delta) in edge.items()}
            armNCMCSwitch(propagator, coefficients, n_seg)
            compound.step(n_seg)
            work += readNCMCWork(propagator)
            lam += frac
        lambdas.setState(context, 0, toState)
    finally:
        compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
    return work


@pytest.mark.parametrize("segmentOrder", SEGMENT_ORDERS)
def test_two_armed_pieces_reproduce_one_switch(segmentOrder):
    # A piece boundary falls between two segments, so a chain of pieces IS the single switch under
    # either order: same work, same end point.
    results = []
    for pieces in (((1.0, 8),), ((0.5, 4), (0.5, 4))):
        system, site, lambdas, compound, context = _cluster(stepsPerSegment=6, segmentOrder=segmentOrder)
        work = _chained_switch(context, compound, lambdas, pieces, 0, 1)
        x, v = _phase(context)
        results.append((work, x, v))
    assert results[0][0] == pytest.approx(results[1][0], abs=1e-9)
    assert np.allclose(results[0][1], results[1][1], atol=1e-12)
    assert np.allclose(results[0][2], results[1][2], atol=1e-10)


def test_chained_symmetric_pieces_are_their_own_time_reversal():
    # A time-symmetric arrangement of pieces (equal pieces here) under the symmetric segment order
    # is a palindrome as a whole, so the chained forward switch, momentum flip, chained reverse
    # switch returns to the start -- the property protocol_scan.py's symmetric-in-time family
    # relies on.
    system, site, lambdas, compound, context = _cluster(stepsPerSegment=6)
    x0, v0 = _phase(context)
    work_f = _chained_switch(context, compound, lambdas, ((0.25, 2), (0.5, 4), (0.25, 2)), 0, 1)
    x1, v1 = _phase(context)
    context.setVelocities((-v1).tolist() * _NMPS)
    work_r = _chained_switch(context, compound, lambdas, ((0.25, 2), (0.5, 4), (0.25, 2)), 1, 0)
    x2, v2 = _phase(context)
    assert np.abs(x2 - x0).max() < 1e-12
    assert np.abs(v2 + v0).max() < 1e-10
    assert abs(work_f + work_r) < 1e-9


# ---------------------------------------------------------------------------
# No stale energy after the structural integrator has moved the atoms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("segmentOrder", SEGMENT_ORDERS)
def test_on_device_work_is_evaluated_at_the_current_coordinates_after_md(segmentOrder):
    # stepsPerSegment = 0 and one segment: the work is U(1, x) - U(0, x) at the CURRENT x. After a
    # first switch has primed the program's cached energy, the Langevin integrator (index 0) moves
    # the atoms; the next switch is armed and stepped with no Context.setParameter in between, and
    # must still see the new coordinates.
    system, site, lambdas, compound, context = _cluster(stepsPerSegment=0, segmentOrder=segmentOrder)
    propagator = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    edge = lambdas.edge(0, 0, 1)

    def host_dU():
        u0 = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_KJ)
        for name, (start, delta) in edge.items():
            context.setParameter(name, start + delta)
        u1 = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_KJ)
        for name, (start, delta) in edge.items():
            context.setParameter(name, start)
        return u1 - u0

    def device_W():
        compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
        armNCMCSwitch(propagator, edge, 1)
        compound.step(1)
        compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
        work = readNCMCWork(propagator)
        for name, (start, delta) in edge.items():
            context.setParameter(name, start)
        return work

    first = device_W()                                   # primes the cached energy at x_0
    compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
    compound.step(200)
    second = device_W()
    assert second != pytest.approx(first, abs=1e-3)      # the atoms really moved
    assert second == pytest.approx(host_dU(), abs=1e-9)


# ---------------------------------------------------------------------------
# A legacy program without the marker
# ---------------------------------------------------------------------------

def _legacy_perturb_first_propagator(lambdas, stepsPerSegment, dt=1.0 * u.femtosecond):
    """The on-device program as the original code wrote it: no ``ncmc_symmetric`` global."""
    integrator = mm.CustomIntegrator(dt)
    integrator.setConstraintTolerance(_TOL)
    integrator.addPerDofVariable(NCMC_MOBILE_VARIABLE, 1.0)
    integrator.addPerDofVariable("x1", 0.0)
    integrator.addGlobalVariable(NCMC_WORK_VARIABLE, 0.0)
    integrator.addGlobalVariable(NCMC_INDEX_VARIABLE, 0.0)
    integrator.addGlobalVariable(NCMC_SEGMENTS_VARIABLE, 1.0)
    integrator.addGlobalVariable(NCMC_LAMBDA_VARIABLE, 0.0)
    integrator.addGlobalVariable(NCMC_STEPS_PER_SEGMENT_VARIABLE, float(stepsPerSegment))
    for name in lambdas.names():
        integrator.addGlobalVariable(_startVariable(name), 0.0)
        integrator.addGlobalVariable(_deltaVariable(name), 0.0)
    integrator.addComputeGlobal(NCMC_WORK_VARIABLE, f"{NCMC_WORK_VARIABLE} - energy")
    integrator.addComputeGlobal(NCMC_INDEX_VARIABLE, f"{NCMC_INDEX_VARIABLE} + 1")
    integrator.addComputeGlobal(NCMC_LAMBDA_VARIABLE, f"{NCMC_INDEX_VARIABLE}/{NCMC_SEGMENTS_VARIABLE}")
    for name in lambdas.names():
        integrator.addComputeGlobal(name, f"{_startVariable(name)} + {NCMC_LAMBDA_VARIABLE}*{_deltaVariable(name)}")
    integrator.addComputeGlobal(NCMC_WORK_VARIABLE, f"{NCMC_WORK_VARIABLE} + energy")
    for _ in range(stepsPerSegment):
        integrator.addComputePerDof("v", "v + mobile*0.5*dt*f/m")
        integrator.addComputePerDof("x", "x + mobile*dt*v")
        integrator.addComputePerDof("x1", "x")
        integrator.addConstrainPositions()
        integrator.addComputePerDof("v", "v + mobile*((x - x1)/dt + 0.5*dt*f/m)")
        integrator.addConstrainVelocities()
    return integrator


def test_legacy_program_without_the_marker_is_perturb_first_and_still_runs():
    system, site, lambdas, compound, context = _cluster(stepsPerSegment=5,
                                                        segmentOrder=SEGMENT_ORDER_PERTURB_FIRST)
    # The current perturb-first program, as the reference.
    move = _move(context, compound, lambdas, 5, 4, SEGMENT_ORDER_PERTURB_FIRST)
    x0, v0 = _phase(context)
    work_ref, _ = move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    x_ref, v_ref = _phase(context)

    # The same system under a hand-built legacy program.
    legacy = mm.CompoundIntegrator()
    legacy.addIntegrator(mm.LangevinMiddleIntegrator(300 * u.kelvin, 5.0 / u.picosecond, 1.0 * u.femtosecond))
    legacy.addIntegrator(_legacy_perturb_first_propagator(lambdas, 5))
    switch = ncmcOnDeviceSwitch(legacy.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert NCMC_SYMMETRIC_VARIABLE not in {
        legacy.getIntegrator(NCMC_INTEGRATOR_INDEX).getGlobalVariableName(i)
        for i in range(legacy.getIntegrator(NCMC_INTEGRATOR_INDEX).getNumGlobalVariables())}
    assert switch.segmentOrder == SEGMENT_ORDER_PERTURB_FIRST
    assert switch.stepsPerSegment == 5
    assert switch.driveable == frozenset(lambdas.names())

    context2 = mm.Context(system, legacy, _REFERENCE)
    context2.setPositions(x0 * _NM)
    context2.setVelocities(v0 * _NMPS)
    lambdas.setStateVector(context2, [0])
    # A driver asking for the (default) symmetric order refuses it loudly ...
    with pytest.raises(ValueError, match="segmentOrder"):
        _move(context2, legacy, lambdas, 5, 4, SEGMENT_ORDER_SYMMETRIC).run(
            Proposal(sites=[0], oldStates=[0], newStates=[1]))
    # ... and the failed attempt left the Context on the old-state vertex with x0 intact.
    assert lambdas.vertex(0, 0) == {name: context2.getParameter(name) for name in lambdas.names()}
    assert np.array_equal(_phase(context2)[0], x0)
    # A perturb-first driver runs it, and it is the same switch as the current perturb-first program.
    work, _ = _move(context2, legacy, lambdas, 5, 4, SEGMENT_ORDER_PERTURB_FIRST).run(
        Proposal(sites=[0], oldStates=[0], newStates=[1]))
    assert work.value_in_unit(_KJ) == pytest.approx(work_ref.value_in_unit(_KJ), abs=1e-9)
    x, v = _phase(context2)
    assert np.allclose(x, x_ref, atol=1e-12) and np.allclose(v, v_ref, atol=1e-10)


# ---------------------------------------------------------------------------
# The first law: the protocol work is the energy change up to the shadow work
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("segmentOrder", SEGMENT_ORDERS)
def test_total_energy_change_is_the_protocol_work_up_to_shadow_work(segmentOrder):
    # Only the perturbations change H; the propagation conserves it up to the O(dt^2) shadow work.
    # The two energy reads of a segment must therefore straddle nothing but the parameter change,
    # or H(end) - H(start) would drift away from W by a whole propagation block's worth.
    system, site, lambdas, compound, context = _cluster(stepsPerSegment=8, segmentOrder=segmentOrder)
    compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
    compound.step(300)
    move = _move(context, compound, lambdas, 8, 6, segmentOrder)
    # H at the switch's own synchronous velocities: at the start the structural integrator's half-step
    # velocity converted and projected, as the move starts the switch; at the end the switch's own
    masses = np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles())])
    def h(velocities):
        kinetic = 0.5 * float((masses[:, None] * velocities ** 2).sum())
        return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_KJ) + kinetic
    md = compound.getIntegrator(MD_INTEGRATOR_INDEX)
    u0 = _phase(context)[1]
    context.setVelocities((u0 + 0.5 * leapfrogKick(context, md.getStepSize())) * _NMPS)
    context.applyVelocityConstraints(md.getConstraintTolerance())
    h0 = h(_phase(context)[1])
    context.setVelocities(u0 * _NMPS)
    proposal = Proposal(sites=[0], oldStates=[0], newStates=[1])
    work, cached = move.run(proposal)
    h1 = h(_phase(context)[1])
    move.accept(proposal, cached)
    work = work.value_in_unit(_KJ)
    assert abs(work) > 50.0                                       # a real switch, not a no-op
    assert abs((h1 - h0) - work) < 0.05                           # shadow work at 1 fs: ~4e-3 here


# ---------------------------------------------------------------------------
# Crooks / Jarzynski consistency of the default switch
# ---------------------------------------------------------------------------

def _equilibrium_works(dq, fromState, toState, numSamples, md_steps, stepsPerSegment, numSegments, seed):
    system, site, lambdas, compound, context = _cluster(dq=dq, stepsPerSegment=stepsPerSegment, seed=seed)
    lambdas.setStateVector(context, [fromState])
    move = _move(context, compound, lambdas, stepsPerSegment, numSegments, SEGMENT_ORDER_SYMMETRIC)
    compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
    compound.step(2000)
    works = []
    for _ in range(numSamples):
        compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
        compound.step(md_steps)
        cached = cacheState(context)
        work, _ = move.run(Proposal(sites=[0], oldStates=[fromState], newStates=[toState]))
        works.append(work.value_in_unit(_KJ))
        restoreState(context, cached)                                # Crooks sampling: no acceptance
        lambdas.setStateVector(context, [fromState])
    return np.array(works)


def _jarzynski(works):
    x = -works / _KT
    m = x.max()
    return -_KT * (m + np.log(np.mean(np.exp(x - m))))


def _block_bootstrap_sigma(works_f, works_r, block, n_boot, rng):
    """
    Standard error of J(W_F) + J(W_R), the Jarzynski estimates of dF from the two directions, by a
    block bootstrap: the works are consecutive samples of one chain and stay correlated over several
    samples, which an independent-sample bootstrap would ignore.
    """
    def resample(works):
        n_blocks = len(works) // block
        return np.concatenate([works[j * block:(j + 1) * block] for j in rng.randint(0, n_blocks, n_blocks)])
    return np.std([_jarzynski(resample(works_f)) + _jarzynski(resample(works_r)) for _ in range(n_boot)])


def _bar(works_f, works_r):
    """Bennett's acceptance ratio, equal sample sizes, by bisection on its self-consistency equation."""
    def residual(dF):
        return (np.mean(1.0 / (1.0 + np.exp(np.clip((works_f - dF) / _KT, -500, 500))))
                - np.mean(1.0 / (1.0 + np.exp(np.clip((works_r + dF) / _KT, -500, 500)))))
    lo, hi = -500.0, 500.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(lo) * residual(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def test_default_switch_is_crooks_consistent_on_the_cluster():
    # Forward and reverse switches sampled from the two equilibria (the protonation state restored
    # after every switch) must agree on the free-energy difference: Jarzynski in either direction
    # and BAR within the statistical error, and the second law in both directions. A small charge
    # change keeps the work spread below kT so that the exponential averages are well conditioned;
    # 1 ps of Langevin dynamics between samples leaves them correlated over a few samples, which the
    # block bootstrap of the error accounts for.
    n, dq = 300, 0.06
    works_f = _equilibrium_works(dq, 0, 1, n, 1000, 4, 4, seed=21)
    works_r = _equilibrium_works(dq, 1, 0, n, 1000, 4, 4, seed=22)
    dF_f, dF_r, dF_bar = _jarzynski(works_f), -_jarzynski(works_r), _bar(works_f, works_r)
    sigma = max(_block_bootstrap_sigma(works_f, works_r, 20, 200, np.random.RandomState(0)), 0.05)  # of dF_f - dF_r
    assert works_f.std() < _KT and works_r.std() < _KT                # the regime the test is built for
    assert abs(dF_f - dF_r) < 4 * sigma
    assert abs(dF_bar - 0.5 * (dF_f + dF_r)) < 4 * sigma
    assert works_f.mean() > dF_bar - 3 * works_f.std() / np.sqrt(n)   # <W_F> >= dF
    assert works_r.mean() > -dF_bar - 3 * works_r.std() / np.sqrt(n)  # <W_R> >= -dF


# ---------------------------------------------------------------------------
# A live CpHSimulation with the default order, constraints and the freeze mask it sets itself
# ---------------------------------------------------------------------------

def _live_simulation(n_waters=6, perturbationSteps=3, propagationSteps=4, seed=None, freeze=None):
    """
    A titratable 'AS4' residue (two atoms, rigid) in a confined cluster of rigid three-site
    'HOH' molecules. Everything moves during a switch, with RATTLE on the constraints; with
    freeze='solute' CpHSimulation pins the residue, and the waters alone relax.
    """
    system = mm.System()
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    top = app.Topology()
    chain = top.addChain(id="A")
    res = top.addResidue("AS4", chain, id="1")
    top.addAtom("OD1", app.element.oxygen, res)
    top.addAtom("HD11", app.element.hydrogen, res)
    positions = [mm.Vec3(0.0, 0.0, 0.0), mm.Vec3(0.1, 0.0, 0.0)]
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addConstraint(0, 1, 0.1)
    # The waters sit on the six octahedral directions, 0.5 nm out, each with its hydrogens pointing
    # along two tangents, so no two molecules overlap; the energy is minimized below anyway.
    directions = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    for i in range(n_waters):
        hoh = top.addResidue("HOH", chain, id=str(i + 2))
        top.addAtom("O", app.element.oxygen, hoh)
        top.addAtom("H1", app.element.hydrogen, hoh)
        top.addAtom("H2", app.element.hydrogen, hoh)
        base = system.getNumParticles()
        for mass, q, sig, eps in ((16.0, -0.8, 0.315, 0.6), (1.0, 0.4, 0.1, 0.0), (1.0, 0.4, 0.1, 0.0)):
            system.addParticle(mass)
            nb.addParticle(q, sig, eps)
        system.addConstraint(base, base + 1, 0.1)
        system.addConstraint(base, base + 2, 0.1)
        system.addConstraint(base + 1, base + 2, 0.16)
        d = directions[i % 6]
        t1 = np.roll(d, 1)
        t2 = np.cross(d, t1)
        o = np.array([0.05, 0.0, 0.0]) + 0.5 * d
        positions += [mm.Vec3(*o), mm.Vec3(*(o + 0.1 * t1)), mm.Vec3(*(o + 0.1 * (0.6 * t2 - 0.8 * t1)))]
    confine = mm.CustomExternalForce("0.5*k*((x-0.05)^2+y^2+z^2)")
    confine.addGlobalParameter("k", 200.0)
    for i in range(system.getNumParticles()):
        confine.addParticle(i, [])
    system.addForce(nb)
    system.addForce(confine)
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0, protonationStates=[
        ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.8, 0.3, 0.5)),
                                Atom("HD11", 1, NonBondedParams(0.0, 0.3, 0.5))], protonCount=0),
        ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.5, 0.3, 0.5)),
                                Atom("HD11", 1, NonBondedParams(0.4, 0.3, 0.5))], protonCount=1),
    ])
    compound = createCpHMDIntegrator(langevinTemperature=300 * u.kelvin,
                                     langevinStepSize=1.0 * u.femtosecond, vvStepSize=1.0 * u.femtosecond,
                                     langevinConstraintTolerance=_TOL, vvConstraintTolerance=_TOL)
    compound.getIntegrator(MD_INTEGRATOR_INDEX).setRandomNumberSeed(17)
    sim = CpHSimulation(top, system, compound, [site], platform=_REFERENCE,
                        engine=NCMCEngine(perturbationSteps=perturbationSteps,
                                          propagationSteps=propagationSteps, freeze=freeze),
                        seed=seed,
                        referenceEnergies=bundledEnergies())
    sim.context.setPositions(positions * _NM)
    sim.context.applyConstraints(_TOL)
    sim.minimizeEnergy(maxIterations=200)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 7)
    sim.context.applyVelocityConstraints(_TOL)
    return sim, site


@pytest.mark.parametrize("freeze, held", [(None, set()), ("solute", {0, 1})])          # (AS4 is all of the solute)
def test_live_cphsimulation_titrates_with_the_default_order_and_constraints(freeze, held):
    sim, site = _live_simulation(seed=4321, freeze=freeze)
    switch = ncmcOnDeviceSwitch(sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert switch.segmentOrder == SEGMENT_ORDER_SYMMETRIC and switch.stepsPerSegment == 4
    assert set(sim.frozenAtoms or ()) == held
    # A pH at which the site is undecided: the chemical bias of 0 -> 1 (one proton gained) is
    # ln10*RT*(pH - pKa) + dG_ref, so the pH is chosen to cancel the instantaneous energy change
    # of the move at the starting configuration, leaving the sweeps to accept and reject by the work.
    from protonica.titration import protonationBias
    manager = sim.titration
    proposal = Proposal(sites=[0], oldStates=[0], newStates=[1])
    rt = sim._RT()
    bias_at_zero = protonationBias(proposal, manager.titrationData.titrationSites, manager.pKaMap,
                                    manager.referenceEnergies.asDict(), 0.0, rt).value_in_unit(_KJ)
    u0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_KJ)
    sim._lambdas.setState(sim.context, 0, 1)
    u1 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_KJ)
    sim._lambdas.setState(sim.context, 0, 0)
    sim.pH = (-(u1 - u0) - bias_at_zero) / (np.log(10.0) * rt.value_in_unit(_KJ))
    sim.titrationInterval = 25
    sim.run(10 * 25)                                                    # ten sweeps, 25 steps apart
    assert manager.numAttempts >= 3                                     # switches really ran
    assert sim.context.getStepCount() == 10 * 25                       # the switch left no steps on the clock
    # The Context sits exactly on the vertex of the state the bookkeeping says it is in.
    state = sim.protonation.getStateVector()[0]
    assert {name: sim.context.getParameter(name) for name in sim._lambdas.names()} == sim._lambdas.vertex(0, state)
    # The constraints survived the switches.
    x = _phase(sim.context)[0]
    assert np.linalg.norm(x[0] - x[1]) == pytest.approx(0.1, abs=1e-6)
    for i in range(6):
        o = 2 + 3 * i
        assert np.linalg.norm(x[o] - x[o + 1]) == pytest.approx(0.1, abs=1e-6)
        assert np.linalg.norm(x[o + 1] - x[o + 2]) == pytest.approx(0.16, abs=1e-6)


@pytest.mark.parametrize("freeze", [None, "solute"])
def test_cphsimulation_move_round_trip_is_exact_with_its_own_mask_and_program(freeze):
    # The production object graph end to end: the program CpHSimulation built (symmetric, on the
    # device), the mask it set (nothing, or the titrating residue pinned), rigid solvent under RATTLE.
    sim, site = _live_simulation(propagationSteps=6, perturbationSteps=4, freeze=freeze)
    sim.pH = 4.0
    sim.compoundIntegrator.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
    sim.compoundIntegrator.step(100)
    # Start on the constraint manifold (see the next test for what happens otherwise).
    sim.context.applyVelocityConstraints(_TOL)
    move = sim.titration.ncmcMove
    dx, dv, dw, x0, x2 = _round_trip(move, sim.context)
    assert np.array_equal(x2[:2], x0[:2]) or freeze is None            # the pinned residue
    assert dx < 1e-9 and dv < 1e-7 and abs(dw) < 1e-7                  # RATTLE at 1e-10 tolerance


def test_round_trip_from_langevin_velocities_projects_them_onto_the_constraint_manifold():
    # Not a segment-order effect, but easy to mistake for one when measuring round trips in a
    # running simulation: the LFMiddle Langevin
    # integrator leaves the velocities slightly off the constraint manifold (its random kick comes
    # after its velocity-constraint step). Every velocity change of the move projects onto the
    # constraints, so the round trip returns the projected reversal of v0, exactly, and not its raw
    # reversal; positions and the work round-trip exactly, and never depend on the discarded component.
    sim, site = _live_simulation(propagationSteps=6, perturbationSteps=4)
    sim.pH = 4.0
    sim.compoundIntegrator.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
    sim.compoundIntegrator.step(100)
    move = sim.titration.ncmcMove
    md = sim.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX)
    x0, v0 = _phase(sim.context)
    raw = leapfrogReversedVelocities(sim.context, v0 * _NMPS, md.getStepSize(),
                                       groups=md.getIntegrationForceGroups()).value_in_unit(_NMPS)
    dx, dv, dw, _, _ = _round_trip(move, sim.context)
    x2, v2 = _phase(sim.context)
    assert dx < 1e-12 and abs(dw) < 1e-8
    assert dv < 1e-10                                                  # the projected reversal returns ...
    assert np.abs(v2 - raw).max() > 1e-3                               # ... not the raw one
"""
Unit + integration tests for protonica.ncmc, the nonequilibrium candidate Monte Carlo (NCMC)
switching machinery, plus one live end-to-end constant-pH stage.

The module was previously exercised only transitively; these tests pin the work protocol
directly:
- WorkAccumulator bookkeeping,
- cache/restore of the Context,
- the lambda schedule,
- NCMCDriver.run -- including the exact identity that with NO propagation the accumulated
  work telescopes to Delta U = U(final) - U(initial),
- suspendBarostats / suspendThermostats and the fixed-volume, own-momenta switch they
  guarantee, whatever propagator sits at index 1,
- NCMCMove.run/reject and its restore-on-exception guard,
and finally a live runNCMCStage that drives a real switch + acceptance + apply/reject.
"""
import numpy as np
import pytest
import openmm as mm
from openmm import unit as u

from protonica.ncmc import (
    cacheState,
    restoreState,
    suspendBarostats,
    suspendThermostats,
    WorkAccumulator,
    PropagationKernel,
    NCMCDriver,
    NCMCEngine,
    NCMCMove,
    leapfrogKick,
    leapfrogReversedVelocities,
)
from protonica.integrator import (createCpHMDIntegrator,
                                  MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX,
                                  SEGMENT_ORDER_PERTURB_FIRST, SEGMENT_ORDER_SYMMETRIC)
from protonica.cphsimulation import CpHSimulation
from protonica.offsets import ProtonationLambdas
from protonica.titration_data import (
    Atom, NonBondedParams, ProtonationState, TitrationSite,
)
from protonica.moves import Proposal, MoveSet
from protonica.tests._direct_writes import writeInterpolated
from protonica.tests._one_water import bundledEnergies
from protonica.tests._seeds import seedIntegrators

# A never-driven ProtonationLambdas, for constructor-guard tests that never run a switch.
_LAMBDAS_STUB = ProtonationLambdas([])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _atom(name, index, charge, sigma=0.3, epsilon=0.5):
    return Atom(name, index, NonBondedParams(charge, sigma, epsilon))


def _two_charge_context(q0=0.8, q1=0.8, r=0.4):
    """Two particles a distance r apart (NoCutoff Coulomb), on a CpHMD compound integrator."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for q in (q0, q1):
        system.addParticle(12.0)
        nb.addParticle(q, 0.3, 0.5)
    system.addForce(nb)
    integ = createCpHMDIntegrator()
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(r, 0, 0)] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1234)
    return system, nb, integ, ctx


def _make_barostat(kind):
    """One barostat of each flavor OpenMM ships, all attempting a volume move every step."""
    if kind == "isotropic":
        return mm.MonteCarloBarostat(1.0 * u.bar, 298.15 * u.kelvin, 1)
    if kind == "anisotropic":
        return mm.MonteCarloAnisotropicBarostat(
            mm.Vec3(1.0, 1.0, 1.0) * u.bar, 298.15 * u.kelvin, True, True, True, 1)
    if kind == "membrane":
        return mm.MonteCarloMembraneBarostat(
            1.0 * u.bar, 0.0 * u.bar * u.nanometer, 298.15 * u.kelvin,
            mm.MonteCarloMembraneBarostat.XYIsotropic, mm.MonteCarloMembraneBarostat.ZFree, 1)
    if kind == "flexible":
        return mm.MonteCarloFlexibleBarostat(1.0 * u.bar, 298.15 * u.kelvin, 1)
    raise AssertionError(f"unknown barostat kind {kind!r}")


def _barostat_context(kind="isotropic", ncmcIntegrator=None, box=2.5, n=64):
    """
    A periodic Lennard-Jones gas under a seeded barostat, on a two-integrator compound.

    A dilute gas far from its equilibrium density, so an active barostat resizes the box
    unmistakably within a couple of hundred steps. ``ncmcIntegrator`` replaces the propagator at
    index 1: pass a stock OpenMM integrator (or any CustomIntegrator carrying
    ``addUpdateContextState``) to model a user-supplied propagator that does let a barostat act,
    which is exactly the case suspendBarostats has to cover.
    """
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.9 * u.nanometer)
    positions = np.random.default_rng(0).uniform(0.0, box, size=(n, 3))
    for _ in range(n):
        system.addParticle(39.948 * u.amu)                     # argon
        nb.addParticle(0.0, 0.34 * u.nanometer, 0.996 * u.kilojoule_per_mole)
    system.addForce(nb)

    barostat = _make_barostat(kind)
    barostat.setRandomNumberSeed(31)
    system.addForce(barostat)

    if ncmcIntegrator is None:
        compound = createCpHMDIntegrator()
    else:
        compound = mm.CompoundIntegrator()
        compound.addIntegrator(mm.LangevinMiddleIntegrator(
            298.15 * u.kelvin, 1.0 / u.picosecond, 2.0 * u.femtosecond))
        compound.addIntegrator(ncmcIntegrator)
    seedIntegrators(compound, 17)

    ctx = mm.Context(system, compound, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions * u.nanometer)
    ctx.setVelocitiesToTemperature(298.15 * u.kelvin, 5)
    return system, barostat, compound, ctx


def _volume(ctx):
    a, b, c = ctx.getState().getPeriodicBoxVectors()
    return (a[0] * b[1] * c[2]).value_in_unit(u.nanometer ** 3)


def _thermostat_context(ncmcIntegrator=None, collision_frequency=1000.0, n=32):
    """
    Free particles under a seeded AndersenThermostat, on a two-integrator compound.

    The system carries no forces beyond the thermostat itself, so a plain velocity-Verlet
    propagator leaves the velocities EXACTLY unchanged and any difference is a thermostat
    collision and nothing else. The collision frequency is deliberately extreme (1000/ps against a
    2 fs step is a ~86% chance per particle per step) to make that difference unmissable.
    ``ncmcIntegrator`` replaces the propagator at index 1, as in ``_barostat_context``.
    """
    system = mm.System()
    for _ in range(n):
        system.addParticle(12.0)
    thermostat = mm.AndersenThermostat(298.15 * u.kelvin, collision_frequency / u.picosecond)
    thermostat.setRandomNumberSeed(31)
    system.addForce(thermostat)

    if ncmcIntegrator is None:
        compound = createCpHMDIntegrator()
    else:
        compound = mm.CompoundIntegrator()
        compound.addIntegrator(mm.LangevinMiddleIntegrator(
            298.15 * u.kelvin, 1.0 / u.picosecond, 2.0 * u.femtosecond))
        compound.addIntegrator(ncmcIntegrator)
    seedIntegrators(compound, 17)

    ctx = mm.Context(system, compound, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(np.zeros((n, 3)) * u.nanometer)
    ctx.setVelocitiesToTemperature(298.15 * u.kelvin, 5)
    return system, thermostat, compound, ctx


def _collision_frequency(ctx):
    return ctx.getParameter(mm.AndersenThermostat.CollisionFrequency())


def _velocities(ctx):
    return (ctx.getState(getVelocities=True).getVelocities(asNumpy=True)
            .value_in_unit(u.nanometer / u.picosecond))


def _potential(ctx, nb, atoms, lam):
    """Set the nonbonded params to a single alchemical state and return the potential energy."""
    writeInterpolated(nb, atoms, atoms, lam)            # from == to: just writes them
    nb.updateParametersInContext(ctx)
    return ctx.getState(getEnergy=True).getPotentialEnergy()


def _linear_apply_at(ctx, nb, a_from, a_to):
    """
    Build the ``applyAt(lam)`` closure that the driver expects, with direct writes behind it.

    The driver does not know how a switch is realized; the caller supplies a closure that puts
    the system at fraction ``lam`` of the switch. Here it writes the parameters into the force
    (``setParticleParameters`` + ``updateParametersInContext``), which is exactly the linear
    interpolation the driver tests want and keeps them independent of the offset machinery
    (offsets are exercised through :class:`NCMCMove` below and in test_offsets.py).
    """
    def applyAt(lam):
        writeInterpolated(nb, a_from, a_to, lam)
        nb.updateParametersInContext(ctx)

    return applyAt


# ---------------------------------------------------------------------------
# WorkAccumulator
# ---------------------------------------------------------------------------

def test_work_accumulator_add_value_reset():
    w = WorkAccumulator()
    assert w.value().value_in_unit(u.kilojoule_per_mole) == pytest.approx(0.0)
    w.add(2.0 * u.kilojoule_per_mole)
    w.add(3.0 * u.kilojoule_per_mole)
    assert w.value().value_in_unit(u.kilojoule_per_mole) == pytest.approx(5.0)
    w.reset()
    assert w.value().value_in_unit(u.kilojoule_per_mole) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# cacheState / restoreState
# ---------------------------------------------------------------------------

def test_cache_and_restore_state_roundtrip():
    _, _, _, ctx = _two_charge_context()
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)        # real velocities to cache
    v0 = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
        u.nanometer / u.picosecond)
    cached = cacheState(ctx)
    ctx.setPositions([mm.Vec3(5, 5, 5), mm.Vec3(9, 9, 9)] * u.nanometer)
    ctx.setVelocitiesToTemperature(900 * u.kelvin, 99)        # clobber BOTH position and velocity
    restoreState(ctx, cached)
    pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    vel = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
        u.nanometer / u.picosecond)
    assert np.allclose(pos[0], [0, 0, 0])
    assert np.allclose(pos[1], [0.4, 0, 0])
    assert np.allclose(vel, v0)                               # velocities restored too, not just positions


def test_cache_and_restore_state_restores_box_vectors():
    # cacheState/restoreState also snapshot the periodic box vectors, so a box change during the
    # switch (e.g. a barostat move) is reverted on restore/reject.
    _, _, _, ctx = _two_charge_context()
    box0 = ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
    cached = cacheState(ctx)
    ctx.setPeriodicBoxVectors(mm.Vec3(5, 0, 0) * u.nanometer,
                              mm.Vec3(0, 6, 0) * u.nanometer,
                              mm.Vec3(0, 0, 7) * u.nanometer)      # clobber the box
    restoreState(ctx, cached)
    box1 = ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
    assert np.allclose(box1, box0)


# ---------------------------------------------------------------------------
# suspendBarostats
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["isotropic", "anisotropic", "membrane", "flexible"])
def test_suspend_barostats_disables_and_restores_every_flavor(kind):
    # All four barostats OpenMM ships are recognized, not just the isotropic one.
    _, barostat, _, ctx = _barostat_context(kind)
    assert barostat.getFrequency() == 1
    with suspendBarostats(ctx) as suspended:
        assert len(suspended) == 1
        assert barostat.getFrequency() == 0
    assert barostat.getFrequency() == 1


def test_suspend_barostats_reaches_the_live_context():
    # The suspension has to reach the RUNNING context, not merely a Python-side copy of the force,
    # so the same barostatted MD steps must leave the box alone inside the block and resize it
    # outside. This also pins that zeroing the frequency needs no Context.reinitialize.
    _, _, compound, ctx = _barostat_context()
    compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)

    with suspendBarostats(ctx):
        volume_before = _volume(ctx)
        compound.step(200)
        assert _volume(ctx) == pytest.approx(volume_before, rel=1e-12)

    volume_before = _volume(ctx)
    compound.step(200)
    assert _volume(ctx) != pytest.approx(volume_before, rel=1e-12)


def test_suspend_barostats_restores_frequency_on_exception():
    # A switch that dies mid-protocol must not leave the barostat switched off for the rest of
    # the run, which would silently turn the remaining sampling into NVT.
    _, barostat, _, ctx = _barostat_context()
    with pytest.raises(RuntimeError):
        with suspendBarostats(ctx):
            raise RuntimeError("switch failed mid-protocol")
    assert barostat.getFrequency() == 1


def test_an_interrupt_as_a_barostat_is_switched_off_switches_it_on_again(monkeypatch):
    _, barostat, _, ctx = _barostat_context()
    setFrequency = mm.MonteCarloBarostat.setFrequency

    def interrupted(force, frequency):
        setFrequency(force, frequency)
        if frequency == 0:
            raise KeyboardInterrupt

    monkeypatch.setattr(mm.MonteCarloBarostat, "setFrequency", interrupted)
    with pytest.raises(KeyboardInterrupt):
        with suspendBarostats(ctx):
            pytest.fail("the block was entered")
    assert barostat.getFrequency() == 1


def test_suspend_barostats_restores_the_original_frequency():
    _, barostat, _, ctx = _barostat_context()
    barostat.setFrequency(25)
    with suspendBarostats(ctx):
        assert barostat.getFrequency() == 0
    assert barostat.getFrequency() == 25


def test_suspend_barostats_leaves_an_already_disabled_barostat_alone():
    # Frequency 0 already means "off". It is not reported as suspended and, more importantly, the
    # restore must not switch it on -- that would start sampling the box in a run whose barostat
    # was deliberately disabled.
    _, barostat, _, ctx = _barostat_context()
    barostat.setFrequency(0)
    with suspendBarostats(ctx) as suspended:
        assert suspended == []
        assert barostat.getFrequency() == 0
    assert barostat.getFrequency() == 0


def test_suspend_barostats_without_a_barostat_is_a_noop():
    _, _, _, ctx = _two_charge_context()
    with suspendBarostats(ctx) as suspended:
        assert suspended == []


# ---------------------------------------------------------------------------
# suspendThermostats
# ---------------------------------------------------------------------------

def test_suspend_thermostats_disables_and_restores_the_collision_frequency():
    _, _, _, ctx = _thermostat_context()
    with suspendThermostats(ctx) as suspended:
        assert len(suspended) == 1
        assert _collision_frequency(ctx) == pytest.approx(0.0)
    assert _collision_frequency(ctx) == pytest.approx(1000.0)


def test_suspend_thermostats_reaches_the_live_context():
    # As for the barostat, the suspension has to reach the RUNNING context. The system carries no
    # forces, so velocity-Verlet leaves the velocities untouched and any change is a collision.
    _, _, compound, ctx = _thermostat_context(ncmcIntegrator=mm.VerletIntegrator(
        2.0 * u.femtosecond))
    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)

    with suspendThermostats(ctx):
        before = _velocities(ctx).copy()
        compound.step(160)
        assert np.allclose(_velocities(ctx), before)

    before = _velocities(ctx).copy()
    compound.step(160)
    assert not np.allclose(_velocities(ctx), before)


def test_suspend_thermostats_restores_frequency_on_exception():
    _, _, _, ctx = _thermostat_context()
    with pytest.raises(RuntimeError):
        with suspendThermostats(ctx):
            raise RuntimeError("switch failed mid-protocol")
    assert _collision_frequency(ctx) == pytest.approx(1000.0)


def test_an_interrupt_as_a_thermostat_is_switched_off_switches_it_on_again(monkeypatch):
    _, _, _, ctx = _thermostat_context()
    setParameter = mm.Context.setParameter

    def interrupted(context, name, value):
        setParameter(context, name, value)
        if value == 0:
            raise KeyboardInterrupt

    monkeypatch.setattr(mm.Context, "setParameter", interrupted)
    with pytest.raises(KeyboardInterrupt):
        with suspendThermostats(ctx):
            pytest.fail("the block was entered")
    assert _collision_frequency(ctx) == pytest.approx(1000.0)


def test_suspend_thermostats_leaves_an_already_idle_thermostat_alone():
    # Collision frequency 0 already means "off": it is not reported as suspended, and the restore
    # must not switch it on in a run that deliberately left it idle.
    _, _, _, ctx = _thermostat_context(collision_frequency=0.0)
    with suspendThermostats(ctx) as suspended:
        assert suspended == []
        assert _collision_frequency(ctx) == pytest.approx(0.0)
    assert _collision_frequency(ctx) == pytest.approx(0.0)


def test_suspend_thermostats_without_a_thermostat_is_a_noop():
    # No thermostat means no AndersenCollisionFrequency parameter either, so the guard must not
    # reach for it: touching it would raise on every switch of an ordinary Langevin run.
    _, _, _, ctx = _two_charge_context()
    with suspendThermostats(ctx) as suspended:
        assert suspended == []


# ---------------------------------------------------------------------------
# NCMCDriver
# ---------------------------------------------------------------------------

def test_lambda_schedule_spans_zero_to_one_inclusive():
    sched = NCMCDriver(numSegments=14).lambdaSchedule()
    assert len(sched) == 15
    assert sched[0] == 0.0
    assert sched[-1] == pytest.approx(1.0)
    assert all(a < b for a, b in zip(sched, sched[1:]))       # strictly increasing


def test_ncmc_driver_rejects_zero_segments():
    # numSegments=0 would give a bare ZeroDivisionError in lambdaSchedule; the constructor rejects it
    # (numSegments=1 is the instantaneous minimum: a single lambda step from 0 to 1).
    with pytest.raises(ValueError, match="numSegments must be >= 1"):
        NCMCDriver(numSegments=0)


def test_ncmc_driver_zero_propagation_work_equals_delta_U():
    """
    With no propagation the configuration is fixed, so the accumulated protocol work
    telescopes exactly to Delta U = U(atomsTo) - U(atomsFrom). This is the sharpest
    check that the work is accumulated correctly.
    """
    _, nb, integ, ctx = _two_charge_context()
    a_from = [_atom("A", 0, 0.8), _atom("B", 1, 0.8)]
    a_to = [_atom("A", 0, 0.8), _atom("B", 1, -0.8)]     # flip one charge -> Coulomb sign flips

    u_from = _potential(ctx, nb, a_from, 0.0)
    u_to = _potential(ctx, nb, a_to, 0.0)                # a_to written at lam=0 (identity) -> U(to)
    _potential(ctx, nb, a_from, 0.0)                     # reset context to atomsFrom

    driver = NCMCDriver(numSegments=7, propagationKernel=PropagationKernel(stepsPerSegment=0))
    work = driver.run(ctx, integ, _linear_apply_at(ctx, nb, a_from, a_to))

    assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx(
        (u_to - u_from).value_in_unit(u.kilojoule_per_mole), abs=1e-4)
    assert abs(work.value_in_unit(u.kilojoule_per_mole)) > 1.0     # genuinely nonzero switch


def test_ncmc_driver_single_segment_is_the_instantaneous_limit():
    # numSegments=1 is the instantaneous titration: a single lambda step 0 -> 1 with no propagation, so
    # the work is exactly Delta U = U(atomsTo) - U(atomsFrom).
    assert NCMCDriver(numSegments=1).lambdaSchedule() == [0.0, 1.0]
    _, nb, integ, ctx = _two_charge_context()
    a_from = [_atom("A", 0, 0.8), _atom("B", 1, 0.8)]
    a_to = [_atom("A", 0, 0.8), _atom("B", 1, -0.8)]
    u_from = _potential(ctx, nb, a_from, 0.0)
    u_to = _potential(ctx, nb, a_to, 0.0)
    _potential(ctx, nb, a_from, 0.0)                              # reset context to atomsFrom

    work = NCMCDriver(numSegments=1, propagationKernel=PropagationKernel(stepsPerSegment=0)).run(
        ctx, integ, _linear_apply_at(ctx, nb, a_from, a_to))
    assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx(
        (u_to - u_from).value_in_unit(u.kilojoule_per_mole), abs=1e-4)


def test_ncmc_driver_restores_md_integrator_and_applies_final_state():
    _, nb, integ, ctx = _two_charge_context()
    a_from = [_atom("A", 0, 0.8), _atom("B", 1, 0.8)]
    a_to = [_atom("A", 0, -0.5), _atom("B", 1, -0.5)]
    integ.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)                # pretend we were mid-NCMC
    NCMCDriver(numSegments=4, propagationKernel=PropagationKernel(stepsPerSegment=2)).run(
        ctx, integ, _linear_apply_at(ctx, nb, a_from, a_to))
    assert integ.getCurrentIntegrator() == 0             # switched back to MD (via finally)
    q, _, _ = nb.getParticleParameters(0)
    assert q.value_in_unit(u.elementary_charge) == pytest.approx(-0.5)   # ended at atomsTo


def test_ncmc_driver_restores_step_count_and_time():
    # The switch is a Monte Carlo move: its propagation must not advance the structural-
    # sampling clock. run() snapshots and restores context.getStepCount()/getTime(), so a
    # switch that really propagates leaves both exactly at their pre-switch (non-zero) values.
    _, nb, integ, ctx = _two_charge_context()
    integ.step(7)                                        # establish a non-zero MD clock
    step0 = ctx.getStepCount()
    time0 = ctx.getState().getTime().value_in_unit(u.picosecond)
    assert step0 == 7

    NCMCDriver(numSegments=6, propagationKernel=PropagationKernel(stepsPerSegment=10)).run(
        ctx, integ, _linear_apply_at(
            ctx, nb,
            [_atom("A", 0, 0.8), _atom("B", 1, 0.8)],
            [_atom("A", 0, -0.5), _atom("B", 1, -0.5)]))

    assert ctx.getStepCount() == step0                   # 60 propagation steps rolled back
    assert ctx.getState().getTime().value_in_unit(u.picosecond) == pytest.approx(time0)


def test_ncmc_driver_holds_the_volume_fixed_under_a_barostat():
    # The switch must run at fixed volume whatever propagator sits at index 1. Here it is a stock
    # VerletIntegrator, which updates the context state at every step and therefore DOES let the
    # barostat act -- the positive control below stumps for that -- so the fixed volume across
    # driver.run is the guard's doing, not the propagator's.
    _, barostat, compound, ctx = _barostat_context(ncmcIntegrator=mm.VerletIntegrator(
        2.0 * u.femtosecond))
    driver = NCMCDriver(numSegments=4, propagationKernel=PropagationKernel(stepsPerSegment=40))

    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)             # positive control
    volume_before = _volume(ctx)
    compound.step(160)                                               # the same 4 x 40 steps
    assert _volume(ctx) != pytest.approx(volume_before, rel=1e-12)   # unguarded: box moves
    compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)

    volume_before = _volume(ctx)
    driver.run(ctx, compound, lambda lam: None)                      # an empty switch, real steps
    assert _volume(ctx) == pytest.approx(volume_before, rel=1e-12)   # guarded: box held fixed
    assert barostat.getFrequency() == 1                              # and resumed for the MD


def test_ncmc_driver_leaves_the_momenta_to_the_switch_under_a_thermostat():
    # The momenta during a switch belong to the switch: the propagation is deterministic and
    # time-reversible, which is what the momentum flip on rejection undoes. A thermostat redrawing
    # velocities mid-protocol would break that, and with a stock VerletIntegrator at index 1 it
    # can -- the positive control below does exactly that. The system carries no forces, so Verlet
    # conserves the velocities exactly and every difference is a collision.
    _, _, compound, ctx = _thermostat_context(ncmcIntegrator=mm.VerletIntegrator(
        2.0 * u.femtosecond))
    driver = NCMCDriver(numSegments=4, propagationKernel=PropagationKernel(stepsPerSegment=40))

    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)             # positive control
    before = _velocities(ctx).copy()
    compound.step(160)                                               # the same 4 x 40 steps
    assert not np.allclose(_velocities(ctx), before)                 # unguarded: momenta redrawn
    compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)

    before = _velocities(ctx).copy()
    driver.run(ctx, compound, lambda lam: None)                      # an empty switch, real steps
    assert np.allclose(_velocities(ctx), before)                     # guarded: no collisions
    assert _collision_frequency(ctx) == pytest.approx(1000.0)        # and resumed for the MD


def test_ncmc_driver_restores_the_thermostat_when_the_switch_fails():
    _, _, compound, ctx = _thermostat_context()
    seen_mid_switch = []

    def _boom(lam):
        seen_mid_switch.append(_collision_frequency(ctx))
        raise RuntimeError("perturbation failed")

    with pytest.raises(RuntimeError):
        NCMCDriver(numSegments=4, propagationKernel=PropagationKernel(stepsPerSegment=2)).run(
            ctx, compound, _boom)

    assert seen_mid_switch == [pytest.approx(0.0)]         # suspended while the switch ran
    assert _collision_frequency(ctx) == pytest.approx(1000.0)   # and resumed despite the failure


def test_ncmc_driver_restores_the_barostat_when_the_switch_fails():
    # The barostat is resumed through the same finally that restores the integrator index and the
    # clock, so a switch that raises leaves the run barostatted as it found it.
    _, barostat, compound, ctx = _barostat_context()
    seen_mid_switch = []

    def _boom(lam):
        seen_mid_switch.append(barostat.getFrequency())    # read from inside the protocol
        raise RuntimeError("perturbation failed")

    with pytest.raises(RuntimeError):
        NCMCDriver(numSegments=4, propagationKernel=PropagationKernel(stepsPerSegment=2)).run(
            ctx, compound, _boom)

    assert seen_mid_switch == [0]                          # suspended while the switch ran
    assert barostat.getFrequency() == 1                    # and resumed despite the failure
    assert compound.getCurrentIntegrator() == 0


# ---------------------------------------------------------------------------
# NCMCMove
# ---------------------------------------------------------------------------

def _offset_move_context(stepsPerSegment=0, numSegments=4, integrator=None, **move_kwargs):
    """
    A 2-particle context whose one 2-state site is switched through parameter offsets.

    This is the production wiring in miniature: the ``NonbondedForce`` gets its base parameters
    and offsets from a :class:`ProtonationLambdas` *before* the ``Context`` is built, the context
    starts in the site's current state, and the returned :class:`NCMCMove` drives switches purely
    with ``Context.setParameter`` (no ``getParticleParameters``/``updateParametersInContext``).
    """
    site = TitrationSite(
        residueIndex=0, residueName="X", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[_atom("A", 0, 0.8), _atom("B", 1, 0.8)], protonCount=1),
            ProtonationState(atoms=[_atom("A", 0, -0.8), _atom("B", 1, -0.8)], protonCount=0),
        ],
    )
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)            # placeholder; register() overwrites the base params
    lambdas = ProtonationLambdas([site])
    lambdas.register(nb)                          # base := reference state 0; one global for state 1
    system.addForce(nb)
    integ = integrator or createCpHMDIntegrator()
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1234)
    lambdas.setStateVector(ctx, [site.currentState])       # start in the current state
    move = NCMCMove(
        ctx, integ, lambdas,
        driver=NCMCDriver(numSegments=numSegments,
                          propagationKernel=PropagationKernel(stepsPerSegment=stepsPerSegment)),
        **move_kwargs)
    return system, nb, integ, ctx, lambdas, move


def test_ncmc_move_run_returns_work_and_applies_new_state():
    _, nb, integ, ctx, lambdas, move = _offset_move_context(stepsPerSegment=0)
    work, cached = move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    assert np.isfinite(work.value_in_unit(u.kilojoule_per_mole))
    # The new state is live in the CONTEXT via its global parameter (lambda_0_1 == 1 selects state
    # 1). Under offsets the state lives in base+globals, so getParticleParameters would return the
    # reference state, not the switched-to one -- the global parameter is the authoritative read.
    assert ctx.getParameter(lambdas.globalName(0, 1)) == pytest.approx(1.0)
    assert cached is not None


def test_ncmc_move_reject_restores_positions():
    _, nb, integ, ctx, lambdas, move = _offset_move_context(stepsPerSegment=10)
    before = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer).copy()
    _, cached = move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    moved = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    assert not np.allclose(before, moved)                   # propagation moved atoms
    move.reject(cached)
    after = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    assert np.allclose(before, after)                       # reject restored them


def test_ncmc_move_restores_state_on_driver_exception():
    # A switch that dies part way through must undo BOTH halves of its effect: the coordinates it
    # propagated and the global parameters it advanced. Leaving the globals stranded would put the
    # Context at a fractional protonation state that no bookkeeping describes.
    _, nb, integ, ctx, lambdas, move = _offset_move_context()
    before = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer).copy()

    def _boom(context, compoundIntegrator, applyAt, arm=None):
        applyAt(0.5)                                       # get half way along the edge...
        ctx.setPositions([mm.Vec3(7, 7, 7), mm.Vec3(8, 8, 8)] * u.nanometer)   # ...and move atoms
        raise RuntimeError("driver failed mid-switch")      # ...then fail

    move.driver.run = _boom
    with pytest.raises(RuntimeError):
        move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))

    after = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    assert np.allclose(before, after)                       # snapshot restored despite the failure
    # Back on the old-state vertex, not stranded at the half-switched 0.5.
    assert ctx.getParameter(lambdas.globalName(0, 1)) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# NCMCMove rejection velocity protocol (momentum flip vs Maxwell-Boltzmann)
# ---------------------------------------------------------------------------

def test_ncmc_move_default_rejection_is_reverse():
    _, _, integ, ctx = _two_charge_context()
    assert NCMCMove(ctx, integ, _LAMBDAS_STUB).rejectionVelocities == "reverse"


def test_ncmc_move_invalid_rejection_velocities_raises():
    _, _, integ, ctx = _two_charge_context()
    with pytest.raises(ValueError):
        NCMCMove(ctx, integ, _LAMBDAS_STUB, rejectionVelocities="keep")


def test_ncmc_move_reinitialize_requires_temperature():
    _, _, integ, ctx = _two_charge_context()
    with pytest.raises(ValueError):
        NCMCMove(ctx, integ, _LAMBDAS_STUB, rejectionVelocities="reinitialize")   # no temperature


def test_ncmc_move_requires_lambdas():
    # The switch is offset-driven, so a ProtonationLambdas is mandatory; None must fail loudly
    # rather than silently skip the parameter updates.
    _, _, integ, ctx = _two_charge_context()
    with pytest.raises(ValueError, match="ProtonationLambdas"):
        NCMCMove(ctx, integ, None)


# ---------------------------------------------------------------------------
# The on-device switch
#
# A propagator built with titrationSites/stepsPerSegment carries the whole segment, so the
# driver runs a switch with one step() call instead of a Python loop over segments. It must be the
# SAME protocol: same lambda schedule, same work, same trajectory. On the Reference platform in
# double precision the two paths are deterministic and agree to round-off, so these compare them
# directly rather than to a tolerance argued from physics.
# ---------------------------------------------------------------------------

def _three_state_move_context(stepsPerSegment=0, numSegments=4, on_device=False,
                              segmentOrder=SEGMENT_ORDER_SYMMETRIC):
    """
    ``_offset_move_context``'s three-state twin, optionally with the switch inside the propagator.

    Three states so both kinds of edge can be exercised: 0 -> 1 ramps a single global up from the
    reference vertex, 0 -> 2 walks to the other non-reference vertex. The two variants differ
    ONLY in how the switch is delivered, so anything they disagree about is a real difference.
    ``segmentOrder`` is handed to both the propagator and the driver's kernel.
    """
    site = TitrationSite(
        residueIndex=0, residueName="X", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[_atom("A", 0, 0.8), _atom("B", 1, 0.8)], protonCount=1),
            ProtonationState(atoms=[_atom("A", 0, -0.8), _atom("B", 1, -0.8)], protonCount=0),
            ProtonationState(atoms=[_atom("A", 0, 0.2), _atom("B", 1, -0.5)], protonCount=0),
        ],
    )
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    lambdas = ProtonationLambdas([site])
    lambdas.register(nb)
    system.addForce(nb)
    integ = (createCpHMDIntegrator(titrationSites=[site], stepsPerSegment=stepsPerSegment,
                                   segmentOrder=segmentOrder)
             if on_device else createCpHMDIntegrator())
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1234)
    lambdas.setStateVector(ctx, [site.currentState])
    move = NCMCMove(
        ctx, integ, lambdas,
        driver=NCMCDriver(numSegments=numSegments,
                          propagationKernel=PropagationKernel(stepsPerSegment=stepsPerSegment,
                                                               segmentOrder=segmentOrder)))
    return system, nb, integ, ctx, lambdas, move


def _run_switch(stepsPerSegment, numSegments, new_state, on_device,
                segmentOrder=SEGMENT_ORDER_SYMMETRIC):
    """Run one switch and report the work, the final globals, and the final positions."""
    _, _, _, ctx, lambdas, move = _three_state_move_context(
        stepsPerSegment=stepsPerSegment, numSegments=numSegments, on_device=on_device,
        segmentOrder=segmentOrder)
    work, _ = move.run(Proposal(sites=[0], oldStates=[0], newStates=[new_state]))
    globals_after = tuple(ctx.getParameter(name) for name in lambdas.siteNames(0))
    positions = (ctx.getState(getPositions=True).getPositions(asNumpy=True)
                 .value_in_unit(u.nanometer).copy())
    return work.value_in_unit(u.kilojoule_per_mole), globals_after, positions


@pytest.mark.parametrize("segmentOrder, stepsPerSegment", [
    (SEGMENT_ORDER_SYMMETRIC, 0), (SEGMENT_ORDER_SYMMETRIC, 2), (SEGMENT_ORDER_SYMMETRIC, 4),
    (SEGMENT_ORDER_SYMMETRIC, 20), (SEGMENT_ORDER_PERTURB_FIRST, 0), (SEGMENT_ORDER_PERTURB_FIRST, 1),
    (SEGMENT_ORDER_PERTURB_FIRST, 5), (SEGMENT_ORDER_PERTURB_FIRST, 20)])
@pytest.mark.parametrize("new_state", [1, 2])
def test_on_device_switch_reproduces_the_host_driven_one(segmentOrder, stepsPerSegment, new_state):
    # Both edges matter: 0 -> 1 ramps a single global from the reference vertex, 0 -> 2 walks to
    # the other non-reference vertex. Same protocol, so on Reference the two paths produce the same
    # work AND the same trajectory, not merely a compatible one -- under either segment order.
    host = _run_switch(stepsPerSegment, 8, new_state, on_device=False, segmentOrder=segmentOrder)
    device = _run_switch(stepsPerSegment, 8, new_state, on_device=True, segmentOrder=segmentOrder)
    assert device[0] == pytest.approx(host[0], abs=1e-9)
    assert device[1] == host[1]
    assert np.allclose(device[2], host[2], atol=1e-12)


@pytest.mark.parametrize("numSegments", [1, 3, 7, 64])
def test_on_device_switch_lands_exactly_on_the_target_vertex(numSegments):
    # lambda is ncmc_index/ncmc_nseg precisely so the last segment gives exactly 1.0 and the
    # globals land on the vertex to the last bit. An accumulated lambda += dlambda would leave the
    # Context a few ulp short, i.e. at a fractional protonation state.
    _, _, _, ctx, lambdas, move = _three_state_move_context(stepsPerSegment=0, on_device=True,
                                                                 numSegments=numSegments)
    move.run(Proposal(sites=[0], oldStates=[0], newStates=[2]))
    assert ctx.getParameter(lambdas.globalName(0, 2)) == 1.0       # exactly, not approx
    assert ctx.getParameter(lambdas.globalName(0, 1)) == 0.0


def test_on_device_switch_work_telescopes_to_delta_U():
    # With no propagation the coordinates are fixed, so the accumulated work must be exactly
    # U(new) - U(old). The on-device path reuses each segment's final energy as the next one's
    # starting energy, so the sum telescopes term by term instead of accumulating round-off twice
    # per segment -- it is the sharper version of the host-driven check.
    _, _, _, ctx, lambdas, move = _three_state_move_context(stepsPerSegment=0, on_device=True,
                                                                 numSegments=64)

    def energy():
        return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    lambdas.setState(ctx, 0, 0)
    u_old = energy()
    lambdas.setState(ctx, 0, 1)
    u_new = energy()
    lambdas.setState(ctx, 0, 0)

    work = move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))[0]
    assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx(u_new - u_old, abs=1e-9)


def test_on_device_switch_restores_the_context_clock():
    # One step() is one SEGMENT here, so the context clock advances differently from the
    # host-driven path -- and, as there, the switch is a Monte Carlo move whose propagation must
    # not show up in the structural-sampling clock at all.
    _, _, integ, ctx, _, move = _three_state_move_context(stepsPerSegment=6, numSegments=6, on_device=True)
    integ.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
    integ.step(3)
    steps_before = ctx.getStepCount()
    time_before = ctx.getState().getTime()
    move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    assert ctx.getStepCount() == steps_before
    assert ctx.getState().getTime() == time_before


def test_on_device_driver_rejects_a_mismatched_protocol():
    # The propagation is unrolled into the integrator's program, so it cannot be renegotiated on a
    # live Context. Swapping in a driver with a different stepsPerSegment has to say so rather
    # than quietly running the wrong protocol (or quietly losing the speedup).
    _, _, _, _, _, move = _three_state_move_context(stepsPerSegment=6, numSegments=4, on_device=True)
    move.driver = NCMCDriver(numSegments=4,
                             propagationKernel=PropagationKernel(stepsPerSegment=8))
    with pytest.raises(ValueError, match="unrolled for stepsPerSegment=6"):
        move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))


def test_on_device_driver_rejects_a_mismatched_segment_order():
    # The order is written into the program too (the perturbation sits between two propagation
    # blocks or before one), so a kernel asking for the other order cannot be served either.
    _, _, _, _, _, move = _three_state_move_context(stepsPerSegment=6, numSegments=4, on_device=True)
    move.driver = NCMCDriver(numSegments=4,
                             propagationKernel=PropagationKernel(
                                 stepsPerSegment=6, segmentOrder=SEGMENT_ORDER_PERTURB_FIRST))
    with pytest.raises(ValueError, match="segmentOrder"):
        move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))


def test_driver_refuses_to_hand_drive_an_on_device_propagator():
    # One step() of that propagator is a whole SEGMENT, and it perturbs the switching globals from
    # its own coefficients. Driving it with the segment-by-segment loop would step numSegments
    # segments per segment and drag every site to its reference state on the way, so the driver has
    # to refuse rather than produce a plausible-looking number.
    _, _, integ, ctx, lambdas, _ = _three_state_move_context(stepsPerSegment=2, numSegments=4,
                                                             on_device=True)
    driver = NCMCDriver(numSegments=4, propagationKernel=PropagationKernel(stepsPerSegment=2))
    with pytest.raises(ValueError, match="on-device switching program"):
        driver.run(ctx, integ, lambda lam: None)          # no arm: the host loop would be wrong


def test_on_device_switch_leaves_other_sites_alone():
    # Every global is written on every segment, so a site outside the proposal has to be pinned by
    # a zero delta rather than simply omitted -- otherwise it would keep the previous move's edge.
    sites = [
        TitrationSite(residueIndex=0, residueName="X", currentState=0,
                      protonationStates=[
                          ProtonationState(atoms=[_atom("A", 0, 0.8)], protonCount=1),
                          ProtonationState(atoms=[_atom("A", 0, -0.8)], protonCount=0)]),
        TitrationSite(residueIndex=1, residueName="Y", currentState=1,
                      protonationStates=[
                          ProtonationState(atoms=[_atom("B", 1, 0.5)], protonCount=1),
                          ProtonationState(atoms=[_atom("B", 1, -0.5)], protonCount=0)]),
    ]
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    lambdas = ProtonationLambdas(sites)
    lambdas.register(nb)
    system.addForce(nb)
    integ = createCpHMDIntegrator(titrationSites=sites, stepsPerSegment=2)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1234)
    lambdas.setStateVector(ctx, [0, 1])
    move = NCMCMove(ctx, integ, lambdas,
                    driver=NCMCDriver(numSegments=5,
                                      propagationKernel=PropagationKernel(stepsPerSegment=2)))

    # Site 1 sits on its state-1 vertex; switching site 0 must leave it there, twice running.
    for _ in range(2):
        move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
        assert ctx.getParameter(lambdas.globalName(1, 1)) == 1.0
        lambdas.setState(ctx, 0, 0)


def _positions(ctx):
    return ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)


def _forces(ctx):
    return (ctx.getState(getForces=True).getForces(asNumpy=True)
            .value_in_unit(u.kilojoule_per_mole / u.nanometer))


def test_ncmc_move_reject_reverses_velocities():
    # The NCMC momentum flip of a rejected move: (x_0, v_0) -> (x_0, reversed v_0). The structural
    # LangevinMiddleIntegrator keeps v_0 half a step behind x_0, so the reversal is its time reversal
    # -(v_0 + dt F(x_0)/m), with the forces of the old state, and not merely -v_0.
    _, nb, integ, ctx, lambdas, move = _offset_move_context(
        stepsPerSegment=6, rejectionVelocities="reverse")
    v0, f0 = _velocities(ctx).copy(), _forces(ctx).copy()
    dt = integ.getIntegrator(MD_INTEGRATOR_INDEX).getStepSize().value_in_unit(u.picosecond)
    _, cached = move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    move.reject(cached)
    assert np.abs(f0).max() > 1.0                           # the correction is not vanishing here
    assert np.allclose(_velocities(ctx), -(v0 + dt * f0 / 12.0), rtol=0, atol=1e-12)
    assert not np.allclose(_velocities(ctx), -v0)


@pytest.mark.parametrize("stopped_before_the_switch", [False, True])
def test_a_rejected_move_retraces_the_last_md_step(stopped_before_the_switch):
    # A momentum reversal is a time reversal: after a rejection, one frictionless step of the
    # structural integrator lands on the positions one step earlier -- whether the switch ran or the
    # state was cached and rejected at once. Flipping the stored half-step velocity alone lands
    # elsewhere, by dt^2 F/m.
    integrator = createCpHMDIntegrator(langevinFrictionCoefficient=0.0 / u.picosecond)
    _, nb, integ, ctx, lambdas, move = _offset_move_context(stepsPerSegment=6, integrator=integrator)
    x_before = _positions(ctx).copy()
    integ.step(1)                                           # (x_1, v_1/2)
    if stopped_before_the_switch:
        cached = cacheState(ctx)
    else:
        _, cached = move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
        lambdas.setState(ctx, 0, 0)                        # the titration manager restores the state first
    move.reject(cached)
    integ.step(1)
    assert np.allclose(_positions(ctx), x_before, rtol=0, atol=1e-10)
    restoreState(ctx, cached)
    ctx.setVelocities(-cached[1])
    integ.step(1)
    assert np.abs(_positions(ctx) - x_before).max() > 1e-5


def _two_state_context(charges, stepsPerSegment=0, numSegments=4, integrator=None, **move_kwargs):
    """Two particles (12 Da) at 0.4 nm whose one site switches their charges from charges[0] to charges[1]."""
    site = TitrationSite(residueIndex=0, residueName="X", currentState=0, protonationStates=[
        ProtonationState(atoms=[_atom("A", 0, charges[0][0]), _atom("B", 1, charges[0][1])], protonCount=1),
        ProtonationState(atoms=[_atom("A", 0, charges[1][0]), _atom("B", 1, charges[1][1])], protonCount=0)])
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    lambdas = ProtonationLambdas([site])
    lambdas.register(nb)
    system.addForce(nb)
    integ = integrator or createCpHMDIntegrator()
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1234)
    lambdas.setStateVector(ctx, [0])
    move = NCMCMove(ctx, integ, lambdas, driver=NCMCDriver(
        numSegments=numSegments, propagationKernel=PropagationKernel(stepsPerSegment=stepsPerSegment)),
        **move_kwargs)
    return integ, ctx, lambdas, move


def _kick(ctx, integ):
    return leapfrogKick(ctx, integ.getIntegrator(MD_INTEGRATOR_INDEX).getStepSize())


def test_a_switch_that_changes_nothing_is_indistinguishable_from_md():
    # The switch's velocity Verlet and the frictionless leapfrog structural integrator generate the same
    # trajectory when the switch starts from the synchronous velocity v + dt F/2m and an accepted switch
    # hands it back as v - dt F/2m: MD, an accepted switch between two identical states and MD again
    # retrace plain MD of as many steps. Without the conversions the switch's first and last steps are
    # off by dt F/2m.
    frictionless = dict(langevinFrictionCoefficient=0.0 / u.picosecond)
    same = [(0.5, -0.5), (0.5, -0.5)]
    integ, ctx, lambdas, move = _two_state_context(same, stepsPerSegment=4, numSegments=5,
                                                   integrator=createCpHMDIntegrator(**frictionless))
    reference_integ, reference, _, _ = _two_state_context(same, integrator=createCpHMDIntegrator(**frictionless))
    integ.step(3)
    proposal = Proposal(sites=[0], oldStates=[0], newStates=[1])
    _, cached = move.run(proposal)
    move.accept(proposal, cached)
    integ.step(3)
    reference_integ.step(3 + 5 * 4 + 3)
    assert np.allclose(_positions(ctx), _positions(reference), rtol=0, atol=1e-12)
    assert np.allclose(_velocities(ctx), _velocities(reference), rtol=0, atol=1e-10)


def test_an_accepted_switch_hands_back_half_step_velocities():
    # with no propagation the positions stay at x_0: the switch starts from v_0 + dt F_old/2m and the
    # accepted end point hands back v_0 + dt (F_old - F_new)/2m, the forces of both states at x_0
    integ, ctx, lambdas, move = _two_state_context([(0.8, -0.8), (0.8, 0.8)], stepsPerSegment=0)
    v0, k_old = _velocities(ctx).copy(), _kick(ctx, integ)
    proposal = Proposal(sites=[0], oldStates=[0], newStates=[1])
    _, cached = move.run(proposal)
    k_new = _kick(ctx, integ)
    assert np.abs(k_old - k_new).max() > 1e-3
    move.accept(proposal, cached)
    assert np.allclose(_velocities(ctx), v0 + 0.5 * (k_old - k_new), rtol=0, atol=1e-12)


def test_the_reversal_uses_the_old_state_whatever_the_context_holds():
    # the reversal is computed before the switch, from the forces of the old state at x_0; a caller that
    # rejects before putting the globals back (the context still in the new state) gets the same one
    integ, ctx, lambdas, move = _two_state_context([(0.8, -0.8), (0.8, 0.8)], stepsPerSegment=6)
    v0, k_old = _velocities(ctx).copy(), _kick(ctx, integ)
    _, cached = move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    move.reject(cached)                                       # globals still on the new state's vertex
    assert np.allclose(_velocities(ctx), -(v0 + k_old), rtol=0, atol=1e-12)


def test_a_snapshot_no_switch_took_is_reversed_where_it_stands():
    # rejecting a snapshot other than the switch's own (here the switched end point itself) reverses it
    # with the forces at its positions in the context's state, not with the switch's stored reversal
    integ, ctx, lambdas, move = _two_state_context([(0.8, -0.8), (0.8, 0.8)], stepsPerSegment=6)
    move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    snapshot = cacheState(ctx)
    v, k = _velocities(ctx).copy(), _kick(ctx, integ)
    move.reject(snapshot)
    assert np.allclose(_velocities(ctx), -(v + k), rtol=0, atol=1e-12)


def test_massless_particles_take_no_kick():
    # a massless particle (a virtual site) does not move; its velocity is only negated
    system = mm.System()
    nb = mm.NonbondedForce()
    for mass, charge in ((12.0, 0.5), (0.0, -0.5), (12.0, 0.2)):
        system.addParticle(mass)
        nb.addParticle(charge, 0.3, 0.5)
    system.addForce(nb)
    integ = createCpHMDIntegrator()
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.3, 0, 0), mm.Vec3(0, 0.35, 0)] * u.nanometer)
    v = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [-0.1, 0.0, 0.2]])
    dt = integ.getIntegrator(MD_INTEGRATOR_INDEX).getStepSize()
    reversed_v = leapfrogReversedVelocities(ctx, v, dt).value_in_unit(u.nanometer / u.picosecond)
    assert np.all(np.isfinite(reversed_v)) and np.array_equal(reversed_v[1], -v[1])
    assert not np.allclose(reversed_v[[0, 2]], -v[[0, 2]])


def test_the_retrace_holds_under_a_constraint():
    # a constrained pair: the reversal, projected onto the constraint, still retraces the last step
    system = mm.System()
    nb = mm.NonbondedForce()
    for mass, charge in ((12.0, 0.4), (1.0, 0.2), (14.0, -0.6)):
        system.addParticle(mass)
        nb.addParticle(charge, 0.25, 0.4)
    nb.addException(0, 1, 0.0, 0.1, 0.0)
    system.addConstraint(0, 1, 0.11)
    system.addForce(nb)
    integ = createCpHMDIntegrator(langevinFrictionCoefficient=0.0 / u.picosecond,
                                  langevinConstraintTolerance=1e-10, vvConstraintTolerance=1e-10)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.11, 0, 0), mm.Vec3(0.05, 0.3, 0)] * u.nanometer)
    ctx.applyConstraints(1e-10)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 7)
    ctx.applyVelocityConstraints(1e-10)
    integ.step(5)
    x_before = _positions(ctx).copy()
    integ.step(1)
    move = NCMCMove(ctx, integ, _LAMBDAS_STUB)
    move.reject(cacheState(ctx))
    integ.step(1)
    assert np.allclose(_positions(ctx), x_before, rtol=0, atol=1e-8)


def test_the_leapfrog_reversal_is_an_involution():
    _, nb, integ, ctx, lambdas, move = _offset_move_context()
    dt = integ.getIntegrator(MD_INTEGRATOR_INDEX).getStepSize()
    v = _velocities(ctx)
    twice = leapfrogReversedVelocities(ctx, leapfrogReversedVelocities(ctx, v, dt), dt)
    assert np.allclose(twice.value_in_unit(u.nanometer / u.picosecond), v, rtol=0, atol=1e-12)


def test_a_structural_integrator_that_is_not_leapfrog_gets_the_plain_flip():
    # an integrator that keeps synchronous velocities reverses under -v
    system = mm.System()
    system.addParticle(12.0)
    integ = mm.CompoundIntegrator()
    integ.addIntegrator(mm.CustomIntegrator(0.002))
    integ.addIntegrator(mm.VerletIntegrator(0.002))
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    move = NCMCMove(ctx, integ, _LAMBDAS_STUB)
    v = np.array([[1.0, -2.0, 0.5]]) * u.nanometer / u.picosecond
    assert np.array_equal(move._reversed(v).value_in_unit(u.nanometer / u.picosecond), -np.array([[1.0, -2.0, 0.5]]))


@pytest.mark.parametrize("decided", ["accept", "reject"])
def test_ncmc_move_reinitializes_the_velocities_whatever_is_decided(decided):
    # From some velocities a switch is accepted more often than from others. New ones after the
    # rejected moves alone leave that in the populations (see the test of those below).
    import random
    _, nb, integ, ctx, lambdas, move = _offset_move_context(
        stepsPerSegment=6, rejectionVelocities="reinitialize", temperature=300 * u.kelvin, rng=random.Random(3))
    start = _positions(ctx).copy()
    proposal = Proposal(sites=[0], oldStates=[0], newStates=[1])
    _, cached = move.run(proposal)
    end = _positions(ctx).copy()
    if decided == "accept":
        move.accept(proposal, cached)
    else:
        move.reject(cached)
    drawn = _velocities(ctx).copy()
    ctx.setVelocitiesToTemperature(300 * u.kelvin, random.Random(3).randrange(1, 2**31))    # the generator's first
    assert np.array_equal(drawn, _velocities(ctx))
    assert np.array_equal(_positions(ctx), end if decided == "accept" else start)


def _exact_occupancy_simulation(engine, seed, siteMoves=False):
    """
    A site of two states with one mobile charge in a harmonic well beside it, and the exact probability
    of its protonated state, from a numerical integral over the distance of the two. The site has no mass,
    or it is in a well of its own (their distance is then as in one well with the two springs in series).
    """
    import math
    import openmm.app as app
    from protonica.referenceenergies import ReferenceEnergies
    T, k, distance, mobile, bias, coulomb = 300.0, 2500.0, 0.6, 0.9, 1.2, 138.93545764438198
    springs = (5000.0, 5000.0) if siteMoves else (0.0, k)
    charges = (0.325, -0.325)
    kT = (u.MOLAR_GAS_CONSTANT_R * T * u.kelvin).value_in_unit(u.kilojoule_per_mole)
    r = np.linspace(0.05, 1.3, 40001)
    weight = r * np.exp(-(r - distance) ** 2 * k / (2 * kT))                # (the angles are integrated out)
    lennardJones = 2.0 * ((0.25 / r) ** 12 - (0.25 / r) ** 6)
    free = [-kT * math.log(np.sum(weight * np.exp(-(coulomb * q * mobile / r + lennardJones) / kT)) / np.sum(weight))
            for q in charges]

    system, top = mm.System(), app.Topology()
    chain, nb = top.addChain(), mm.NonbondedForce()
    cys, water = top.addResidue("CYS", chain), top.addResidue("HOH", chain)
    for name, element, residue in (("SG", app.element.sulfur, cys), ("HG", app.element.hydrogen, cys),
                                   ("O", app.element.oxygen, water)):
        top.addAtom(name, element, residue)
    masses = (2.0, 1.0, 2.0) if siteMoves else (0.0, 0.0, 2.0)
    for mass, parameters in zip(masses, ((0, 0.1, 0), (0, 0.1, 0), (mobile, 0.25, 0.5))):
        system.addParticle(mass)
        nb.addParticle(*parameters)
    nb.addException(0, 1, 0, 0.1, 0)
    if siteMoves:
        system.addConstraint(0, 1, 0.1)
    well = mm.CustomExternalForce("0.5*spring*((x-center)^2+y^2+z^2)")
    well.addPerParticleParameter("spring")
    well.addPerParticleParameter("center")
    well.addParticle(0, [springs[0], 0.0])
    well.addParticle(2, [springs[1], distance])
    system.addForce(nb)
    system.addForce(well)
    site = TitrationSite(residueIndex=0, residueName="CYS", currentState=0, protonationStates=[
        ProtonationState(atoms=[_atom("SG", 0, q, 0.25, 0.5), _atom("HG", 1, h, 0.1, 0.0)], protonCount=count)
        for count, (q, h) in enumerate(zip(charges, (0.0, 1e-9)))])
    # The bundled pKa of cysteine is 8.5: at pH 9 this reference makes the protonated state cost 1.2 kT.
    reference = free[0] - free[1] + bias * kT - math.log(10) * kT * 0.5
    sim = CpHSimulation(top, system, mm.LangevinMiddleIntegrator(T, 1.0, 0.002), [site], pH=9.0, seed=seed,
                        engine=engine, referenceEnergies=ReferenceEnergies({"CYS": reference}),
                        platform=mm.Platform.getPlatformByName("Reference"))
    sim.context.setPositions([(0, 0, 0), (0, 0, 0.1), (distance, 0, 0)])
    sim.context.setVelocitiesToTemperature(T, 1)
    return sim, 1 / (1 + math.exp(bias))


@pytest.mark.parametrize("rejectionVelocities, siteMoves",
                         [("reverse", False), ("reinitialize", False), ("reverse", True)])
def test_the_populations_are_the_exact_ones_whatever_the_velocities_do(rejectionVelocities, siteMoves):
    # Four of five moves are rejected here, and the velocities live on between the moves: with new ones
    # after the rejections alone, the protonated state has 0.32 of the time instead of 0.23. In the last case the
    # titrating group itself moves during the switch, as in every run with the default engine. (The seed is given, so
    # the numbers are drawn once for a machine and a version of OpenMM. Five errors leave room for that.)
    sim, exact = _exact_occupancy_simulation(
        NCMCEngine(perturbationSteps=10, propagationSteps=4, rejectionVelocities=rejectionVelocities), seed=11,
        siteMoves=siteMoves)
    sweeps, blocks = 12000, 30
    occupied = np.zeros(sweeps)
    for i in range(sweeps):
        sim.step(5)
        sim.titrate()
        occupied[i] = sim.titrationSites[0].currentState
    means = occupied.reshape(blocks, -1).mean(axis=1)
    error = means.std(ddof=1) / np.sqrt(blocks)
    assert error < 0.016 and abs(means.mean() - exact) < 5 * error


@pytest.mark.parametrize("pairProbability, states", [(0.5, [(0, 0), (0, 1), (1, 0), (1, 1)]), (1.0, [(1, 0), (0, 1)])])
def test_two_sites_that_pass_a_proton_to_each_other_have_the_exact_populations(pairProbability, states):
    # Two thiols fixed on a line with their hydrogens 0.14 nm apart, and a mobile charge in a harmonic well beyond the
    # second: the free energies of the four states are integrals over the place of that charge. At a pair probability
    # of 1 every move is a transfer, so that there is one proton all along.
    import math
    import openmm.app as app
    from protonica.referenceenergies import ReferenceEnergies
    T, k, center, mobile, coulomb = 300.0, 2500.0, 0.75, 0.3, 138.93545764438198
    places = (0.0, 0.12, 0.26, 0.38)                                         # of S, H, H, S
    charges = ((-0.05, 0.0), (0.0, 0.04))                                    # of S and H: without the proton, with it
    reference = -7.6                                                         # (gives each state a fair share)
    kT = (u.MOLAR_GAS_CONSTANT_R * T * u.kelvin).value_in_unit(u.kilojoule_per_mole)
    along, away = np.meshgrid(np.linspace(center - 0.25, center + 0.25, 501), np.linspace(0, 0.25, 251), indexing="ij")
    r = np.hypot(along - places[3], away)
    well = 0.5 * k * ((along - center) ** 2 + away ** 2) + 2.0 * ((0.25 / r) ** 12 - (0.25 / r) ** 6)

    def freeEnergy(first, second):
        q = (*charges[first], *charges[second][::-1])
        between = sum(coulomb * q[i] * q[j] / (places[j] - places[i]) for i in (0, 1) for j in (2, 3))
        field = sum(coulomb * mobile * charge / np.hypot(along - place, away) for place, charge in zip(places, q))
        return between + (first + second) * reference - kT * math.log(np.sum(away * np.exp(-(well + field) / kT)))

    weights = np.array([math.exp(-(freeEnergy(*state) - freeEnergy(1, 0)) / kT) for state in states])
    exact = weights / weights.sum()

    system, top, nb = mm.System(), app.Topology(), mm.NonbondedForce()
    chain, sites = top.addChain(), []
    for number, names in enumerate((("SG", "HG"), ("HG", "SG"))):
        residue = top.addResidue("CYS", chain)
        for name in names:
            top.addAtom(name, app.element.sulfur if name == "SG" else app.element.hydrogen, residue)
            system.addParticle(0.0)
            nb.addParticle(0.0, 0.1, 0.0)
        S, H = (2 * number + names.index(name) for name in ("SG", "HG"))
        nb.addException(S, H, 0, 0.1, 0)
        forms = [ProtonationState(atoms=[_atom("SG", S, q, 0.25, 0.5), _atom("HG", H, h, 0.1, 0.0)], protonCount=count)
                 for count, (q, h) in enumerate(charges)]
        sites.append(TitrationSite(number, "CYS", currentState=states[0][number], protonationStates=forms))
    top.addAtom("O", app.element.oxygen, top.addResidue("HOH", chain))
    system.addParticle(2.0)
    nb.addParticle(mobile, 0.25, 0.5)
    external = mm.CustomExternalForce(f"0.5*{k}*((x-{center})^2+y^2+z^2)")
    external.addParticle(4, [])
    system.addForce(nb)
    system.addForce(external)
    sim = CpHSimulation(top, system, mm.LangevinMiddleIntegrator(T, 10.0, 0.002), sites, seed=5,
                        pH=8.5,                                              # (the bundled pKa of cysteine)
                        engine=NCMCEngine(perturbationSteps=4, propagationSteps=4, freeze="titratable"),
                        moveSet=MoveSet(pairProbability=pairProbability),
                        referenceEnergies=ReferenceEnergies({"CYS": reference}),
                        platform=mm.Platform.getPlatformByName("Reference"))
    sim.context.setPositions([(place, 0, 0) for place in places] + [(center, 0, 0)])
    sim.context.setVelocitiesToTemperature(T, 1)
    seen, transfers = [], 0
    for _ in range(9000):
        sim.step(5)
        sim.titrate()
        seen.append(tuple(site.currentState for site in sim.titrationSites))
        transfers += len(seen) > 1 and seen[-1] != seen[-2] and sum(seen[-1]) == sum(seen[-2])
    assert set(seen) == set(states) and transfers > 300
    means = np.array([[seen[start:start + 300].count(state) / 300 for state in states] for start in range(0, 9000, 300)])
    error = means.std(axis=0, ddof=1) / np.sqrt(len(means))
    assert (error < 0.02).all() and (abs(means.mean(axis=0) - exact) < 5 * error).all()
    statistics = sim.getTitrationStatistics()
    if pairProbability == 1.0:
        assert statistics.numPairAttempts == statistics.numAttempts and statistics.numPairAccepted == transfers
    else:
        assert 300 < statistics.numPairAccepted < statistics.numAccepted


def test_ncmc_move_reject_reinitializes_velocities():
    # Maxwell-Boltzmann reinitialization: positions restored, velocities redrawn (not v_0, not -v_0).
    _, nb, integ, ctx, lambdas, move = _offset_move_context(
        stepsPerSegment=6, rejectionVelocities="reinitialize", temperature=300 * u.kelvin)
    pos0 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer).copy()
    v0 = _velocities(ctx).copy()
    _, cached = move.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    move.reject(cached)
    after_pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    assert np.allclose(after_pos, pos0)                     # positions restored to x_0
    assert not np.allclose(_velocities(ctx), v0)            # velocities redrawn from Maxwell-Boltzmann
    assert not np.allclose(_velocities(ctx), -v0)           # and not merely the momentum flip


# ---------------------------------------------------------------------------
# Live end-to-end: runNCMCStage drives a real switch + acceptance + apply/reject
# ---------------------------------------------------------------------------

def _live_simulation(pH, seed=None, engine=None):
    """A tiny real CpHSimulation: one AS4-like site (2 states) + a water, on the Reference platform."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(3):                                       # 2 solute atoms + 1 water atom
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)

    import openmm.app as app
    top = app.Topology()
    chain = top.addChain()
    res = top.addResidue("AS4", chain)
    top.addAtom("OD1", app.element.oxygen, res)
    top.addAtom("HD11", app.element.hydrogen, res)
    hoh = top.addResidue("HOH", chain)
    top.addAtom("O", app.element.oxygen, hoh)

    site = TitrationSite(
        residueIndex=0, residueName="AS4", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], protonCount=0),
            ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], protonCount=1),
        ],
    )
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site],
                        platform=mm.Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0),
                        referenceEnergies=bundledEnergies(), seed=seed, engine=engine)
    sim.pH = pH
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 7)
    return sim


def test_run_ncmc_stage_live_returns_valid_state_vector():
    sim = _live_simulation(pH=7.0)
    vec = sim.titration.runNCMCStage()                    # real NCMC switch + acceptance
    assert len(vec) == 1
    assert vec[0] in (0, 1)                                  # a valid protonation-state index
    # bookkeeping and the Context agree on the accepted state's charges
    assert sim.protonation.getStateVector() == vec


def test_run_ncmc_stage_live_many_stages_stay_consistent():
    # With the solute held fixed a switch costs what the two states differ by. A reference energy cancels that, and the pH
    # is half a unit above the pKa: the proton leaves whenever that is proposed, and is taken up one time in three.
    sim = _live_simulation(pH=7.0, seed=1, engine=NCMCEngine(freeze="solute"))
    energies = []
    for state in (1, 0):
        sim.protonation.setStateVector([state])
        energies.append(sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    sim.setReferenceEnergy("AS4", energies[1] - energies[0])
    sim.pH = sim.titration.pKaMap["residues"]["AS4"]["default"] + 0.5
    states = [0]
    for _ in range(80):
        vec = sim.titration.runNCMCStage()
        assert vec == sim.protonation.getStateVector()      # never desync across accept/reject
        assert vec[0] in (0, 1)
        states.append(vec[0])
    changes = sum(old != new for old, new in zip(states, states[1:]))
    assert 6 <= changes == sim.titration.numAccepted < sim.titration.numSwitches       # there and back, and refused at times

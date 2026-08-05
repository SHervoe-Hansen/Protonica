"""
Unit + integration tests for protonica.ncmc, the nonequilibrium candidate Monte Carlo (NCMC)
switching machinery, plus one live end-to-end constant-pH stage.

The module was previously exercised only transitively; these tests pin the work protocol
directly:
- WorkAccumulator bookkeeping,
- cache/restore of the Context,
- LinearPerturbation charge/LJ interpolation (endpoints, midpoint, guards),
- the lambda schedule,
- NCMCDriver.run -- including the exact identity that with NO propagation the accumulated
  work telescopes to Delta U = U(final) - U(initial),
- NCMCMove.run/reject and its restore-on-exception guard,
and finally a live run_ncmc_stage that drives a real switch + acceptance + apply/reject.
"""
import numpy as np
import pytest
import openmm as mm
from openmm import unit as u

from protonica.ncmc import (
    cache_state,
    restore_state,
    WorkAccumulator,
    LinearPerturbation,
    PropagationKernel,
    NCMCDriver,
    NCMCMove,
)
from protonica.integrator import createCpHMDIntegrator
from protonica.cphsimulation import CpHSimulation
from protonica.offsets import ProtonationLambdas
from protonica.titration_data import (
    Atom, NonBondedParams, ProtonationState, TitrationSite,
)
from protonica.moves import Proposal, Scheduler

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


def _potential(ctx, nb, atoms, lam):
    """Set the nonbonded params to a single alchemical state and return the potential energy."""
    LinearPerturbation().apply(nb, atoms, atoms, lam)   # atoms_from == atoms_to -> just writes them
    nb.updateParametersInContext(ctx)
    return ctx.getState(getEnergy=True).getPotentialEnergy()


def _linear_apply_at(ctx, nb, a_from, a_to):
    """
    Build the ``apply_at(lam)`` closure the driver now expects, backed by ``LinearPerturbation``.

    The driver no longer knows how a switch is realized; the caller supplies a closure that puts
    the system at fraction ``lam`` of the switch. Here we drive it the direct-write way
    (``setParticleParameters`` + ``updateParametersInContext``), which is exactly the linear
    interpolation the driver tests want and keeps them independent of the offset machinery
    (offsets are exercised through :class:`NCMCMove` below and in test_offsets.py).
    """
    pert = LinearPerturbation()

    def apply_at(lam):
        pert.apply(nb, a_from, a_to, lam)
        nb.updateParametersInContext(ctx)

    return apply_at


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
# cache_state / restore_state
# ---------------------------------------------------------------------------

def test_cache_and_restore_state_roundtrip():
    _, _, _, ctx = _two_charge_context()
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)        # real velocities to cache
    v0 = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
        u.nanometer / u.picosecond)
    cached = cache_state(ctx)
    ctx.setPositions([mm.Vec3(5, 5, 5), mm.Vec3(9, 9, 9)] * u.nanometer)
    ctx.setVelocitiesToTemperature(900 * u.kelvin, 99)        # clobber BOTH position and velocity
    restore_state(ctx, cached)
    pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    vel = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
        u.nanometer / u.picosecond)
    assert np.allclose(pos[0], [0, 0, 0])
    assert np.allclose(pos[1], [0.4, 0, 0])
    assert np.allclose(vel, v0)                               # velocities restored too, not just positions


def test_cache_and_restore_state_restores_box_vectors():
    # cache_state/restore_state also snapshot the periodic box vectors, so a box change during the
    # switch (e.g. a barostat move) is reverted on restore/reject.
    _, _, _, ctx = _two_charge_context()
    box0 = ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
    cached = cache_state(ctx)
    ctx.setPeriodicBoxVectors(mm.Vec3(5, 0, 0) * u.nanometer,
                              mm.Vec3(0, 6, 0) * u.nanometer,
                              mm.Vec3(0, 0, 7) * u.nanometer)      # clobber the box
    restore_state(ctx, cached)
    box1 = ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
    assert np.allclose(box1, box0)


# ---------------------------------------------------------------------------
# LinearPerturbation
# ---------------------------------------------------------------------------

def test_linear_perturbation_endpoints_and_midpoint():
    system = mm.System()
    nb = mm.NonbondedForce()
    system.addParticle(1.0)
    nb.addParticle(0.0, 0.0, 0.0)
    system.addForce(nb)
    a_from = [_atom("H", 0, 0.0, 0.2, 0.4)]
    a_to = [_atom("H", 0, 1.0, 0.4, 0.8)]
    pert = LinearPerturbation()

    pert.apply(nb, a_from, a_to, lam=0.0)
    q, s, e = nb.getParticleParameters(0)
    assert q.value_in_unit(u.elementary_charge) == pytest.approx(0.0)
    assert s.value_in_unit(u.nanometer) == pytest.approx(0.2)

    pert.apply(nb, a_from, a_to, lam=1.0)
    q, s, e = nb.getParticleParameters(0)
    assert q.value_in_unit(u.elementary_charge) == pytest.approx(1.0)
    assert s.value_in_unit(u.nanometer) == pytest.approx(0.4)

    pert.apply(nb, a_from, a_to, lam=0.5)
    q, s, e = nb.getParticleParameters(0)
    assert q.value_in_unit(u.elementary_charge) == pytest.approx(0.5)      # (1-l)*0 + l*1
    assert s.value_in_unit(u.nanometer) == pytest.approx(0.3)              # midpoint of 0.2, 0.4
    assert e.value_in_unit(u.kilojoule_per_mole) == pytest.approx(0.6)     # midpoint of 0.4, 0.8


def test_linear_perturbation_size_mismatch_raises():
    nb = mm.NonbondedForce()
    with pytest.raises(ValueError):
        LinearPerturbation().apply(nb, [_atom("H", 0, 0.0)],
                                   [_atom("H", 0, 1.0), _atom("X", 1, 1.0)], 0.5)


def test_linear_perturbation_index_mismatch_raises():
    nb = mm.NonbondedForce()
    with pytest.raises(ValueError):
        LinearPerturbation().apply(nb, [_atom("H", 0, 0.0)], [_atom("H", 1, 1.0)], 0.5)


def test_linear_perturbation_unbound_index_raises():
    # An atom with index None (never bound to a system) must raise a clear error, not pass
    # None to setParticleParameters.
    system = mm.System()
    nb = mm.NonbondedForce()
    system.addParticle(1.0)
    nb.addParticle(0.0, 0.0, 0.0)
    system.addForce(nb)
    with pytest.raises(RuntimeError):
        LinearPerturbation().apply(nb, [_atom("H", None, 0.0)], [_atom("H", None, 1.0)], 0.5)


# ---------------------------------------------------------------------------
# NCMCDriver
# ---------------------------------------------------------------------------

def test_lambda_schedule_spans_zero_to_one_inclusive():
    sched = NCMCDriver(n_segments=14).lambda_schedule()
    assert len(sched) == 15
    assert sched[0] == 0.0
    assert sched[-1] == pytest.approx(1.0)
    assert all(a < b for a, b in zip(sched, sched[1:]))       # strictly increasing


def test_ncmc_driver_rejects_zero_segments():
    # n_segments=0 would give a bare ZeroDivisionError in lambda_schedule; the constructor rejects it
    # (n_segments=1 is the instantaneous minimum: a single lambda step from 0 to 1).
    with pytest.raises(ValueError, match="n_segments must be >= 1"):
        NCMCDriver(n_segments=0)


def test_ncmc_driver_zero_propagation_work_equals_delta_U():
    """
    With no propagation the configuration is fixed, so the accumulated protocol work
    telescopes exactly to Delta U = U(atoms_to) - U(atoms_from). This is the sharpest
    check that the work is accumulated correctly.
    """
    _, nb, integ, ctx = _two_charge_context()
    a_from = [_atom("A", 0, 0.8), _atom("B", 1, 0.8)]
    a_to = [_atom("A", 0, 0.8), _atom("B", 1, -0.8)]     # flip one charge -> Coulomb sign flips

    u_from = _potential(ctx, nb, a_from, 0.0)
    u_to = _potential(ctx, nb, a_to, 0.0)                # a_to written at lam=0 (identity) -> U(to)
    _potential(ctx, nb, a_from, 0.0)                     # reset context to atoms_from

    driver = NCMCDriver(n_segments=7, propagation_kernel=PropagationKernel(steps_per_segment=0))
    work = driver.run(ctx, integ, _linear_apply_at(ctx, nb, a_from, a_to))

    assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx(
        (u_to - u_from).value_in_unit(u.kilojoule_per_mole), abs=1e-4)
    assert abs(work.value_in_unit(u.kilojoule_per_mole)) > 1.0     # genuinely nonzero switch


def test_ncmc_driver_single_segment_is_the_instantaneous_limit():
    # n_segments=1 is the instantaneous titration: a single lambda step 0 -> 1 with no propagation, so
    # the work is exactly Delta U = U(atoms_to) - U(atoms_from).
    assert NCMCDriver(n_segments=1).lambda_schedule() == [0.0, 1.0]
    _, nb, integ, ctx = _two_charge_context()
    a_from = [_atom("A", 0, 0.8), _atom("B", 1, 0.8)]
    a_to = [_atom("A", 0, 0.8), _atom("B", 1, -0.8)]
    u_from = _potential(ctx, nb, a_from, 0.0)
    u_to = _potential(ctx, nb, a_to, 0.0)
    _potential(ctx, nb, a_from, 0.0)                              # reset context to atoms_from

    work = NCMCDriver(n_segments=1, propagation_kernel=PropagationKernel(steps_per_segment=0)).run(
        ctx, integ, _linear_apply_at(ctx, nb, a_from, a_to))
    assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx(
        (u_to - u_from).value_in_unit(u.kilojoule_per_mole), abs=1e-4)


def test_ncmc_driver_restores_md_integrator_and_applies_final_state():
    _, nb, integ, ctx = _two_charge_context()
    a_from = [_atom("A", 0, 0.8), _atom("B", 1, 0.8)]
    a_to = [_atom("A", 0, -0.5), _atom("B", 1, -0.5)]
    integ.setCurrentIntegrator(1)                        # pretend we were mid-NCMC
    NCMCDriver(n_segments=4, propagation_kernel=PropagationKernel(steps_per_segment=2)).run(
        ctx, integ, _linear_apply_at(ctx, nb, a_from, a_to))
    assert integ.getCurrentIntegrator() == 0             # switched back to MD (via finally)
    q, _, _ = nb.getParticleParameters(0)
    assert q.value_in_unit(u.elementary_charge) == pytest.approx(-0.5)   # ended at atoms_to


def test_ncmc_driver_restores_step_count_and_time():
    # The switch is a Monte Carlo move: its propagation must not advance the structural-
    # sampling clock. run() snapshots and restores context.getStepCount()/getTime(), so a
    # switch that really propagates leaves both exactly at their pre-switch (non-zero) values.
    _, nb, integ, ctx = _two_charge_context()
    integ.step(7)                                        # establish a non-zero MD clock
    step0 = ctx.getStepCount()
    time0 = ctx.getState().getTime().value_in_unit(u.picosecond)
    assert step0 == 7

    NCMCDriver(n_segments=6, propagation_kernel=PropagationKernel(steps_per_segment=10)).run(
        ctx, integ, _linear_apply_at(
            ctx, nb,
            [_atom("A", 0, 0.8), _atom("B", 1, 0.8)],
            [_atom("A", 0, -0.5), _atom("B", 1, -0.5)]))

    assert ctx.getStepCount() == step0                   # 60 propagation steps rolled back
    assert ctx.getState().getTime().value_in_unit(u.picosecond) == pytest.approx(time0)


# ---------------------------------------------------------------------------
# NCMCMove
# ---------------------------------------------------------------------------

def _offset_move_context(steps_per_segment=0, n_segments=4, **move_kwargs):
    """
    A 2-particle context whose one 2-state site is switched through parameter offsets.

    This is the production wiring in miniature: the ``NonbondedForce`` gets its base parameters
    and offsets from a :class:`ProtonationLambdas` *before* the ``Context`` is built, the context
    starts in the site's current state, and the returned :class:`NCMCMove` drives switches purely
    with ``Context.setParameter`` (no ``getParticleParameters``/``updateParametersInContext``).
    """
    site = TitrationSite(
        residue_index=0, residue_name="X", current_state=0,
        protonation_states=[
            ProtonationState(atoms=[_atom("A", 0, 0.8), _atom("B", 1, 0.8)], proton_count=1),
            ProtonationState(atoms=[_atom("A", 0, -0.8), _atom("B", 1, -0.8)], proton_count=0),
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
    integ = createCpHMDIntegrator()
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1234)
    lambdas.set_state_vector(ctx, [site.current_state])       # start in the current state
    move = NCMCMove(
        ctx, integ, lambdas,
        driver=NCMCDriver(n_segments=n_segments,
                          propagation_kernel=PropagationKernel(steps_per_segment=steps_per_segment)),
        **move_kwargs)
    return system, nb, integ, ctx, lambdas, move


def test_ncmc_move_run_returns_work_and_applies_new_state():
    _, nb, integ, ctx, lambdas, move = _offset_move_context(steps_per_segment=0)
    work, cached = move.run(Proposal(sites=[0], old_states=[0], new_states=[1]))
    assert np.isfinite(work.value_in_unit(u.kilojoule_per_mole))
    # The new state is live in the CONTEXT via its global parameter (lambda_0_1 == 1 selects state
    # 1). Under offsets the state lives in base+globals, so getParticleParameters would return the
    # reference state, not the switched-to one -- the global parameter is the authoritative read.
    assert ctx.getParameter(lambdas.global_name(0, 1)) == pytest.approx(1.0)
    assert cached is not None


def test_ncmc_move_reject_restores_positions():
    _, nb, integ, ctx, lambdas, move = _offset_move_context(steps_per_segment=10)
    before = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer).copy()
    _, cached = move.run(Proposal(sites=[0], old_states=[0], new_states=[1]))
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

    def _boom(context, compound_integrator, apply_at):
        apply_at(0.5)                                       # get half way along the edge...
        ctx.setPositions([mm.Vec3(7, 7, 7), mm.Vec3(8, 8, 8)] * u.nanometer)   # ...and move atoms
        raise RuntimeError("driver failed mid-switch")      # ...then fail

    move.driver.run = _boom
    with pytest.raises(RuntimeError):
        move.run(Proposal(sites=[0], old_states=[0], new_states=[1]))

    after = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    assert np.allclose(before, after)                       # snapshot restored despite the failure
    # Back on the old-state vertex, not stranded at the half-switched 0.5.
    assert ctx.getParameter(lambdas.global_name(0, 1)) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# NCMCMove rejection velocity protocol (momentum flip vs Maxwell-Boltzmann)
# ---------------------------------------------------------------------------

def _velocities(ctx):
    return (ctx.getState(getVelocities=True).getVelocities(asNumpy=True)
            .value_in_unit(u.nanometer / u.picosecond))


def test_ncmc_move_default_rejection_is_reverse():
    _, _, integ, ctx = _two_charge_context()
    assert NCMCMove(ctx, integ, _LAMBDAS_STUB).rejection_velocities == "reverse"


def test_ncmc_move_invalid_rejection_velocities_raises():
    _, _, integ, ctx = _two_charge_context()
    with pytest.raises(ValueError):
        NCMCMove(ctx, integ, _LAMBDAS_STUB, rejection_velocities="keep")


def test_ncmc_move_reinitialize_requires_temperature():
    _, _, integ, ctx = _two_charge_context()
    with pytest.raises(ValueError):
        NCMCMove(ctx, integ, _LAMBDAS_STUB, rejection_velocities="reinitialize")   # no temperature


def test_ncmc_move_requires_lambdas():
    # The switch is offset-driven, so a ProtonationLambdas is mandatory; None must fail loudly
    # rather than silently skip the parameter updates.
    _, _, integ, ctx = _two_charge_context()
    with pytest.raises(ValueError, match="ProtonationLambdas"):
        NCMCMove(ctx, integ, None)


def test_ncmc_move_reject_reverses_velocities():
    # The standard NCMC momentum flip: reject -> (x_0, -v_0).
    _, nb, integ, ctx, lambdas, move = _offset_move_context(
        steps_per_segment=5, rejection_velocities="reverse")
    v0 = _velocities(ctx).copy()
    _, cached = move.run(Proposal(sites=[0], old_states=[0], new_states=[1]))
    move.reject(cached)
    assert np.allclose(_velocities(ctx), -v0)               # flipped to -v_0


def test_ncmc_move_reject_reinitializes_velocities():
    # Maxwell-Boltzmann reinitialization: positions restored, velocities redrawn (not v_0, not -v_0).
    _, nb, integ, ctx, lambdas, move = _offset_move_context(
        steps_per_segment=5, rejection_velocities="reinitialize", temperature=300 * u.kelvin)
    pos0 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer).copy()
    v0 = _velocities(ctx).copy()
    _, cached = move.run(Proposal(sites=[0], old_states=[0], new_states=[1]))
    move.reject(cached)
    after_pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    assert np.allclose(after_pos, pos0)                     # positions restored to x_0
    assert not np.allclose(_velocities(ctx), v0)            # velocities redrawn from Maxwell-Boltzmann
    assert not np.allclose(_velocities(ctx), -v0)           # and not merely the momentum flip


# ---------------------------------------------------------------------------
# Live end-to-end: run_ncmc_stage drives a real switch + acceptance + apply/reject
# ---------------------------------------------------------------------------

def _live_simulation(pH):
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
        residue_index=0, residue_name="AS4", current_state=0,
        protonation_states=[
            ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], proton_count=0),
            ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], proton_count=1),
        ],
    )
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site],
                        mm.Platform.getPlatformByName("Reference"),
                        scheduler=Scheduler(pair_probability=0.0))
    sim.setpH(pH)
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 7)
    return sim


def test_run_ncmc_stage_live_returns_valid_state_vector():
    sim = _live_simulation(pH=7.0)
    vec = sim.titration.run_ncmc_stage()                    # real NCMC switch + acceptance
    assert len(vec) == 1
    assert vec[0] in (0, 1)                                  # a valid protonation-state index
    # bookkeeping and the Context agree on the accepted state's charges
    assert sim.protonation.getStateVector() == vec


@pytest.mark.stochastic
def test_run_ncmc_stage_live_many_stages_stay_consistent():
    sim = _live_simulation(pH=7.0)
    for _ in range(15):
        vec = sim.titration.run_ncmc_stage()
        assert vec == sim.protonation.getStateVector()      # never desync across accept/reject
        assert vec[0] in (0, 1)

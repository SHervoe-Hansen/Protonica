"""
Unit tests for protonica.integrator: the CpHMD CompoundIntegrator and the NCMC-switch
freeze mask.

The NCMC propagator (index 1) carries a per-DOF ``mobile`` mask so the frozen-solute
protocol can hold the solute fixed while only the solvent water relaxes during a switch.
The mask lives on that integrator alone, so structural MD (index 0) still moves everything.
``selectFrozenAtoms`` resolves the ``freeze`` selection ("solute" -> non-water) to atom
indices and rejects the unimplemented whole-system-relaxes mode.

The propagator also has to leave the box and the momenta alone: it omits ``addUpdateContextState``,
which is where a Monte Carlo barostat attempts its volume moves and an Andersen thermostat its
velocity collisions, so neither can act during a switch (the driver-side guards for propagators
built elsewhere are ``protonica.ncmc.suspendBarostats`` and ``suspendThermostats``, tested in
test_ncmc.py).
"""
import numpy as np
import pytest
import openmm as mm
import openmm.app as app
from openmm import unit as u

from protonica.integrator import (
    armNCMCSwitch,
    createCpHMDIntegrator,
    ncmcOnDeviceSwitch,
    readNCMCWork,
    selectFrozenAtoms,
    setFrozenAtoms,
    MD_INTEGRATOR_INDEX,
    NCMC_INTEGRATOR_INDEX,
    SEGMENT_ORDER_PERTURB_FIRST,
    SEGMENT_ORDER_SYMMETRIC,
)
from protonica.offsets import ProtonationLambdas
from protonica.titration_data import Atom, NonBondedParams, TitrationSite, ProtonationState
from protonica.tests._seeds import seedIntegrators


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _two_particle_context(integrator):
    """Two free particles (no forces), each drifting at +1 nm/ps along x from x = 0 and 1."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(1.0)
        nb.addParticle(0.0, 1.0, 0.0)
    system.addForce(nb)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(1, 0, 0)] * u.nanometer)
    ctx.setVelocities([mm.Vec3(1, 0, 0), mm.Vec3(1, 0, 0)] * u.nanometer / u.picosecond)
    return system, ctx


def _x(ctx, i):
    pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    return float(pos[i][0])


def _solute_water_topology():
    """ALA (indices 0,1) + HOH (indices 2,3,4)."""
    top = app.Topology()
    chain = top.addChain()
    ala = top.addResidue("ALA", chain)
    top.addAtom("N", app.element.nitrogen, ala)
    top.addAtom("CA", app.element.carbon, ala)
    hoh = top.addResidue("HOH", chain)
    top.addAtom("O", app.element.oxygen, hoh)
    top.addAtom("H1", app.element.hydrogen, hoh)
    top.addAtom("H2", app.element.hydrogen, hoh)
    return top


def _titratable_topology():
    """AS4 (titratable, indices 0,1,2) + ALA (non-titratable, 3,4) + HOH (5,6,7)."""
    top = app.Topology()
    chain = top.addChain()
    as4 = top.addResidue("AS4", chain)
    top.addAtom("N", app.element.nitrogen, as4)
    top.addAtom("CA", app.element.carbon, as4)
    top.addAtom("CB", app.element.carbon, as4)
    ala = top.addResidue("ALA", chain)
    top.addAtom("N", app.element.nitrogen, ala)
    top.addAtom("CA", app.element.carbon, ala)
    hoh = top.addResidue("HOH", chain)
    top.addAtom("O", app.element.oxygen, hoh)
    top.addAtom("H1", app.element.hydrogen, hoh)
    top.addAtom("H2", app.element.hydrogen, hoh)
    return top


def _site(residueIndex):
    return TitrationSite(residueIndex=residueIndex, residueName="AS4",
                         protonationStates=[ProtonationState(protonCount=0)], currentState=0)


def _barostatted_lj_context(compound, box=2.5, n=64):
    """
    A periodic Lennard-Jones gas under a seeded MonteCarloBarostat that attempts every step.

    Deliberately a dilute gas well away from its equilibrium density, so the barostat's volume
    moves are accepted readily and a barostat that is allowed to act shows up as an unmistakable
    box change within a couple of hundred steps. Every random stream (barostat, Langevin, initial
    velocities) is seeded, so the box trajectory is reproducible on the Reference platform.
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

    barostat = mm.MonteCarloBarostat(1.0 * u.bar, 298.15 * u.kelvin, 1)
    barostat.setRandomNumberSeed(31)
    system.addForce(barostat)

    seedIntegrators(compound, 17)
    ctx = mm.Context(system, compound, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions * u.nanometer)
    ctx.setVelocitiesToTemperature(298.15 * u.kelvin, 5)
    return system, barostat, ctx


def test_the_gas_of_these_tests_is_the_same_every_time():
    volumes = []
    for _ in range(2):
        *_, ctx = _barostatted_lj_context(createCpHMDIntegrator())
        ctx.getIntegrator().step(50)
        volumes.append(_volume(ctx))
    assert volumes[0] == volumes[1] != 2.5 ** 3


def _volume(ctx):
    a, b, c = ctx.getState().getPeriodicBoxVectors()
    return (a[0] * b[1] * c[2]).value_in_unit(u.nanometer ** 3)


def _switching_sites():
    """One 2-state site and one 3-state site: three switching globals between them."""
    def state(charges, protons):
        return ProtonationState(
            atoms=[Atom(name, index, NonBondedParams(q, 0.3, 0.5))
                   for name, index, q in charges],
            protonCount=protons)

    return [
        TitrationSite(residueIndex=0, residueName="CYS", currentState=0,
                      protonationStates=[state([("A", 0, 0.4)], 1), state([("A", 0, -0.6)], 0)]),
        TitrationSite(residueIndex=1, residueName="HIS", currentState=0,
                      protonationStates=[state([("B", 1, 0.3)], 2), state([("B", 1, -0.1)], 1),
                                          state([("B", 1, 0.1)], 1)]),
    ]


def _switching_system(sites):
    """One particle per site, with the sites' offsets and globals registered on the force.

    The on-device propagator writes those globals as CONTEXT parameters, so they have to exist in
    the System before the Context is built -- which is the same ordering
    :class:`~protonica.cphsimulation.CpHSimulation` already enforces for the offsets themselves.
    """
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in sites:
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    ProtonationLambdas(sites).register(nb)
    system.addForce(nb)
    return system


def _program(integrator):
    return [integrator.getComputationStep(i)[0] for i in range(integrator.getNumComputations())]


def _globals(integrator):
    return {integrator.getGlobalVariableName(i)
            for i in range(integrator.getNumGlobalVariables())}


# ---------------------------------------------------------------------------
# Freeze mask on the NCMC propagator
# ---------------------------------------------------------------------------

def test_ncmc_propagator_freezes_masked_atom():
    compound = createCpHMDIntegrator()
    system, ctx = _two_particle_context(compound)
    setFrozenAtoms(compound.getIntegrator(NCMC_INTEGRATOR_INDEX), {0}, system.getNumParticles())

    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
    compound.step(20)

    assert _x(ctx, 0) == pytest.approx(0.0, abs=1e-9)   # frozen: never drifts
    assert _x(ctx, 1) > 1.0                             # mobile: drifted forward


def test_ncmc_propagator_default_mask_moves_everything():
    # Without setFrozenAtoms the mask defaults to all-mobile -> a plain VV propagator.
    compound = createCpHMDIntegrator()
    system, ctx = _two_particle_context(compound)

    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
    compound.step(20)

    assert _x(ctx, 0) > 0.0
    assert _x(ctx, 1) > 1.0


def test_md_integrator_ignores_ncmc_freeze_mask():
    # The mask lives on the NCMC integrator only; structural MD (index 0) still moves a particle
    # that is frozen for NCMC.
    #
    # Give particle 0 a fast +20 nm/ps drift so its ballistic motion dominates the Langevin thermal
    # spread. With the helper's default +1 nm/ps the drift (~0.06 nm over 30 steps) is comparable to
    # the thermal random walk (v_thermal ~ 1.6 nm/ps for a 1 amu particle at 298 K), and -- because
    # both scale with time, so more steps cannot help -- an unlucky thermal draw could cancel the
    # drift and leave the particle near its start, which made this assertion flake. At +20 nm/ps the
    # drift is ~12x the thermal velocity, so the particle reliably moves regardless of the draw.
    compound = createCpHMDIntegrator()
    system, ctx = _two_particle_context(compound)
    ctx.setVelocities([mm.Vec3(20, 0, 0), mm.Vec3(20, 0, 0)] * u.nanometer / u.picosecond)
    setFrozenAtoms(compound.getIntegrator(NCMC_INTEGRATOR_INDEX), {0}, system.getNumParticles())

    compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
    compound.step(30)

    assert abs(_x(ctx, 0)) > 1e-3                       # moved under MD despite the NCMC freeze


# ---------------------------------------------------------------------------
# Selection resolution
# ---------------------------------------------------------------------------

def test_selectFrozenAtoms_solute_freezes_non_water():
    # "solute" = everything but water: AS4 (0,1,2) + ALA (3,4) freeze; HOH (5,6,7) relaxes.
    assert selectFrozenAtoms(_titratable_topology(), "solute") == {0, 1, 2, 3, 4}


def test_selectFrozenAtoms_titratable_freezes_only_titratable_residues():
    # "titratable" = only residues hosting a site: AS4 (0,1,2); ALA and water relax.
    frozen = selectFrozenAtoms(_titratable_topology(), "titratable", titrationSites=[_site(0)])
    assert frozen == {0, 1, 2}


def test_selectFrozenAtoms_titratable_requires_sites():
    with pytest.raises(ValueError):
        selectFrozenAtoms(_titratable_topology(), "titratable")


def test_selectFrozenAtoms_none_freezes_nothing():
    # freeze=None pins nothing, so the whole system relaxes during the switch. NCMC itself is
    # indifferent to the selection; what constrains this setting is the move set, and that is
    # enforced by CpHSimulation and TitrationManager, which know it -- not here, which sees only
    # the topology.
    assert selectFrozenAtoms(_solute_water_topology(), None) == set()
    assert selectFrozenAtoms(None, None) == set()          # no topology needed to pin nothing


def test_selectFrozenAtoms_unknown_selection_raises():
    with pytest.raises(ValueError):
        selectFrozenAtoms(_solute_water_topology(), "backbone")


def test_selectFrozenAtoms_titratable_missing_residue_index_raises():
    # A titration site pointing at a residue index absent from the topology gets a descriptive
    # ValueError, not a bare KeyError (the sites and the topology must come from the same system).
    with pytest.raises(ValueError, match="residue index"):
        selectFrozenAtoms(_titratable_topology(), "titratable", titrationSites=[_site(999)])


def test_integrator_indices_match_the_compound_layout():
    # Every other test names the two integrators through these constants, so this is the one place
    # their values are pinned: index 0 holds the Langevin structural sampler and index 1 the
    # freeze-capable velocity-Verlet propagator. Renumbering the constants without renumbering
    # addIntegrator (or the reverse) fails here rather than silently writing the freeze mask onto
    # the MD integrator, which would hold the solute fixed during structural sampling and raise
    # nothing at all.
    assert (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX) == (0, 1)

    compound = createCpHMDIntegrator()
    assert isinstance(compound.getIntegrator(MD_INTEGRATOR_INDEX), mm.LangevinMiddleIntegrator)
    ncmc = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    assert isinstance(ncmc, mm.CustomIntegrator)
    assert "mobile" in [ncmc.getPerDofVariableName(i)
                        for i in range(ncmc.getNumPerDofVariables())]


def test_createCpHMDIntegrator_applies_non_default_parameters():
    # The defaults are exercised everywhere else; pin that the non-default knobs actually reach both
    # integrators of the compound (index 0 Langevin MD, index 1 NCMC velocity-Verlet).
    integ = createCpHMDIntegrator(
        langevinTemperature=310.0 * u.kelvin,
        langevinFrictionCoefficient=2.0 * u.picosecond**-1,
        langevinStepSize=1.5 * u.femtosecond,
        langevinConstraintTolerance=1e-6,
        vvStepSize=0.5 * u.femtosecond,
        vvConstraintTolerance=1e-7,
    )
    md = integ.getIntegrator(MD_INTEGRATOR_INDEX)
    ncmc = integ.getIntegrator(NCMC_INTEGRATOR_INDEX)
    assert md.getTemperature().value_in_unit(u.kelvin) == pytest.approx(310.0)
    assert md.getFriction().value_in_unit(u.picosecond**-1) == pytest.approx(2.0)
    assert md.getStepSize().value_in_unit(u.femtosecond) == pytest.approx(1.5)
    assert md.getConstraintTolerance() == pytest.approx(1e-6)
    assert ncmc.getStepSize().value_in_unit(u.femtosecond) == pytest.approx(0.5)
    assert ncmc.getConstraintTolerance() == pytest.approx(1e-7)


# ---------------------------------------------------------------------------
# Freeze mask vs. forces and constraints (the parts the free-particle tests can't see)
# ---------------------------------------------------------------------------

def test_ncmc_freeze_holds_atom_under_force():
    # A frozen atom under a REAL force must neither drift NOR accumulate velocity -- this
    # distinguishes "mask on the position drift only" from "mask on the velocity kicks too".
    system = mm.System()
    for _ in range(2):
        system.addParticle(1.0)
    ext = mm.CustomExternalForce("1000*x")          # constant force -1000 in x on each particle
    for i in range(2):
        ext.addParticle(i, [])
    system.addForce(ext)
    compound = createCpHMDIntegrator()
    ctx = mm.Context(system, compound, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(1, 0, 0)] * u.nanometer)
    ctx.setVelocities([mm.Vec3(0, 0, 0), mm.Vec3(0, 0, 0)] * (u.nanometer / u.picosecond))
    setFrozenAtoms(compound.getIntegrator(NCMC_INTEGRATOR_INDEX), {0}, 2)

    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
    compound.step(30)

    pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    vel = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
        u.nanometer / u.picosecond)
    assert np.allclose(pos[0], [0, 0, 0])            # frozen: no drift despite the force
    assert np.allclose(vel[0], [0, 0, 0])            # frozen: no velocity kicked in either
    assert pos[1][0] < 1.0                           # mobile atom accelerated by the force


# ---------------------------------------------------------------------------
# The propagator vs. a barostat and a thermostat: fixed volume, untouched momenta
# ---------------------------------------------------------------------------

def test_ncmc_propagator_has_no_update_context_state_step():
    # The structural invariant behind the tests below: UpdateContextState is the step that lets a
    # Force act between time steps, and it is where a Monte Carlo barostat attempts its volume
    # moves and an Andersen thermostat its velocity collisions. The propagator must not carry it.
    # Bind the compound to a name: the integrators belong to it, so reading a step off
    # createCpHMDIntegrator().getIntegrator(...) inline would introspect a freed object and report
    # an empty program, which passes this assertion for the wrong reason.
    compound = createCpHMDIntegrator()
    ncmc = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    step_types = [ncmc.getComputationStep(i)[0] for i in range(ncmc.getNumComputations())]
    assert step_types                                            # the program was really read
    assert mm.CustomIntegrator.UpdateContextState not in step_types


def test_barostat_does_not_move_the_box_during_ncmc_propagation():
    # A barostat attempting a volume move every single step still leaves the box untouched while
    # the NCMC propagator runs. The positive control below shows the barostat is live and eager:
    # the same barostat, same context, resizes the box under the structural-MD integrator.
    compound = createCpHMDIntegrator()
    _, barostat, ctx = _barostatted_lj_context(compound)
    assert barostat.getFrequency() == 1

    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
    volume_before = _volume(ctx)
    compound.step(200)
    assert _volume(ctx) == pytest.approx(volume_before, rel=1e-12)   # switch stays at fixed volume

    compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)               # positive control
    volume_before = _volume(ctx)
    compound.step(200)
    assert _volume(ctx) != pytest.approx(volume_before, rel=1e-12)   # MD really is barostatted


def test_ncmc_propagator_freeze_mask_holds_under_a_barostat():
    # The physical reason the box must not move: a volume move rescales the centroid of every
    # molecule, frozen ones included, so a barostat acting during a switch would drag the pinned
    # solute along with it and change the inter-site geometry the proposal densities assume.
    compound = createCpHMDIntegrator()
    system, _, ctx = _barostatted_lj_context(compound)
    frozen = {0, 1, 2}
    setFrozenAtoms(compound.getIntegrator(NCMC_INTEGRATOR_INDEX), frozen,
                   system.getNumParticles())
    before = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)

    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
    compound.step(200)

    after = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    assert np.allclose(after[sorted(frozen)], before[sorted(frozen)])   # pinned atoms never moved
    assert not np.allclose(after, before)                              # the rest did


def test_thermostat_does_not_redraw_velocities_during_ncmc_propagation():
    # The momenta a switch starts from are its own: an Andersen thermostat, which collides through
    # the same UpdateContextState hook, cannot redraw them while the NCMC propagator runs. The
    # system carries no forces, so the propagator conserves the velocities exactly and any
    # difference at all would be a collision. There is no positive control here -- the Langevin MD
    # at index 0 changes velocities on its own account, so it would prove nothing -- but the live
    # collision-frequency parameter shows the thermostat is attached and armed rather than absent;
    # that it is eager enough to fire at this rate is the business of test_ncmc.py, which lets it.
    system = mm.System()
    for _ in range(32):
        system.addParticle(12.0)
    thermostat = mm.AndersenThermostat(298.15 * u.kelvin, 1000.0 / u.picosecond)
    thermostat.setRandomNumberSeed(31)
    system.addForce(thermostat)
    compound = createCpHMDIntegrator(langevinTemperature=298.15 * u.kelvin)
    ctx = mm.Context(system, compound, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(np.zeros((32, 3)) * u.nanometer)
    ctx.setVelocitiesToTemperature(298.15 * u.kelvin, 5)
    assert ctx.getParameter(mm.AndersenThermostat.CollisionFrequency()) == pytest.approx(1000.0)

    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
    before = (ctx.getState(getVelocities=True).getVelocities(asNumpy=True)
              .value_in_unit(u.nanometer / u.picosecond).copy())
    compound.step(200)                                   # 0.4 ps at 1000 collisions/ps
    after = (ctx.getState(getVelocities=True).getVelocities(asNumpy=True)
             .value_in_unit(u.nanometer / u.picosecond))
    assert np.allclose(after, before)                    # not one collision during the switch


def test_ncmc_propagator_conserves_energy_with_constraints():
    # Rigid triangle (3 constraints) under a harmonic tether. The SHAKE velocity correction
    # (x - x1)/dt is load-bearing on constrained DOFs: dropping it inflates the total-energy
    # drift by ~10x. This gives that term teeth (the free-particle freeze tests can't).
    system = mm.System()
    for m in (16.0, 1.0, 1.0):
        system.addParticle(m)
    system.addConstraint(0, 1, 0.09572 * u.nanometer)
    system.addConstraint(0, 2, 0.09572 * u.nanometer)
    system.addConstraint(1, 2, 0.15139 * u.nanometer)
    ext = mm.CustomExternalForce("50000*(x*x+y*y+z*z)")
    for i in range(3):
        ext.addParticle(i, [])
    system.addForce(ext)
    compound = createCpHMDIntegrator(vvStepSize=1.0 * u.femtoseconds)
    ctx = mm.Context(system, compound, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0.1, 0, 0), mm.Vec3(0.1 + 0.0957, 0, 0),
                      mm.Vec3(0.1 + 0.024, 0.0927, 0)] * u.nanometer)
    ctx.setVelocities([mm.Vec3(1, 2, -1), mm.Vec3(-3, 1, 2), mm.Vec3(2, -2, 1)]
                      * (u.nanometer / u.picosecond))

    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
    energies = []
    for _ in range(200):
        compound.step(5)
        st = ctx.getState(getEnergy=True)
        energies.append((st.getKineticEnergy() + st.getPotentialEnergy()).value_in_unit(
            u.kilojoule_per_mole))

    drift = max(energies) - min(energies)
    assert drift < 500.0        # corrected propagator ~130; uncorrected drifts ~2100


# ---------------------------------------------------------------------------
# The on-device switching program
#
# With titrationSites and stepsPerSegment, the propagator carries the whole NCMC segment --
# perturbation, work accumulation, propagation -- so one step() is one segment and NCMCDriver runs
# a switch with a single call. Without them it is the plain per-MD-step propagator every test above
# exercises, which is what keeps a caller-supplied CompoundIntegrator working.
# ---------------------------------------------------------------------------

def test_plain_propagator_carries_no_on_device_switch():
    # The default build is unchanged, and ncmcOnDeviceSwitch says so -- which is how NCMCDriver
    # decides to fall back to the host-driven loop.
    compound = createCpHMDIntegrator()
    assert ncmcOnDeviceSwitch(compound.getIntegrator(NCMC_INTEGRATOR_INDEX)) is None


def test_ncmcOnDeviceSwitch_ignores_a_stock_integrator():
    # A caller-supplied propagator need not be a CustomIntegrator at all.
    assert ncmcOnDeviceSwitch(mm.VerletIntegrator(1.0 * u.femtoseconds)) is None


def test_on_device_propagator_reports_its_protocol_and_globals():
    sites = _switching_sites()
    compound = createCpHMDIntegrator(titrationSites=sites, stepsPerSegment=8)
    switch = ncmcOnDeviceSwitch(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert switch.stepsPerSegment == 8
    assert switch.segmentOrder == SEGMENT_ORDER_SYMMETRIC                  # the default
    # One global per NON-reference state: 1 for the two-state site, 2 for the three-state one.
    assert switch.driveable == set(ProtonationLambdas(sites).names())
    assert len(switch.driveable) == 3
    legacy = createCpHMDIntegrator(titrationSites=sites, stepsPerSegment=7,
                                   segmentOrder=SEGMENT_ORDER_PERTURB_FIRST)
    assert ncmcOnDeviceSwitch(legacy.getIntegrator(NCMC_INTEGRATOR_INDEX)).segmentOrder \
        == SEGMENT_ORDER_PERTURB_FIRST


def test_on_device_propagator_unrolls_the_propagation():
    # The unrolling is not cosmetic: with a single propagation step in the program, every path from
    # it wraps around to the work accumulation's energy read, so OpenMM computes the energy on
    # every MD step (~25% slower) and the saving disappears. Written out, only the last step of a
    # segment can reach it.
    sites = _switching_sites()
    n_globals = len(ProtonationLambdas(sites).names())
    plain = createCpHMDIntegrator()
    per_step = len(_program(plain.getIntegrator(NCMC_INTEGRATOR_INDEX)))
    for segmentOrder, counts in ((SEGMENT_ORDER_SYMMETRIC, (2, 6, 24)),
                                  (SEGMENT_ORDER_PERTURB_FIRST, (1, 5, 25))):
        for stepsPerSegment in counts:
            compound = createCpHMDIntegrator(titrationSites=sites,
                                             stepsPerSegment=stepsPerSegment,
                                             segmentOrder=segmentOrder)
            program = _program(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))
            constrain_positions = program.count(mm.CustomIntegrator.ConstrainPositions)
            assert constrain_positions == stepsPerSegment
            # 2 energy reads + index + lambda + one write per switching global, and the propagation
            # -- the same length whichever side of the perturbation the steps sit on.
            assert len(program) == 4 + n_globals + stepsPerSegment * per_step


def test_on_device_propagator_with_zero_propagation_has_no_dynamics():
    # stepsPerSegment=0 is the instantaneous limit the correctness tests use: perturbation and
    # work only, no propagation at all.
    sites = _switching_sites()
    compound = createCpHMDIntegrator(titrationSites=sites, stepsPerSegment=0)
    program = _program(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert mm.CustomIntegrator.ComputePerDof not in program
    assert (program.count(mm.CustomIntegrator.ComputeGlobal)
            == 4 + len(ProtonationLambdas(sites).names()))
    assert ncmcOnDeviceSwitch(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))[0] == 0


def test_on_device_propagator_has_no_update_context_state_step():
    # The invariant of test_ncmc_propagator_has_no_update_context_state_step must survive the
    # bigger program: a barostat or thermostat still cannot act during a switch.
    compound = createCpHMDIntegrator(titrationSites=_switching_sites(), stepsPerSegment=6)
    program = _program(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert program
    assert mm.CustomIntegrator.UpdateContextState not in program


def test_on_device_propagator_keeps_the_freeze_mask():
    # setFrozenAtoms writes the per-DOF 'mobile' variable, which the bigger program still carries.
    sites = _switching_sites()
    compound = createCpHMDIntegrator(titrationSites=sites, stepsPerSegment=4)
    system = _switching_system(sites)
    ctx = mm.Context(system, compound, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    setFrozenAtoms(compound.getIntegrator(NCMC_INTEGRATOR_INDEX), {0}, system.getNumParticles())
    mask = compound.getIntegrator(NCMC_INTEGRATOR_INDEX).getPerDofVariableByName("mobile")
    assert list(mask[0]) == [0.0, 0.0, 0.0]
    assert list(mask[1]) == [1.0, 1.0, 1.0]


def test_on_device_propagator_needs_the_globals_registered_first():
    # The program writes the switching globals as CONTEXT parameters, so they have to be on the
    # NonbondedForce before the Context is built. CpHSimulation already registers them there (it
    # has to: offsets cannot be added to a live Context), so this only bites someone assembling a
    # Context by hand -- and it should bite loudly rather than silently not switching.
    sites = _switching_sites()
    compound = createCpHMDIntegrator(titrationSites=sites, stepsPerSegment=2)
    bare = mm.System()                                   # no ProtonationLambdas registered
    nb = mm.NonbondedForce()
    for _ in sites:
        bare.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    bare.addForce(nb)
    with pytest.raises(Exception, match="protonica_lambda"):
        mm.Context(bare, compound, mm.Platform.getPlatformByName("Reference"))


def test_createCpHMDIntegrator_requires_both_on_device_arguments():
    # Half a specification cannot build the program: the propagation is unrolled stepsPerSegment
    # times and needs one addComputeGlobal per site global, so both are structural.
    with pytest.raises(ValueError, match="both titrationSites and stepsPerSegment"):
        createCpHMDIntegrator(titrationSites=_switching_sites())
    with pytest.raises(ValueError, match="both titrationSites and stepsPerSegment"):
        createCpHMDIntegrator(stepsPerSegment=10)


def test_createCpHMDIntegrator_rejects_negative_steps_per_segment():
    with pytest.raises(ValueError, match=">= 0"):
        createCpHMDIntegrator(titrationSites=_switching_sites(), stepsPerSegment=-1)


def test_armNCMCSwitch_writes_the_edge_and_resets_the_accumulator():
    sites = _switching_sites()
    lambdas = ProtonationLambdas(sites)
    compound = createCpHMDIntegrator(titrationSites=sites, stepsPerSegment=2)
    propagator = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    propagator.setGlobalVariableByName("ncmc_work", 12.5)          # stale value from a past switch
    propagator.setGlobalVariableByName("ncmc_index", 99.0)

    coefficients = {name: (0.0, 0.0) for name in lambdas.names()}
    coefficients.update(lambdas.edge(1, 1, 2))                     # a non-reference cross-fade
    armNCMCSwitch(propagator, coefficients, numSegments=40)

    assert readNCMCWork(propagator) == 0.0
    assert propagator.getGlobalVariableByName("ncmc_index") == 0.0
    assert propagator.getGlobalVariableByName("ncmc_nseg") == 40.0
    # State 1 ramps down and state 2 ramps up; the two-state site's global stands still.
    assert propagator.getGlobalVariableByName(f"{lambdas.globalName(1, 1)}_start") == 1.0
    assert propagator.getGlobalVariableByName(f"{lambdas.globalName(1, 1)}_delta") == -1.0
    assert propagator.getGlobalVariableByName(f"{lambdas.globalName(1, 2)}_start") == 0.0
    assert propagator.getGlobalVariableByName(f"{lambdas.globalName(1, 2)}_delta") == 1.0
    assert propagator.getGlobalVariableByName(f"{lambdas.globalName(0, 1)}_delta") == 0.0


def test_armNCMCSwitch_rejects_a_global_the_propagator_cannot_drive():
    # Building the integrator from different titration sites than the switch uses has to fail
    # loudly rather than silently leaving that site behind.
    sites = _switching_sites()
    compound = createCpHMDIntegrator(titrationSites=sites, stepsPerSegment=2)
    with pytest.raises(mm.OpenMMException, match="protonica_lambda_9_1"):
        armNCMCSwitch(compound.getIntegrator(NCMC_INTEGRATOR_INDEX),
                      {"protonica_lambda_9_1": (0.0, 1.0)}, numSegments=4)


def test_a_step_of_the_relaxation_keeps_the_velocity_that_its_friction_leaves():
    # Nothing acts on a free particle, and at a temperature of nearly zero no noise does: each step is exp(-friction*dt).
    compound = createCpHMDIntegrator(langevinTemperature=1e-12 * u.kelvin, vvStepSize=2.0 * u.femtoseconds,
                                     propagatorFriction=50.0 / u.picosecond)
    system = mm.System()
    system.addParticle(12.0)
    context = mm.Context(system, compound, mm.Platform.getPlatformByName("Reference"))
    context.setPositions([[0.0, 0.0, 0.0]])
    context.setVelocities([[1.0, 0.0, 0.0]])
    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
    compound.step(20)
    velocity = context.getState(getVelocities=True).getVelocities(asNumpy=True)._value[0]
    assert velocity == pytest.approx([np.exp(-50.0 * 0.002 * 20), 0.0, 0.0], abs=1e-6)

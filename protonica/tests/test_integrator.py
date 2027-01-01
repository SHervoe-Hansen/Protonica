"""
Unit tests for protonica.integrator: the CpHMD CompoundIntegrator and the freeze mask of the NCMC
switch.

The NCMC propagator (index 1) has a per-DOF ``mobile`` mask. With it the frozen-solute protocol can
keep the solute fixed while only the water relaxes during a switch. The mask belongs to that
integrator only, so structural MD (index 0) still moves everything. ``selectFrozenAtoms`` turns the
``freeze`` selection ("solute" means all but water) into atom indices and rejects the mode in which
the whole system relaxes, which is not implemented.

The propagator must also leave the box and the momenta unchanged. It omits
``addUpdateContextState``, the step at which a Monte Carlo barostat attempts its volume moves and an
Andersen thermostat its velocity collisions, so neither can act during a switch. Propagators built
elsewhere are protected by ``protonica.ncmc.suspendBarostats`` and ``suspendThermostats`` in the
driver, which are tested in test_ncmc.py.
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
    """Return two free particles (no forces) at x = 0 and 1, each drifting at +1 nm/ps along x."""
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
    Return a periodic Lennard-Jones gas with a seeded MonteCarloBarostat that attempts a move at
    every step.

    The gas is dilute on purpose and far from its equilibrium density. The volume moves of the
    barostat are then accepted readily, and a barostat that is allowed to act changes the box
    clearly within a couple of hundred steps. All random streams (barostat, Langevin, initial
    velocities) are seeded, so the box trajectory is reproducible on the Reference platform.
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


def test_barostatted_lj_gas_is_reproducible():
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
    """Return one 2-state site and one 3-state site, with three switching globals in total."""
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
    """Return one particle per site, with the offsets and globals of the sites registered on the
    force.

    The on-device propagator writes these globals as CONTEXT parameters, so they must exist in the
    System before the Context is built. :class:`~protonica.cphsimulation.CpHSimulation` already
    requires the same order for the offsets.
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
    # Without setFrozenAtoms all particles are mobile, which gives a plain VV propagator.
    compound = createCpHMDIntegrator()
    system, ctx = _two_particle_context(compound)

    compound.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
    compound.step(20)

    assert _x(ctx, 0) > 0.0
    assert _x(ctx, 1) > 1.0


def test_md_integrator_ignores_ncmc_freeze_mask():
    # The mask belongs to the NCMC integrator only. Structural MD (index 0) still moves a particle
    # that is frozen for NCMC.
    #
    # Give particle 0 a fast drift of +20 nm/ps, so that its ballistic motion is larger than the
    # thermal spread of the Langevin dynamics. With the default drift of +1 nm/ps (~0.06 nm over 30
    # steps), an unlucky thermal draw could cancel the drift and leave the particle near its start,
    # and the test would be flaky. The thermal velocity of a 1 amu particle at 298 K is about 1.6
    # nm/ps, and both motions grow with time, so more steps would not help. At +20 nm/ps the drift
    # is about 12 times the thermal velocity, and the particle reliably moves.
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
    # "solute" means everything but water. AS4 (0,1,2) and ALA (3,4) freeze, and HOH (5,6,7)
    # relaxes.
    assert selectFrozenAtoms(_titratable_topology(), "solute") == {0, 1, 2, 3, 4}


def test_selectFrozenAtoms_titratable_freezes_only_titratable_residues():
    # "titratable" means only residues with a site. AS4 (0,1,2) freezes, and ALA and water relax.
    frozen = selectFrozenAtoms(_titratable_topology(), "titratable", titrationSites=[_site(0)])
    assert frozen == {0, 1, 2}


def test_selectFrozenAtoms_titratable_requires_sites():
    with pytest.raises(ValueError):
        selectFrozenAtoms(_titratable_topology(), "titratable")


def test_selectFrozenAtoms_none_freezes_nothing():
    # freeze=None freezes nothing, so the whole system relaxes during the switch. NCMC itself works
    # with any selection. The limits on this setting come from the move set. CpHSimulation and
    # TitrationManager know the move set and enforce them. This function only sees the topology.
    assert selectFrozenAtoms(_solute_water_topology(), None) == set()
    assert selectFrozenAtoms(None, None) == set()          # no topology needed to pin nothing


def test_selectFrozenAtoms_unknown_selection_raises():
    with pytest.raises(ValueError):
        selectFrozenAtoms(_solute_water_topology(), "backbone")


def test_selectFrozenAtoms_titratable_missing_residue_index_raises():
    # A titration site with a residue index that is not in the topology must give a descriptive
    # ValueError and not a bare KeyError. The sites and the topology must come from the same system.
    with pytest.raises(ValueError, match="residue index"):
        selectFrozenAtoms(_titratable_topology(), "titratable", titrationSites=[_site(999)])


def test_integrator_indices_match_the_compound_layout():
    # The other tests refer to the two integrators through these constants, so their values are
    # checked only here. Index 0 is the Langevin structural sampler and index 1 the velocity-Verlet
    # propagator that can freeze atoms. The constants and the order of addIntegrator must be changed
    # together. Otherwise the freeze mask could silently be written to the MD integrator, which
    # would hold the solute fixed during structural sampling without any error. This test fails in
    # that case.
    assert (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX) == (0, 1)

    compound = createCpHMDIntegrator()
    assert isinstance(compound.getIntegrator(MD_INTEGRATOR_INDEX), mm.LangevinMiddleIntegrator)
    ncmc = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    assert isinstance(ncmc, mm.CustomIntegrator)
    assert "mobile" in [ncmc.getPerDofVariableName(i)
                        for i in range(ncmc.getNumPerDofVariables())]


def test_createCpHMDIntegrator_applies_non_default_parameters():
    # The defaults are used everywhere else. This checks that non-default settings reach both
    # integrators of the compound, the Langevin MD (index 0) and the NCMC velocity Verlet (index 1).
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
# Freeze mask with forces and constraints, which the free-particle tests cannot check
# ---------------------------------------------------------------------------

def test_ncmc_frozen_atom_does_not_move_under_force():
    # A frozen atom under a REAL force must neither drift NOR gain velocity. This distinguishes a
    # mask that acts only on the position update from one that also acts on the velocity kicks.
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
    # The tests below rely on this property. UpdateContextState is the step at which a Force can act
    # between time steps. A Monte Carlo barostat attempts its volume moves there, and an Andersen
    # thermostat its velocity collisions. The propagator must not contain it. The compound is bound
    # to a name because it owns the integrators. Reading a step from
    # createCpHMDIntegrator().getIntegrator(...) inline would look into a freed object and report an
    # empty program, so the assertion would pass for the wrong reason.
    compound = createCpHMDIntegrator()
    ncmc = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    step_types = [ncmc.getComputationStep(i)[0] for i in range(ncmc.getNumComputations())]
    assert step_types                                            # the program was really read
    assert mm.CustomIntegrator.UpdateContextState not in step_types


def test_barostat_does_not_move_the_box_during_ncmc_propagation():
    # A barostat that attempts a volume move at every step still leaves the box unchanged while the
    # NCMC propagator runs. The positive control below shows that the barostat is active: in the
    # same context it resizes the box under the structural-MD integrator.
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
    # The box must not move for a physical reason. A volume move rescales the centroid of every
    # molecule, including frozen ones. A barostat that acts during a switch would therefore move the
    # frozen solute and change the geometry between sites that the proposal densities assume.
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
    # A switch keeps its own momenta. An Andersen thermostat collides through the same
    # UpdateContextState step, so it cannot redraw them while the NCMC propagator runs. The system
    # has no forces, so the propagator conserves the velocities exactly and any difference would be
    # a collision. There is no positive control here, because the Langevin MD at index 0 changes
    # velocities by itself and would prove nothing. The collision frequency parameter shows that the
    # thermostat is attached and active. test_ncmc.py shows that it fires at this rate.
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
    # A rigid triangle (3 constraints) with a harmonic tether. The SHAKE velocity correction (x -
    # x1)/dt matters for constrained degrees of freedom. Without it the drift of the total energy is
    # about 10 times larger. The free-particle freeze tests cannot detect this.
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
    assert drift < 500.0        # drift is ~130 with the corrected propagator and ~2100 without


# ---------------------------------------------------------------------------
# The on-device switching program
#
# With titrationSites and stepsPerSegment the propagator contains the whole NCMC segment, which is
# perturbation, work accumulation and propagation. One step() is then one segment, and NCMCDriver
# runs a switch with a single call. Without them it is the plain propagator that takes one MD step
# per step(), which all tests above use. A CompoundIntegrator supplied by the caller therefore keeps
# working.
# ---------------------------------------------------------------------------

def test_plain_propagator_has_no_on_device_switch():
    # The default build is unchanged, and ncmcOnDeviceSwitch reports this. NCMCDriver then falls
    # back to the loop on the host.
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
    # Unrolling the program matters for speed. With a single propagation step in the program, every
    # path from it wraps around to the energy read of the work accumulation. OpenMM then computes
    # the energy at every MD step, which is about 25 % slower, and the gain is lost. With the steps
    # written out, only the last step of a segment reaches the energy read.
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
            # 2 energy reads, index, lambda, one write per switching global and the propagation. The
            # length is the same on whichever side of the perturbation the steps are.
            assert len(program) == 4 + n_globals + stepsPerSegment * per_step


def test_on_device_propagator_with_zero_propagation_has_no_dynamics():
    # stepsPerSegment=0 is the instantaneous limit used by the correctness tests, with only
    # perturbation and work and no propagation.
    sites = _switching_sites()
    compound = createCpHMDIntegrator(titrationSites=sites, stepsPerSegment=0)
    program = _program(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert mm.CustomIntegrator.ComputePerDof not in program
    assert (program.count(mm.CustomIntegrator.ComputeGlobal)
            == 4 + len(ProtonationLambdas(sites).names()))
    assert ncmcOnDeviceSwitch(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))[0] == 0


def test_on_device_propagator_has_no_update_context_state_step():
    # The property checked by test_ncmc_propagator_has_no_update_context_state_step must also hold
    # for the larger program. A barostat or thermostat still cannot act during a switch.
    compound = createCpHMDIntegrator(titrationSites=_switching_sites(), stepsPerSegment=6)
    program = _program(compound.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert program
    assert mm.CustomIntegrator.UpdateContextState not in program


def test_on_device_propagator_keeps_the_freeze_mask():
    # setFrozenAtoms writes the per-DOF variable 'mobile', which the larger program still has.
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
    # The program writes the switching globals as CONTEXT parameters, so they must be on the
    # NonbondedForce before the Context is built. CpHSimulation already registers them there,
    # because offsets cannot be added to a live Context. The problem can therefore only occur for
    # someone who builds a Context directly. It must raise an error and not silently skip the
    # switch.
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
    # An incomplete specification cannot build the program. The propagation is unrolled
    # stepsPerSegment times and needs one addComputeGlobal per site global, so both arguments are
    # needed.
    with pytest.raises(ValueError, match="both titrationSites and stepsPerSegment"):
        createCpHMDIntegrator(titrationSites=_switching_sites())
    with pytest.raises(ValueError, match="both titrationSites and stepsPerSegment"):
        createCpHMDIntegrator(stepsPerSegment=10)


def test_createCpHMDIntegrator_rejects_negative_steps_per_segment():
    with pytest.raises(ValueError, match="must not be negative"):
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
    # State 1 ramps down and state 2 ramps up. The global of the two-state site does not change.
    assert propagator.getGlobalVariableByName(f"{lambdas.globalName(1, 1)}_start") == 1.0
    assert propagator.getGlobalVariableByName(f"{lambdas.globalName(1, 1)}_delta") == -1.0
    assert propagator.getGlobalVariableByName(f"{lambdas.globalName(1, 2)}_start") == 0.0
    assert propagator.getGlobalVariableByName(f"{lambdas.globalName(1, 2)}_delta") == 1.0
    assert propagator.getGlobalVariableByName(f"{lambdas.globalName(0, 1)}_delta") == 0.0


def test_armNCMCSwitch_rejects_a_global_the_propagator_cannot_drive():
    # An integrator built from other titration sites than the switch uses must raise an error. It
    # must not silently leave a site behind.
    sites = _switching_sites()
    compound = createCpHMDIntegrator(titrationSites=sites, stepsPerSegment=2)
    with pytest.raises(mm.OpenMMException, match="protonica_lambda_9_1"):
        armNCMCSwitch(compound.getIntegrator(NCMC_INTEGRATOR_INDEX),
                      {"protonica_lambda_9_1": (0.0, 1.0)}, numSegments=4)


def test_propagator_friction_scales_velocity_at_each_step():
    # No forces act on a free particle, and at a temperature near zero there is no noise, so each
    # step only scales the velocity by exp(-friction*dt).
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

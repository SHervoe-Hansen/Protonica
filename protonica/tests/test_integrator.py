"""
Unit tests for protonica.integrator: the CpHMD CompoundIntegrator and the NCMC-switch
freeze mask.

The NCMC propagator (index 1) carries a per-DOF ``mobile`` mask so the frozen-solute
protocol can hold the solute fixed while only the solvent water relaxes during a switch.
The mask lives on that integrator alone, so structural MD (index 0) still moves everything.
``selectFrozenAtoms`` resolves the ``freeze`` selection ("solute" -> non-water) to atom
indices and rejects the unimplemented whole-system-relaxes mode.
"""
import numpy as np
import pytest
import openmm as mm
import openmm.app as app
from openmm import unit as u

from protonica.integrator import (
    createCpHMDIntegrator,
    selectFrozenAtoms,
    setFrozenAtoms,
    NCMC_INTEGRATOR_INDEX,
)
from protonica.titration_data import TitrationSite, ProtonationState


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


def _site(residue_index):
    return TitrationSite(residue_index=residue_index, residue_name="AS4",
                         protonation_states=[ProtonationState(proton_count=0)], current_state=0)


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

    compound.setCurrentIntegrator(0)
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
    frozen = selectFrozenAtoms(_titratable_topology(), "titratable", titration_sites=[_site(0)])
    assert frozen == {0, 1, 2}


def test_selectFrozenAtoms_titratable_requires_sites():
    with pytest.raises(ValueError):
        selectFrozenAtoms(_titratable_topology(), "titratable")


def test_selectFrozenAtoms_none_is_not_implemented():
    with pytest.raises(NotImplementedError):
        selectFrozenAtoms(_solute_water_topology(), None)


def test_selectFrozenAtoms_unknown_selection_raises():
    with pytest.raises(ValueError):
        selectFrozenAtoms(_solute_water_topology(), "backbone")


def test_selectFrozenAtoms_titratable_missing_residue_index_raises():
    # A titration site pointing at a residue index absent from the topology gets a descriptive
    # ValueError, not a bare KeyError (the sites and the topology must come from the same system).
    with pytest.raises(ValueError, match="residue index"):
        selectFrozenAtoms(_titratable_topology(), "titratable", titration_sites=[_site(999)])


def test_createCpHMDIntegrator_applies_non_default_parameters():
    # The defaults are exercised everywhere else; pin that the non-default knobs actually reach both
    # integrators of the compound (index 0 Langevin MD, index 1 NCMC velocity-Verlet).
    integ = createCpHMDIntegrator(
        langevin_temperature=310.0 * u.kelvin,
        langevin_friction_coefficient=2.0 * u.picosecond**-1,
        langevin_stepsize=1.5 * u.femtosecond,
        langevin_constraint_tolerance=1e-6,
        vv_stepsize=0.5 * u.femtosecond,
        vv_constraint_tolerance=1e-7,
    )
    md = integ.getIntegrator(0)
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
    compound = createCpHMDIntegrator(vv_stepsize=1.0 * u.femtoseconds)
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

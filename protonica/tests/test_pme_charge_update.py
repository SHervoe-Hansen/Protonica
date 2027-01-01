"""
Test that updating charges gives the same PME energy as a new context with those charges.

The NCMC switch and the calibration estimator used to rely on this directly, and their offset-based
successors still assume it of the platform. A change of charges written to the base parameters with
``NonbondedForce.updateParametersInContext`` must give the SAME energy.

Every (de)protonation changes the NET charge of the system. The update must therefore recompute the
reciprocal (k-space) sum, the self-energy (~ sum q^2) and the net-charge (plasma) correction, and
not only the direct-space part. Otherwise the accumulated NCMC work and the charging free energy
would be silently wrong. These tests confirm that the update gives exactly the energy of a new
context, also at interpolated lambda where the net charge is fractional. They run on the Reference
platform, which uses double precision and the exact algorithm.
"""
import numpy as np
import pytest
import openmm as mm
from openmm import unit as u

from protonica.tests._direct_writes import writeInterpolated
from protonica.titration_data import Atom, NonBondedParams

_REF = mm.Platform.getPlatformByName("Reference")
_BOX, _CUT = 2.4, 0.9
_SIGMA, _EPS = 0.30, 0.5
# Neutral filler particles so that the PME reciprocal sum around the site is nontrivial.
_FILLER_Q = [0.6, -0.6, 0.4, -0.4, 0.5, -0.5, 0.3, -0.3]

# Site charges. State 0 sums to -1.0 and state 1 to 0.0, so the switch changes the net charge of the
# system by +1, as a protonation does.
_Q0 = (-0.7, -0.3)
_Q1 = (-0.2, 0.2)


def _positions(n):
    rng = np.random.default_rng(3)
    return rng.uniform(0.3, _BOX - 0.3, size=(n, 3)) * u.nanometer


def _build(site_charge_0, site_charge_1):
    """Return a PME system with two site particles (0, 1) and neutral filler."""
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(_BOX, 0, 0), mm.Vec3(0, _BOX, 0),
                                        mm.Vec3(0, 0, _BOX))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(_CUT)
    nb.setEwaldErrorTolerance(1e-6)
    for q in (site_charge_0, site_charge_1, *_FILLER_Q):
        system.addParticle(12.0)
        nb.addParticle(q, _SIGMA, _EPS)
    system.addForce(nb)
    return system, nb


def _energy(system, positions):
    context = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), _REF)
    context.setPositions(positions)
    return (context.getState(getEnergy=True).getPotentialEnergy()
            .value_in_unit(u.kilojoule_per_mole))


@pytest.mark.parametrize("lam", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_updated_charges_match_a_fresh_pme_context(lam):
    # Interpolated site charges at this lambda, with a fractional net charge for 0 < lam < 1.
    qi = ((1 - lam) * _Q0[0] + lam * _Q1[0], (1 - lam) * _Q0[1] + lam * _Q1[1])
    n_particles = 2 + len(_FILLER_Q)
    positions = _positions(n_particles)

    # FRESH: a context built with the interpolated charges.
    fresh_system, _ = _build(qi[0], qi[1])
    energy_fresh = _energy(fresh_system, positions)

    # UPDATED: build state 0, then write the parameters at lambda with updateParametersInContext.
    updated_system, nonbonded = _build(_Q0[0], _Q0[1])
    context = mm.Context(updated_system, mm.VerletIntegrator(1.0 * u.femtosecond), _REF)
    context.setPositions(positions)
    atomsFrom = [Atom("A", 0, NonBondedParams(_Q0[0], _SIGMA, _EPS)),
                  Atom("B", 1, NonBondedParams(_Q0[1], _SIGMA, _EPS))]
    atomsTo = [Atom("A", 0, NonBondedParams(_Q1[0], _SIGMA, _EPS)),
                Atom("B", 1, NonBondedParams(_Q1[1], _SIGMA, _EPS))]
    writeInterpolated(nonbonded, atomsFrom, atomsTo, lam)
    nonbonded.updateParametersInContext(context)
    energy_updated = (context.getState(getEnergy=True).getPotentialEnergy()
                      .value_in_unit(u.kilojoule_per_mole))

    # The reciprocal, self-energy and net-charge terms must all update, so the energies match
    # exactly.
    assert energy_updated == pytest.approx(energy_fresh, abs=1e-4)


def test_net_charge_change_actually_moves_the_pme_energy():
    # Check that the two states really differ, so that the exact match above is not between two
    # identical numbers. The reciprocal, self and plasma terms make the end points differ.
    positions = _positions(2 + len(_FILLER_Q))
    e0 = _energy(_build(_Q0[0], _Q0[1])[0], positions)
    e1 = _energy(_build(_Q1[0], _Q1[1])[0], positions)
    assert abs(e1 - e0) > 1.0            # kJ/mol, the end points differ clearly

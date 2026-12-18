"""
Guards a correctness the NCMC switch and the calibration estimator used to rely on directly and
their offset-driven successors still assume of the platform: that changing charges via
``LinearPerturbation.apply`` + ``NonbondedForce.updateParametersInContext`` (the pre-offset
delivery, a direct base write) gives the SAME PME energy as a freshly built context with those
charges.

Every (de)protonation changes the system's NET charge, so the reciprocal (k-space) sum, the
self-energy (~ sum q^2), and the net-charge/plasma correction must all be recomputed on the
update -- not just the direct-space part. If they were not, the accumulated NCMC work and the
charging free energy would be silently wrong. These tests confirm the update path reproduces a
fresh context exactly (Reference platform = double precision = exact algorithm), including at
interpolated lambda where the net charge is fractional.
"""
import numpy as np
import pytest
import openmm as mm
from openmm import unit as u

from protonica.ncmc import LinearPerturbation
from protonica.titration_data import Atom, NonBondedParams

_REF = mm.Platform.getPlatformByName("Reference")
_BOX, _CUT = 2.4, 0.9
_SIGMA, _EPS = 0.30, 0.5
# Net-neutral filler particles so the PME reciprocal sum is non-trivial around the site.
_FILLER_Q = [0.6, -0.6, 0.4, -0.4, 0.5, -0.5, 0.3, -0.3]

# Titratable site charges: state 0 sums to -1.0, state 1 sums to 0.0 -> the switch changes
# the system's net charge by +1, exactly as a protonation does.
_Q0 = (-0.7, -0.3)
_Q1 = (-0.2, 0.2)


def _positions(n):
    rng = np.random.default_rng(3)
    return rng.uniform(0.3, _BOX - 0.3, size=(n, 3)) * u.nanometer


def _build(site_charge_0, site_charge_1):
    """A PME system: two site particles (0, 1) plus net-neutral filler."""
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
def test_linear_perturbation_update_matches_fresh_pme_context(lam):
    # Interpolated site charges at this lambda (fractional net charge for 0 < lam < 1).
    qi = ((1 - lam) * _Q0[0] + lam * _Q1[0], (1 - lam) * _Q0[1] + lam * _Q1[1])
    n_particles = 2 + len(_FILLER_Q)
    positions = _positions(n_particles)

    # FRESH: a context built with the interpolated charges baked in.
    fresh_system, _ = _build(qi[0], qi[1])
    energy_fresh = _energy(fresh_system, positions)

    # UPDATED (a direct base write, the pre-offset delivery): build state 0, then
    # LinearPerturbation.apply to lambda + updateParametersInContext.
    updated_system, nonbonded = _build(_Q0[0], _Q0[1])
    context = mm.Context(updated_system, mm.VerletIntegrator(1.0 * u.femtosecond), _REF)
    context.setPositions(positions)
    atoms_from = [Atom("A", 0, NonBondedParams(_Q0[0], _SIGMA, _EPS)),
                  Atom("B", 1, NonBondedParams(_Q0[1], _SIGMA, _EPS))]
    atoms_to = [Atom("A", 0, NonBondedParams(_Q1[0], _SIGMA, _EPS)),
                Atom("B", 1, NonBondedParams(_Q1[1], _SIGMA, _EPS))]
    LinearPerturbation().apply(nonbonded, atoms_from, atoms_to, lam)
    nonbonded.updateParametersInContext(context)
    energy_updated = (context.getState(getEnergy=True).getPotentialEnergy()
                      .value_in_unit(u.kilojoule_per_mole))

    # The reciprocal / self-energy / net-charge terms must all update -> exact match.
    assert energy_updated == pytest.approx(energy_fresh, abs=1e-4)


def test_net_charge_change_actually_moves_the_pme_energy():
    # Sanity that the states genuinely differ (so the exact match above is a real check, not
    # two identical numbers): the reciprocal/self/plasma terms make the endpoints differ.
    positions = _positions(2 + len(_FILLER_Q))
    e0 = _energy(_build(_Q0[0], _Q0[1])[0], positions)
    e1 = _energy(_build(_Q1[0], _Q1[1])[0], positions)
    assert abs(e1 - e0) > 1.0            # kJ/mol -- endpoints are meaningfully different

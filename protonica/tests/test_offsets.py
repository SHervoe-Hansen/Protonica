"""
Tests for protonica.offsets.ProtonationLambdas -- the parameter-offset encoding that drives
protonation switching through NonbondedForce global parameters.

The core property under test is that the offsets reproduce every protonation state's energy
exactly: setting a site's globals to a simplex vertex gives that state's parameters, and
interpolating along an edge gives the linear blend, matching a freshly built context with those
parameters baked in (Reference platform = double precision = exact). Coverage:

- particle offsets reproduce each state's energy, under both NoCutoff and PME (net-charge change),
- edge interpolation matches the linear blend (endpoints exact, interior linear),
- a multi-state site cross-fades two globals for a non-reference -> non-reference switch,
- a 1-4 exception that is a pure exclusion in the reference state is kept non-excluded by its
  offset, so it can still be switched on (the offset's presence is what keeps the Context's frozen
  exception partition invariant, no separate seeding required),
- vertex / naming bookkeeping,
- the one PME term offsets do NOT update -- the LJ long-range dispersion correction -- which is
  moot for Protonica because protonation changes only charge, never sigma/epsilon,
- and, end to end, a CpHSimulation drives switches entirely through the offsets: the controller
  writes states via global parameters (never updateParametersInContext), each discrete state's
  energy matches a freshly built context, an NCMC switch's work telescopes to Delta U, and
  the titration sweeps run.
"""
import copy
import math

import numpy as np
import pytest
import openmm as mm
import openmm.app as app
from openmm import unit as u

from protonica.offsets import ProtonationLambdas
from protonica.titration_data import (
    Atom, NonBondedParams, ExceptionParams, ProtonationState, TitrationSite,
)
from protonica.integrator import createCpHMDIntegrator
from protonica.cphsimulation import CpHSimulation
from protonica.ncmc import NCMCDriver, NCMCMove, PropagationKernel, NCMCEngine
from protonica.moves import Proposal, MoveSet
from protonica.referenceenergies import ReferenceEnergies
from protonica.tests._one_water import bundledEnergies

_REF = mm.Platform.getPlatformByName("Reference")
_SIGMA, _EPS = 0.30, 0.5
# Net-neutral filler so the PME reciprocal sum around the site is non-trivial.
_FILLER_Q = [0.6, -0.6, 0.4, -0.4]

# A two-atom site with three states. Protonation in Protonica's model changes ONLY charge, never
# LJ (verified across all six titratable residues), so these states hold sigma/epsilon fixed and
# vary only charge -- which is exactly what makes the offset path exact under PME (the sole
# untracked term, the LJ dispersion correction, is then identical across states and cancels; see
# test_offsets_do_not_track_lj_dispersion_correction). State 0 is the reference; states 1 and 2 are
# charge-swapped partners (a stand-in for two protonated microstates / tautomers) so the
# non-reference pair switch in test_nonreference_pair_crossfade is a genuine two-global cross-fade.
_SITE_STATES = [
    [(-0.50, _SIGMA, _EPS), (-0.50, _SIGMA, _EPS)],   # state 0 (reference), net -1.0
    [(0.10, _SIGMA, _EPS), (0.30, _SIGMA, _EPS)],     # state 1, net +0.4
    [(0.30, _SIGMA, _EPS), (0.10, _SIGMA, _EPS)],     # state 2, net +0.4 (charge-swapped)
]

SCEE = 1.0 / 1.2   # AMBER coulomb 1-4 scale
SCNB = 1.0 / 2.0   # AMBER LJ 1-4 scale


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _positions(n):
    """A simple non-overlapping cubic lattice (0.5 nm spacing) of n points, as a Quantity."""
    side = int(math.ceil(n ** (1.0 / 3.0)))
    pts = []
    for i in range(n):
        x, y, z = i % side, (i // side) % side, i // (side * side)
        pts.append((0.5 * x + 0.3, 0.5 * y + 0.3, 0.5 * z + 0.3))
    return np.array(pts) * u.nanometer


def _make_system(site_params, filler_q=_FILLER_Q, pme=False, box=2.5, cutoff=0.9,
                 dispersion_correction=True):
    """A system whose first particles carry ``site_params`` (list of (q, sigma, eps)), then filler."""
    system = mm.System()
    nb = mm.NonbondedForce()
    if pme:
        system.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0),
                                            mm.Vec3(0, 0, box))
        nb.setNonbondedMethod(mm.NonbondedForce.PME)
        nb.setCutoffDistance(cutoff)
        nb.setEwaldErrorTolerance(1e-6)
        nb.setUseDispersionCorrection(dispersion_correction)
    for q, sigma, eps in site_params:
        system.addParticle(12.0)
        nb.addParticle(q, sigma, eps)
    for q in filler_q:
        system.addParticle(12.0)
        nb.addParticle(q, _SIGMA, _EPS)
    system.addForce(nb)
    return system, nb


def _site(states=_SITE_STATES, currentState=0):
    """A TitrationSite over the given per-state (q, sigma, eps) tuples; atoms at indices 0..k-1."""
    protonationStates = []
    for state in states:
        atoms = [Atom(f"X{i}", i, NonBondedParams(q, sigma, eps))
                 for i, (q, sigma, eps) in enumerate(state)]
        protonationStates.append(ProtonationState(atoms=atoms, protonCount=0))
    return TitrationSite(residueIndex=0, residueName="LIG",
                         protonationStates=protonationStates, currentState=currentState)


def _energy(system, positions):
    context = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), _REF)
    context.setPositions(positions)
    return (context.getState(getEnergy=True).getPotentialEnergy()
            .value_in_unit(u.kilojoule_per_mole))


def _offset_context(site, pme=False):
    """A registered offset context: system base-built in state 0, offsets added, Context created."""
    system, nb = _make_system(_SITE_STATES[0], pme=pme)
    lambdas = ProtonationLambdas([site])
    lambdas.register(nb)                     # sets base := reference (state 0), adds globals/offsets
    context = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), _REF)
    return context, lambdas


def _blend(a, b, lam):
    return [tuple((1.0 - lam) * x + lam * y for x, y in zip(pa, pb)) for pa, pb in zip(a, b)]


# ---------------------------------------------------------------------------
# Particle offsets reproduce each state's energy
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pme", [False, True])
@pytest.mark.parametrize("stateIndex", [0, 1, 2])
def test_offsets_reproduce_each_state_energy(pme, stateIndex):
    n = len(_SITE_STATES[0]) + len(_FILLER_Q)
    positions = _positions(n)

    fresh_system, _ = _make_system(_SITE_STATES[stateIndex], pme=pme)
    energy_fresh = _energy(fresh_system, positions)

    context, lambdas = _offset_context(_site(), pme=pme)
    context.setPositions(positions)
    lambdas.setState(context, 0, stateIndex)
    energy_offset = (context.getState(getEnergy=True).getPotentialEnergy()
                     .value_in_unit(u.kilojoule_per_mole))

    assert energy_offset == pytest.approx(energy_fresh, abs=1e-4)


def test_states_have_distinct_energies():
    # Guards that the parity checks above compare genuinely different states, not coincidences.
    positions = _positions(len(_SITE_STATES[0]) + len(_FILLER_Q))
    e = [_energy(_make_system(_SITE_STATES[s])[0], positions) for s in range(3)]
    assert abs(e[0] - e[1]) > 1e-3
    assert abs(e[0] - e[2]) > 1e-3
    assert abs(e[1] - e[2]) > 1e-3


# ---------------------------------------------------------------------------
# Edge interpolation matches the linear blend
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lam", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_interpolation_matches_linear_blend(lam):
    # Reference -> non-reference edge (single lambda ramps).
    n = len(_SITE_STATES[0]) + len(_FILLER_Q)
    positions = _positions(n)

    fresh_system, _ = _make_system(_blend(_SITE_STATES[0], _SITE_STATES[1], lam))
    energy_fresh = _energy(fresh_system, positions)

    context, lambdas = _offset_context(_site())
    context.setPositions(positions)
    for name, value in lambdas.interpolated(0, 0, 1, lam).items():
        context.setParameter(name, value)
    energy_offset = (context.getState(getEnergy=True).getPotentialEnergy()
                     .value_in_unit(u.kilojoule_per_mole))

    assert energy_offset == pytest.approx(energy_fresh, abs=1e-4)


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_nonreference_pair_crossfade(lam):
    # State 1 -> state 2, both non-reference: lambda_1 ramps 1->0 while lambda_2 ramps 0->1.
    n = len(_SITE_STATES[0]) + len(_FILLER_Q)
    positions = _positions(n)

    fresh_system, _ = _make_system(_blend(_SITE_STATES[1], _SITE_STATES[2], lam))
    energy_fresh = _energy(fresh_system, positions)

    context, lambdas = _offset_context(_site())
    context.setPositions(positions)
    for name, value in lambdas.interpolated(0, 1, 2, lam).items():
        context.setParameter(name, value)
    energy_offset = (context.getState(getEnergy=True).getPotentialEnergy()
                     .value_in_unit(u.kilojoule_per_mole))

    assert energy_offset == pytest.approx(energy_fresh, abs=1e-4)


# ---------------------------------------------------------------------------
# The one term offsets do not track: the LJ long-range dispersion correction
# ---------------------------------------------------------------------------

# LJ-varying states (epsilon changes across states). This is NOT how Protonica's shipped model
# behaves -- protonation changes only charge -- but the machinery supports per-state LJ, so this
# documents the single PME term parameter offsets do not update: the long-range dispersion
# correction (computed once from the base parameters, not re-derived from the offset-adjusted ones).
_LJ_STATES = [
    [(-0.5, _SIGMA, 0.0), (-0.5, _SIGMA, 0.0)],   # reference: epsilon 0
    [(0.1, _SIGMA, 0.4), (0.3, _SIGMA, 0.5)],     # target: epsilon nonzero
]


def test_offsets_do_not_track_lj_dispersion_correction():
    positions = _positions(len(_LJ_STATES[0]) + len(_FILLER_Q))
    site = _site(_LJ_STATES)

    def offset_energy(dispersion):
        system, nb = _make_system(_LJ_STATES[0], pme=True, dispersion_correction=dispersion)
        lambdas = ProtonationLambdas([site])
        lambdas.register(nb)
        context = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), _REF)
        context.setPositions(positions)
        lambdas.setState(context, 0, 1)
        return (context.getState(getEnergy=True).getPotentialEnergy()
                .value_in_unit(u.kilojoule_per_mole))

    def fresh_energy(dispersion):
        system, _ = _make_system(_LJ_STATES[1], pme=True, dispersion_correction=dispersion)
        return _energy(system, positions)

    # Dispersion correction OFF: the sigma/epsilon offsets reproduce the state exactly, so the LJ
    # offset math itself is correct.
    assert offset_energy(False) == pytest.approx(fresh_energy(False), abs=1e-4)
    # Dispersion correction ON (the default) with LJ changing across states: the offset energy is
    # off by the stale dispersion term offsets never recompute. It is small and, crucially, a
    # state-independent constant that cancels in every energy DIFFERENCE (work, acceptance), so it
    # is harmless even here. Protonica's model never changes LJ, so it does not arise at all; a
    # future LJ-dependent model would call setUseDispersionCorrection(False) on this path.
    assert offset_energy(True) != pytest.approx(fresh_energy(True), abs=1e-4)


# ---------------------------------------------------------------------------
# vertex / naming bookkeeping
# ---------------------------------------------------------------------------

def test_vertex_and_names():
    lambdas = ProtonationLambdas([_site()])            # 3 states, reference = state 0
    names = lambdas.names()
    assert len(names) == 2 and len(set(names)) == 2    # one global per non-reference state, unique

    reference = lambdas.vertex(0, 0)
    assert len(reference) == 2 and set(reference.values()) == {0.0}

    non_reference = lambdas.vertex(0, 1)
    assert non_reference[lambdas.globalName(0, 1)] == 1.0
    assert non_reference[lambdas.globalName(0, 2)] == 0.0

    with pytest.raises(KeyError):                       # reference state has no global name
        lambdas.globalName(0, 0)
    with pytest.raises(IndexError):                     # out-of-range state
        lambdas.vertex(0, 9)


def test_decode_reads_a_state_from_its_exact_vertex_only():
    lambdas = ProtonationLambdas([_site()])            # 3 states, reference = state 0
    for state in range(3):
        assert lambdas.decode(lambdas.vertex(0, state)) == [state]
    first, second = lambdas.names()
    for between in ({first: 0.5, second: 0.0},         # part way along an edge
                    {first: 1.0, second: 1.0},         # on no state's vertex
                    {first: 1.0 - 1e-12, second: 0.0},  # near one is not on one
                    {first: 0.0, second: 1e-300}):
        assert lambdas.decode(between) == [None]
    # Values of other parameters are not looked at; a site's own may not be missing.
    assert lambdas.decode({**lambdas.vertex(0, 2), "AndersenTemperature": 300.0}) == [2]
    with pytest.raises(KeyError):
        lambdas.decode({first: 1.0})


def test_identity_tells_sites_of_the_same_shape_apart():
    def acid(residueIndex, first):
        states = [ProtonationState(atoms=[Atom("O", first, NonBondedParams(q, _SIGMA, _EPS)),
                                          Atom("H", first + 1, NonBondedParams(h, _SIGMA, _EPS))],
                                   protonCount=n)
                  for n, (q, h) in enumerate(((-0.8, 0.0), (-0.5, 0.4)))]
        return TitrationSite(residueIndex=residueIndex, residueName="AS4",
                             protonationStates=states, currentState=0)

    def identity(*sites):
        return ProtonationLambdas(list(sites)).identity()

    reference = identity(acid(0, 0), acid(1, 2))
    assert ProtonationLambdas([acid(0, 0), acid(1, 2)]).names() == \
        ProtonationLambdas([acid(1, 2), acid(0, 0)]).names()         # which is why names do not do
    assert identity(acid(0, 0), acid(1, 2)) == reference             # the same sites, built again
    assert identity(acid(np.int64(0), np.int32(0)), acid(1, 2)) == reference   # whatever the int type
    assert identity(acid(1, 2), acid(0, 0)) != reference             # the other order
    assert identity(acid(0, 0), acid(2, 4)) != reference             # another residue
    assert identity(acid(0, 0), acid(1, 4)) != reference             # other atoms
    assert identity(acid(0, 0)) != reference                         # fewer sites
    # The current state is not part of it, and the number is an integer a double holds exactly.
    moved = [acid(0, 0), acid(1, 2)]
    moved[0].currentState = 1
    assert ProtonationLambdas(moved).identity() == reference
    assert reference == int(reference) and 0 <= reference < 2 ** 48


def test_identity_tells_the_states_of_a_site_apart_and_not_their_charges():
    def histidine(order=(0, 1, 2), charges=(0.4, -0.2), reverse_atoms=False):
        """Doubly protonated, and the two tautomers: HD1 or HE2 is the proton that is not there."""
        q, n = charges
        states = [
            [("NE2", 0, n), ("HD1", 1, q), ("HE2", 2, q)],
            [("NE2", 0, n - 0.3), ("HD1", 1, q), ("HE2", 2, 0.0)],
            [("NE2", 0, n - 0.4), ("HD1", 1, 0.0), ("HE2", 2, q)],
        ]
        counts = [2, 1, 1]
        return TitrationSite(residueIndex=4, residueName="HIP", currentState=0, protonationStates=[
            ProtonationState(atoms=[Atom(name, index, NonBondedParams(charge, _SIGMA, _EPS))
                                    for name, index, charge in (reversed(states[k]) if reverse_atoms
                                                                else states[k])],
                             protonCount=counts[k]) for k in order])

    def identity(site):
        return ProtonationLambdas([site]).identity()

    reference = identity(histidine())
    # The two tautomers listed the other way round have the same names, counts and atoms; a file
    # saved in state 1 would be continued in the other tautomer.
    assert identity(histidine(order=(0, 2, 1))) != reference
    # The same site from a force field whose charges were refitted, or whose file lists the atoms
    # in another order, is the same site.
    assert identity(histidine(charges=(0.41, -0.22))) == reference
    assert identity(histidine(reverse_atoms=True)) == reference


def test_register_is_single_use():
    _, nb = _make_system(_SITE_STATES[0])
    lambdas = ProtonationLambdas([_site()])
    lambdas.register(nb)
    with pytest.raises(RuntimeError):
        lambdas.register(nb)


def test_register_rejects_a_force_that_already_carries_the_globals():
    # OpenMM accepts duplicate global-parameter names silently, so registering a SECOND map on an
    # already-registered force (what sharing one System across two CpHSimulation builds does) would
    # leave it quietly carrying two copies of every global and offset. Refuse instead, and leave
    # the force untouched by the rejected call.
    _, nb = _make_system(_SITE_STATES[0])
    ProtonationLambdas([_site()]).register(nb)
    n_globals = nb.getNumGlobalParameters()
    n_offsets = nb.getNumParticleParameterOffsets()

    with pytest.raises(ValueError, match="already defines"):
        ProtonationLambdas([_site()]).register(nb)          # a different map, the same force

    assert nb.getNumGlobalParameters() == n_globals
    assert nb.getNumParticleParameterOffsets() == n_offsets


def test_sharing_one_system_across_two_simulations_is_refused():
    # The user-facing form of the same mistake. A copy is no way around it: the sites are written into the
    # forces. It is said before anything else is looked at or changed.
    system, _ = _make_system(_SITE_STATES[0])
    CpHSimulation(None, system, createCpHMDIntegrator(), [_site()], platform=_REF,
                  referenceEnergies=ReferenceEnergies())
    byHand, nb = _make_system(_SITE_STATES[0])
    ProtonationLambdas([_site()]).register(nb)
    without, _ = _make_system(_SITE_STATES[0])                  # one of a simulation that titrates nothing
    with pytest.warns(UserWarning, match="no titration site"):
        CpHSimulation(None, without, createCpHMDIntegrator(), [], platform=_REF, referenceEnergies=ReferenceEnergies())
    for used in (system, copy.deepcopy(system), byHand, without):
        with pytest.raises(ValueError, match=r"made for another simulation.*call createSystem\(\) again"):
            CpHSimulation(None, used, createCpHMDIntegrator(), [_site()], platform=_REF,
                          referenceEnergies=ReferenceEnergies())


# ---------------------------------------------------------------------------
# Exception offsets keep a pure-exclusion reference exception switchable
# ---------------------------------------------------------------------------

def _chain(qA, cp14, eps14):
    """4-atom chain A-B-C-D with 1-2/1-3 exclusions and a scaled A-D 1-4; returns (system, nb, k)."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for q in (qA, -0.4, 0.3, 0.2):
        system.addParticle(12.0)
        nb.addParticle(q, _SIGMA, 0.5)
    for i, j in [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]:
        nb.addException(i, j, 0.0, _SIGMA, 0.0)
    k = nb.addException(0, 3, cp14, _SIGMA, eps14)
    system.addForce(nb)
    return system, nb, k


def test_exception_offset_promotes_and_reproduces_state():
    positions = _positions(4)
    cp1 = SCEE * 0.5 * 0.2
    eps1 = SCNB * math.sqrt(0.5 * 0.5)

    # Fresh state 1: the A-D 1-4 baked ON.
    fresh_system, _, _ = _chain(0.5, cp1, eps1)
    energy_fresh = _energy(fresh_system, positions)

    # Offset build: the reference state (0) has the A-D exception as a pure (0, 0) exclusion, with
    # NO epsilon floor -- so only its offset can keep it non-excluded across the frozen partition.
    system, nb, k = _chain(0.0, 0.0, 0.0)

    def _atom_a(charge):
        return Atom("A", 0, NonBondedParams(charge, _SIGMA, 0.5))

    state0 = ProtonationState(atoms=[_atom_a(0.0)],
                              exceptions=[ExceptionParams(k, 0, 3, 0.0, _SIGMA, 0.0)],
                              protonCount=0)
    state1 = ProtonationState(atoms=[_atom_a(0.5)],
                              exceptions=[ExceptionParams(k, 0, 3, cp1, _SIGMA, eps1)],
                              protonCount=1)
    site = TitrationSite(residueIndex=0, residueName="LIG",
                         protonationStates=[state0, state1], currentState=0)
    lambdas = ProtonationLambdas([site])
    lambdas.register(nb)

    context = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), _REF)  # partition frozen
    context.setPositions(positions)
    lambdas.setState(context, 0, 1)          # switch the (0, 0)-in-reference exception ON
    energy_offset = (context.getState(getEnergy=True).getPotentialEnergy()
                     .value_in_unit(u.kilojoule_per_mole))

    assert energy_offset == pytest.approx(energy_fresh, abs=1e-4)


# ---------------------------------------------------------------------------
# CpHSimulation build wiring
# ---------------------------------------------------------------------------

def _chain_topology():
    # The site's residue holds the atom that its states name, A, and the chain goes on in the next
    # residue: the states of a site name every atom of its residue.
    top = app.Topology()
    chain = top.addChain()
    site, rest = top.addResidue("LIG", chain), top.addResidue("REST", chain)
    atoms = [top.addAtom(name, app.element.carbon, site if name == "A" else rest) for name in ("A", "B", "C", "D")]
    for i in range(3):
        top.addBond(atoms[i], atoms[i + 1])
    return top


def _chain_system_for_sim():
    # Build state = protonated A (q=0.5) so the A-D 1-4 is well-conditioned and
    # bindNonbondedExceptions can recover the 1-4 scales.
    return _chain(0.5, SCEE * 0.5 * 0.2, SCNB * math.sqrt(0.5 * 0.5))[:2]


def _chain_site_2state(currentState):
    def _atom_a(charge):
        return Atom("A", 0, NonBondedParams(charge, _SIGMA, 0.5))
    state0 = ProtonationState(atoms=[_atom_a(0.0)], protonCount=0)
    state1 = ProtonationState(atoms=[_atom_a(0.5)], protonCount=1)
    return TitrationSite(residueIndex=0, residueName="LIG",
                         protonationStates=[state0, state1], currentState=currentState)


_CHAIN_POS = np.array([(0.0, 0, 0), (0.15, 0, 0), (0.30, 0, 0), (0.45, 0, 0)]) * u.nanometer


def _fresh_chain_energy(stateIndex):
    """Energy of the chain freshly built in ``stateIndex`` (atom A's charge and its A-D 1-4)."""
    charge_a = 0.0 if stateIndex == 0 else 0.5
    system = mm.System()
    nb = mm.NonbondedForce()
    for q in (charge_a, -0.4, 0.3, 0.2):
        system.addParticle(12.0)
        nb.addParticle(q, _SIGMA, 0.5)
    for i, j in [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]:
        nb.addException(i, j, 0.0, _SIGMA, 0.0)
    nb.addException(0, 3, SCEE * charge_a * 0.2, _SIGMA, SCNB * math.sqrt(0.5 * 0.5))
    system.addForce(nb)
    return _energy(system, _CHAIN_POS)


def _chain_sim(currentState=0, **kwargs):
    """An offsets-only CpHSimulation on the chain, positioned at _CHAIN_POS."""
    system, _ = _chain_system_for_sim()
    kwargs.setdefault("referenceEnergies", ReferenceEnergies())
    sim = CpHSimulation(_chain_topology(), system, createCpHMDIntegrator(),
                        [_chain_site_2state(currentState)], platform=_REF, **kwargs)
    sim.context.setPositions(_CHAIN_POS)
    return sim


def _energy_of(sim):
    return (sim.context.getState(getEnergy=True).getPotentialEnergy()
            .value_in_unit(u.kilojoule_per_mole))


@pytest.mark.parametrize("currentState", [0, 1])
def test_cphsimulation_build_puts_current_state_into_context(currentState):
    # Built offsets-only, the Context energy at construction matches a fresh system baked in the
    # site's current state: the registered globals encode currentState (the base params are the
    # reference state), so the effective parameters are the current state's.
    sim = _chain_sim(currentState)
    assert _energy_of(sim) == pytest.approx(_fresh_chain_energy(currentState), abs=1e-4)


def _live_sim(pH):
    """A tiny real CpHSimulation (one AS4 site + a water) so the acceptance criterion has a pKa."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(3):                                    # 2 solute atoms + 1 water atom
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)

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
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.8, 0.3, 0.5)),
                                    Atom("HD11", 1, NonBondedParams(0.0, 0.3, 0.5))], protonCount=0),
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.5, 0.3, 0.5)),
                                    Atom("HD11", 1, NonBondedParams(0.4, 0.3, 0.5))], protonCount=1),
        ],
    )
    sim = CpHSimulation(
        top, system, createCpHMDIntegrator(), [site], platform=_REF,
        moveSet=MoveSet(pairProbability=0.0),
        engine=NCMCEngine(perturbationSteps=4, propagationSteps=0),
        referenceEnergies=bundledEnergies())
    sim.pH = pH
    sim.context.setPositions(
        [mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 7)
    return sim


def test_titration_sweeps_run_end_to_end():
    # The full constant-pH move (switch + acceptance + apply/reject) runs end to end on the
    # parameter-offset path.
    sim = _live_sim(pH=7.0)
    for _ in range(3):
        sim.titrate()
    vec = sim.protonation.getStateVector()
    assert vec == sim.protonation.getContextStateVector()       # bookkeeping and Context agree
    assert vec[0] in (0, 1)


# ---------------------------------------------------------------------------
# ProtonationController drives the offsets: discrete writes put the right state into the Context
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("target", [0, 1])
def test_controller_setState_puts_state_into_context(target):
    sim = _chain_sim(currentState=0)
    sim.protonation.setState(0, target)
    assert _energy_of(sim) == pytest.approx(_fresh_chain_energy(target), abs=1e-4)
    assert sim.protonation.getState(0) == target          # bookkeeping advances


def test_controller_setStateVector_reverts_state():
    sim = _chain_sim(currentState=1)
    sim.protonation.setStateVector([0])                   # authoritative revert to state 0
    assert _energy_of(sim) == pytest.approx(_fresh_chain_energy(0), abs=1e-4)
    assert sim.protonation.getState(0) == 0


def test_controller_pushCurrentState_asserts_current_state():
    sim = _chain_sim(currentState=1)
    sim.protonation.pushCurrentState()
    assert _energy_of(sim) == pytest.approx(_fresh_chain_energy(1), abs=1e-4)


def test_controller_never_calls_updateParametersInContext():
    # The offset path drives Context.setParameter only; it must never touch the NonbondedForce.
    sim = _chain_sim(currentState=0)

    class _Guard:
        """Forwards to the real force but trips if updateParametersInContext is ever called."""
        def __init__(self, real):
            object.__setattr__(self, "_real", real)

        def __getattr__(self, name):
            if name == "updateParametersInContext":
                raise AssertionError("the offset path must not call updateParametersInContext")
            return getattr(object.__getattribute__(self, "_real"), name)

    sim.protonation.nonbondedForce = _Guard(sim.nonbondedForce)
    sim.protonation.setState(0, 1)                        # a switch
    sim.protonation.setStateVector([0])                   # an authoritative revert
    sim.protonation.pushCurrentState()                    # a re-assert
    assert sim.protonation.getState(0) == 0               # ended where setStateVector left it


# ---------------------------------------------------------------------------
# NCMC switch on the offsets: protocol work telescopes to U(final) - U(initial)
# ---------------------------------------------------------------------------

def test_ncmc_switch_work_telescopes_to_delta_U():
    # With no propagation the accumulated NCMC work telescopes to U(final) - U(initial) at fixed
    # coordinates -- the identity the acceptance criterion consumes -- here on the offset path. The
    # two state energies are read from the same sim by selecting each vertex.
    sim = _chain_sim(currentState=0, engine=NCMCEngine(perturbationSteps=8, propagationSteps=0))
    sim._lambdas.setStateVector(sim.context, [0])
    e0 = _energy_of(sim)
    sim._lambdas.setStateVector(sim.context, [1])
    e1 = _energy_of(sim)
    sim._lambdas.setStateVector(sim.context, [0])        # restore the initial state
    work, _ = sim.titration.ncmcMove.run(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx(e1 - e0, abs=1e-4)


# ---------------------------------------------------------------------------
# Several sites at once: independent globals and a simultaneous multi-site switch
#
# Every check above drives a single site. A real protein carries many, each owning its own globals,
# and a proton-transfer move walks two sites' edges at the same time. These pin that the sites stay
# independent and that a simultaneous switch is still exact.
# ---------------------------------------------------------------------------

# Three one-atom sites. Site 1 has THREE states, so it owns two globals and can perform a
# non-reference -> non-reference cross-fade; sites 0 and 2 have two states each. Every charge is
# distinct, so each combination of states has its own energy.
_MULTI = [
    [-0.50, 0.30],              # site 0: states 0 (reference), 1
    [-0.40, 0.20, 0.50],        # site 1: states 0 (reference), 1, 2
    [-0.30, 0.45],              # site 2: states 0 (reference), 1
]
_MULTI_N = len(_MULTI) + len(_FILLER_Q)


def _multisite_sites(current=(0, 0, 0)):
    sites = []
    for index, charges in enumerate(_MULTI):
        states = [ProtonationState(atoms=[Atom(f"S{index}", index, NonBondedParams(q, _SIGMA, _EPS))],
                                   protonCount=0)
                  for q in charges]
        sites.append(TitrationSite(residueIndex=index, residueName="LIG",
                                   protonationStates=states, currentState=current[index]))
    return sites


def _multisite_system(stateVector):
    """The three sites' atoms baked into ``stateVector``, followed by the usual filler charges."""
    return _make_system([(_MULTI[i][s], _SIGMA, _EPS) for i, s in enumerate(stateVector)])


def _multisite_context(current=(0, 0, 0), numSegments=8):
    """An offset-registered context over the three sites, plus an NCMCMove that drives them."""
    system, nb = _multisite_system([0, 0, 0])          # register() overwrites the base anyway
    lambdas = ProtonationLambdas(_multisite_sites(current))
    lambdas.register(nb)
    integrator = createCpHMDIntegrator()
    context = mm.Context(system, integrator, _REF)
    context.setPositions(_positions(_MULTI_N))
    lambdas.setStateVector(context, list(current))
    move = NCMCMove(context, integrator, lambdas,
                    driver=NCMCDriver(numSegments=numSegments,
                                      propagationKernel=PropagationKernel(stepsPerSegment=0)))
    return context, lambdas, move


def _context_energy(context):
    return (context.getState(getEnergy=True).getPotentialEnergy()
            .value_in_unit(u.kilojoule_per_mole))


@pytest.mark.parametrize("stateVector", [(0, 0, 0), (1, 2, 1), (0, 1, 1), (1, 0, 0)])
def test_multisite_state_vector_reproduces_energy(stateVector):
    # Each site's globals select its own state and nothing else: every combination reproduces the
    # energy of a system built with those states baked in.
    fresh = _energy(_multisite_system(stateVector)[0], _positions(_MULTI_N))
    context, lambdas, _ = _multisite_context()
    lambdas.setStateVector(context, list(stateVector))
    assert _context_energy(context) == pytest.approx(fresh, abs=1e-4)


def test_multisite_simultaneous_switch_work_telescopes_and_leaves_others():
    # A two-site switch, as a proton transfer performs: site 0 walks its reference -> non-reference
    # edge while site 1 cross-fades non-reference -> non-reference, both within one switch. The work
    # must still telescope to Delta U, and the site that was not proposed must not move.
    context, lambdas, move = _multisite_context(current=(0, 1, 1))

    lambdas.setStateVector(context, [0, 1, 1])
    u_old = _context_energy(context)
    lambdas.setStateVector(context, [1, 2, 1])
    u_new = _context_energy(context)
    lambdas.setStateVector(context, [0, 1, 1])            # back to the pre-switch state

    work, _ = move.run(Proposal(sites=[0, 1], oldStates=[0, 1], newStates=[1, 2]))

    assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx(u_new - u_old, abs=1e-4)
    # The switch ended on the target vertex, and untouched site 2 still selects its state 1.
    assert _context_energy(context) == pytest.approx(u_new, abs=1e-4)
    assert context.getParameter(lambdas.globalName(2, 1)) == pytest.approx(1.0)

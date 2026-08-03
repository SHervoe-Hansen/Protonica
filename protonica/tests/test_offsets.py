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
  offset, so it can be switched on (this is why seedExceptionPartition becomes unnecessary),
- vertex / naming bookkeeping,
- the one PME term offsets do NOT update -- the LJ long-range dispersion correction -- which is
  moot for Protonica because protonation changes only charge, never sigma/epsilon,
- and, end to end, a CpHSimulation built with use_parameter_offsets=True has the same energy as
  one built the direct-write way, while runCpHMD is guarded until the sampling path is wired.
"""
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
from protonica.ncmc import NCMCDriver, PropagationKernel
from protonica.moves import Proposal, Scheduler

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


def _site(states=_SITE_STATES, current_state=0):
    """A TitrationSite over the given per-state (q, sigma, eps) tuples; atoms at indices 0..k-1."""
    protonation_states = []
    for state in states:
        atoms = [Atom(f"X{i}", i, NonBondedParams(q, sigma, eps))
                 for i, (q, sigma, eps) in enumerate(state)]
        protonation_states.append(ProtonationState(atoms=atoms, proton_count=0))
    return TitrationSite(residue_index=0, residue_name="LIG",
                         protonation_states=protonation_states, current_state=current_state)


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
@pytest.mark.parametrize("state_index", [0, 1, 2])
def test_offsets_reproduce_each_state_energy(pme, state_index):
    n = len(_SITE_STATES[0]) + len(_FILLER_Q)
    positions = _positions(n)

    fresh_system, _ = _make_system(_SITE_STATES[state_index], pme=pme)
    energy_fresh = _energy(fresh_system, positions)

    context, lambdas = _offset_context(_site(), pme=pme)
    context.setPositions(positions)
    lambdas.set_state(context, 0, state_index)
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
        lambdas.set_state(context, 0, 1)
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
    assert non_reference[lambdas.global_name(0, 1)] == 1.0
    assert non_reference[lambdas.global_name(0, 2)] == 0.0

    with pytest.raises(KeyError):                       # reference state has no global name
        lambdas.global_name(0, 0)
    with pytest.raises(IndexError):                     # out-of-range state
        lambdas.vertex(0, 9)


def test_register_is_single_use():
    _, nb = _make_system(_SITE_STATES[0])
    lambdas = ProtonationLambdas([_site()])
    lambdas.register(nb)
    with pytest.raises(RuntimeError):
        lambdas.register(nb)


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
                              proton_count=0)
    state1 = ProtonationState(atoms=[_atom_a(0.5)],
                              exceptions=[ExceptionParams(k, 0, 3, cp1, _SIGMA, eps1)],
                              proton_count=1)
    site = TitrationSite(residue_index=0, residue_name="LIG",
                         protonation_states=[state0, state1], current_state=0)
    lambdas = ProtonationLambdas([site])
    lambdas.register(nb)

    context = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), _REF)  # partition frozen
    context.setPositions(positions)
    lambdas.set_state(context, 0, 1)          # switch the (0, 0)-in-reference exception ON
    energy_offset = (context.getState(getEnergy=True).getPotentialEnergy()
                     .value_in_unit(u.kilojoule_per_mole))

    assert energy_offset == pytest.approx(energy_fresh, abs=1e-4)


# ---------------------------------------------------------------------------
# CpHSimulation build wiring
# ---------------------------------------------------------------------------

def _chain_topology():
    top = app.Topology()
    chain = top.addChain()
    residue = top.addResidue("LIG", chain)
    atoms = [top.addAtom(name, app.element.carbon, residue) for name in ("A", "B", "C", "D")]
    for i in range(3):
        top.addBond(atoms[i], atoms[i + 1])
    return top


def _chain_system_for_sim():
    # Build state = protonated A (q=0.5) so the A-D 1-4 is well-conditioned and
    # bindNonbondedExceptions can recover the 1-4 scales.
    return _chain(0.5, SCEE * 0.5 * 0.2, SCNB * math.sqrt(0.5 * 0.5))[:2]


def _chain_site_2state(current_state):
    def _atom_a(charge):
        return Atom("A", 0, NonBondedParams(charge, _SIGMA, 0.5))
    state0 = ProtonationState(atoms=[_atom_a(0.0)], proton_count=0)
    state1 = ProtonationState(atoms=[_atom_a(0.5)], proton_count=1)
    return TitrationSite(residue_index=0, residue_name="LIG",
                         protonation_states=[state0, state1], current_state=current_state)


_CHAIN_POS = np.array([(0.0, 0, 0), (0.15, 0, 0), (0.30, 0, 0), (0.45, 0, 0)]) * u.nanometer


@pytest.mark.parametrize("current_state", [0, 1])
def test_cphsimulation_offset_build_matches_direct_write(current_state):
    energies = {}
    for use_offsets in (False, True):
        system, _ = _chain_system_for_sim()
        topology = _chain_topology()
        site = _chain_site_2state(current_state)
        sim = CpHSimulation(topology, system, createCpHMDIntegrator(), [site],
                            platform=_REF, freeze="solute", use_parameter_offsets=use_offsets)
        sim.context.setPositions(_CHAIN_POS)
        if not use_offsets:
            sim.protonation.pushCurrentState()   # sync the direct-write path to current_state
        energies[use_offsets] = (sim.context.getState(getEnergy=True).getPotentialEnergy()
                                 .value_in_unit(u.kilojoule_per_mole))
    assert energies[True] == pytest.approx(energies[False], abs=1e-4)


def _live_offset_sim(pH, use_offsets):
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
        residue_index=0, residue_name="AS4", current_state=0,
        protonation_states=[
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.8, 0.3, 0.5)),
                                    Atom("HD11", 1, NonBondedParams(0.0, 0.3, 0.5))], proton_count=0),
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.5, 0.3, 0.5)),
                                    Atom("HD11", 1, NonBondedParams(0.4, 0.3, 0.5))], proton_count=1),
        ],
    )
    sim = CpHSimulation(
        top, system, createCpHMDIntegrator(), [site], _REF,
        scheduler=Scheduler(pair_probability=0.0), use_parameter_offsets=use_offsets,
        ncmc_driver=NCMCDriver(n_segments=4,
                               propagation_kernel=PropagationKernel(steps_per_segment=0)))
    sim.setpH(pH)
    sim.context.setPositions(
        [mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 7)
    return sim


def test_runcphmd_runs_under_offsets():
    # PR C lifts the guard: the full constant-pH loop (switch + acceptance + apply/reject) runs
    # end to end on the parameter-offset path.
    sim = _live_offset_sim(pH=7.0, use_offsets=True)
    vec = sim.runCpHMD(iterations=3, md_steps_per_iteration=0)
    assert vec == sim.protonation.getStateVector()       # bookkeeping and Context agree
    assert vec[0] in (0, 1)


# ---------------------------------------------------------------------------
# ProtonationController drives the offsets (PR B): discrete writes match direct-write
# ---------------------------------------------------------------------------

def _sim(use_offsets, current_state=0):
    system, _ = _chain_system_for_sim()
    sim = CpHSimulation(_chain_topology(), system, createCpHMDIntegrator(),
                        [_chain_site_2state(current_state)], platform=_REF,
                        freeze="solute", use_parameter_offsets=use_offsets)
    sim.context.setPositions(_CHAIN_POS)
    return sim


def _energy_of(sim):
    return (sim.context.getState(getEnergy=True).getPotentialEnergy()
            .value_in_unit(u.kilojoule_per_mole))


@pytest.mark.parametrize("target", [0, 1])
def test_controller_setState_matches_direct_write(target):
    direct, offset = _sim(False), _sim(True)
    direct.protonation.pushCurrentState()               # sync the direct-write Context to state 0
    direct.protonation.setState(0, target, strict=False)
    offset.protonation.setState(0, target, strict=False)
    assert _energy_of(offset) == pytest.approx(_energy_of(direct), abs=1e-4)
    assert direct.protonation.getState(0) == target      # bookkeeping advances on both paths
    assert offset.protonation.getState(0) == target


def test_controller_setStateVector_matches_direct_write():
    direct, offset = _sim(False, current_state=1), _sim(True, current_state=1)
    direct.protonation.pushCurrentState()
    direct.protonation.setStateVector([0])              # authoritative revert to state 0
    offset.protonation.setStateVector([0])
    assert _energy_of(offset) == pytest.approx(_energy_of(direct), abs=1e-4)
    assert direct.protonation.getState(0) == 0
    assert offset.protonation.getState(0) == 0


def test_controller_pushCurrentState_matches_direct_write():
    # Both start in state 1; pushCurrentState must place both Contexts in state 1.
    direct, offset = _sim(False, current_state=1), _sim(True, current_state=1)
    direct.protonation.pushCurrentState()
    offset.protonation.pushCurrentState()
    assert _energy_of(offset) == pytest.approx(_energy_of(direct), abs=1e-4)


def test_controller_offset_path_never_calls_updateParametersInContext():
    offset = _sim(True, current_state=0)

    class _Guard:
        """Forwards to the real force but trips if updateParametersInContext is ever called."""
        def __init__(self, real):
            object.__setattr__(self, "_real", real)

        def __getattr__(self, name):
            if name == "updateParametersInContext":
                raise AssertionError(
                    "the parameter-offset path must not call updateParametersInContext")
            return getattr(object.__getattribute__(self, "_real"), name)

    offset.protonation.nonbonded_force = _Guard(offset.nonbonded_force)
    offset.protonation.setState(0, 1, strict=False)     # a switch
    offset.protonation.setStateVector([0])              # an authoritative revert
    offset.protonation.pushCurrentState()               # a re-assert
    assert offset.protonation.getState(0) == 0          # ended where setStateVector left it


# ---------------------------------------------------------------------------
# NCMC switch on the offsets (PR C): protocol work matches the direct-write path
# ---------------------------------------------------------------------------

def _switch_work(use_offsets, n_segments=8):
    system, _ = _chain_system_for_sim()
    sim = CpHSimulation(
        _chain_topology(), system, createCpHMDIntegrator(), [_chain_site_2state(0)],
        platform=_REF, freeze="solute", use_parameter_offsets=use_offsets,
        ncmc_driver=NCMCDriver(n_segments=n_segments,
                               propagation_kernel=PropagationKernel(steps_per_segment=0)))
    sim.context.setPositions(_CHAIN_POS)
    if not use_offsets:
        sim.protonation.pushCurrentState()              # start both paths from state 0
    work, _ = sim.titration.ncmc_move.run(
        Proposal(sites=[0], old_states=[0], new_states=[1]), sim.titration.titration_data)
    return work.value_in_unit(u.kilojoule_per_mole)


def test_ncmc_switch_work_matches_direct_write():
    # With no propagation the switch is deterministic (no MD randomness), so the accumulated NCMC
    # protocol work on the parameter-offset path must equal the direct-write path for the same
    # 0 -> 1 switch. This is what the acceptance criterion consumes, so it pins detailed balance.
    assert _switch_work(True) == pytest.approx(_switch_work(False), abs=1e-4)

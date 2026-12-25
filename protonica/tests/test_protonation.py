"""
Unit tests for protonica.protonation.ProtonationController.

These exercise the *apply* side of protonation control against a real (Reference-
platform) Context: offset-driven parameter writes (``Context.setParameter`` on the sites'
global parameters, never ``updateParametersInContext``), input validation, and the read-only
observables. The fixtures build a minimal two-site system (2 titratable atoms per site) so
multi-site batching and totals can be asserted directly. Because a switch now lives in the
force's ``base + sum(global * offset)`` rather than its base parameters, per-atom charges are
read through :func:`_effective_charge` (the value OpenMM computes internally), not
``getParticleParameters`` (which stays at the reference state).
"""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import openmm as mm
from openmm import Platform

from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.offsets import ProtonationLambdas
from protonica.protonation import ProtonationController
from protonica.tests._offset_reads import (
    effective_charge as _effective_charge,
    effective_exception_chargeprod as _effective_exception_chargeprod,
)
from protonica.titration_data import ProtonationState, TitrationSite, Atom, NonBondedParams, ExceptionParams
from protonica.referenceenergies import ReferenceEnergies


# =========================================================
# Fixtures
# =========================================================

@pytest.fixture
def two_site_system():
    # 4 particles = 2 titratable sites x 2 atoms, each registered with a real
    # NonbondedForce (initialized to zero charge) so CpHSimulation can locate it.
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(4):
        system.addParticle(1.0)
        nonbonded.addParticle(0.0, 1.0, 0.0)
    system.addForce(nonbonded)
    return system


@pytest.fixture
def two_site_sites():
    # Site A "ASP" -> atoms at topology indices 0, 1; two states.
    site_a = TitrationSite(
        residueIndex=0,
        residueName="ASP",
        protonationStates=[
            ProtonationState(
                atoms=[
                    Atom("OD1", 0, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                    Atom("OD2", 1, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                ],
                protonCount=0,
            ),
            ProtonationState(
                atoms=[
                    Atom("OD1", 0, NonBondedParams(charge=-0.3, sigma=1.0, epsilon=0.0)),
                    Atom("OD2", 1, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                ],
                protonCount=1,
            ),
        ],
        currentState=0,
    )
    # Site B "GLU" -> atoms at topology indices 2, 3; three states (two are tautomers).
    site_b = TitrationSite(
        residueIndex=1,
        residueName="GLU",
        protonationStates=[
            ProtonationState(
                atoms=[
                    Atom("OE1", 2, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                    Atom("OE2", 3, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                ],
                protonCount=0,
            ),
            ProtonationState(
                atoms=[
                    Atom("OE1", 2, NonBondedParams(charge=-0.3, sigma=1.0, epsilon=0.0)),
                    Atom("OE2", 3, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                ],
                protonCount=1,
            ),
            ProtonationState(
                atoms=[
                    Atom("OE1", 2, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                    Atom("OE2", 3, NonBondedParams(charge=-0.3, sigma=1.0, epsilon=0.0)),
                ],
                protonCount=1,
            ),
        ],
        currentState=0,
    )
    return [site_a, site_b]


@pytest.fixture
def two_site_simulation(two_site_system, two_site_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    return CpHSimulation(None, two_site_system, integrator, two_site_sites, platform=platform,
                         referenceEnergies=ReferenceEnergies())


@pytest.fixture
def controller(two_site_simulation):
    return two_site_simulation.protonation


def _spy_context_updates(monkeypatch):
    """Count NonbondedForce.updateParametersInContext calls; return the running list."""
    calls = []
    real = mm.NonbondedForce.updateParametersInContext

    def spy(self, context):
        calls.append(1)
        return real(self, context)

    monkeypatch.setattr(mm.NonbondedForce, "updateParametersInContext", spy)
    return calls


def _spy_lambda_writes(monkeypatch):
    """
    Count ProtonationLambdas.setState calls -- the offset-era per-site parameter write.

    This replaces updateParametersInContext-counting for the "how many sites were written"
    checks: under offsets a switch is a handful of ``Context.setParameter`` calls (one per site
    via ``setState``, which ``setStateVector`` also fans out to), and there is no
    ``updateParametersInContext`` to count.
    """
    calls = []
    real = ProtonationLambdas.setState

    def spy(self, context, siteIndex, stateIndex):
        calls.append((siteIndex, stateIndex))
        return real(self, context, siteIndex, stateIndex)

    monkeypatch.setattr(ProtonationLambdas, "setState", spy)
    return calls


# =========================================================
# Construction
# =========================================================

def test_reuses_simulation_nonbonded_force(two_site_simulation):
    # Single source of truth: the controller reuses the force the simulation located
    # rather than re-scanning to a different object.
    assert two_site_simulation.protonation.nonbondedForce is two_site_simulation.nonbondedForce


def test_missing_nonbonded_force_raises():
    system = mm.System()
    system.addParticle(1.0)  # a particle, but no NonbondedForce added
    fake_sim = SimpleNamespace(context=None, system=system)
    with pytest.raises(RuntimeError, match="No NonbondedForce"):
        ProtonationController(fake_sim, [])


def test_missing_lambdas_map_raises_clearly():
    # Every state change goes through the offset map, so a simulation object without one cannot
    # work. Say so at construction rather than failing later, at the first state write.
    fake_sim = _fake_sim_with_force()
    del fake_sim._lambdas
    with pytest.raises(AttributeError, match="ProtonationLambdas"):
        ProtonationController(fake_sim, [])


# =========================================================
# Basic bookkeeping
# =========================================================

def test_initial_bookkeeping(controller):
    assert controller.getNumSites() == 2
    assert len(controller) == 2
    assert controller.getStateVector() == [0, 0]
    assert controller.getState(0) == 0
    assert controller.getState(1) == 0


def test_repr_contains_summary(controller):
    text = repr(controller)
    assert "ProtonationController" in text
    assert "num_sites=2" in text
    assert "states=[0, 0]" in text


def test_setState_rejects_bool_index(controller):
    # bool subclasses int, so True/False would otherwise resolve to 1/0; reject it explicitly rather
    # than silently masking a caller bug.
    with pytest.raises(TypeError):
        controller.setState(True, 0)
    with pytest.raises(TypeError):
        controller.setState(0, True)


def test_setStates_atomic_on_bad_index(controller):
    # setStates validates every (site, state) before writing any global: a bad index in the batch
    # must not leave an earlier site switched (which a later commit would then treat as stale).
    # Site B has 3 states, so state 99 is invalid; site A -> state 1 is valid.
    nb, ctx = controller.nonbondedForce, controller.context
    q_before = _effective_charge(nb, ctx, 0)          # site A's first atom, currently state 0 (-0.8)

    with pytest.raises(ValueError):
        controller.setStates({0: 1, 1: 99})           # site A valid, site B index 99 invalid

    assert _effective_charge(nb, ctx, 0) == pytest.approx(q_before)   # site A was NOT switched
    assert controller.getStateVector() == [0, 0]       # and no bookkeeping advanced


def test_setState_switches_scaled_14_exception_parameters():
    # A state's scaled 1-4 exceptions are switched too -- the branch every other fixture leaves
    # empty. Build a force with one exception and two states that scale its chargeProd differently,
    # then confirm switching state moves the exception's *effective* chargeProd (base + offset).
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(1.0)
        nb.addParticle(0.0, 0.3, 0.0)
    # Keep the exception non-excluded (nonzero epsilon) in the initial force and every state: OpenMM
    # forbids turning an exclusion (chargeProd=0, epsilon=0) into a non-excluded exception at run
    # time, so only the exception's values may change across states, not its category.
    exc_index = nb.addException(0, 1, 0.5, 0.3, 0.1)          # one non-excluded 1-4 exception
    system.addForce(nb)

    def _state(charge_prod, protonCount):
        return ProtonationState(
            atoms=[Atom("A", 0, NonBondedParams(0.1, 0.3, 0.0)),
                   Atom("B", 1, NonBondedParams(-0.1, 0.3, 0.0))],
            exceptions=[ExceptionParams(exc_index, 0, 1, charge_prod, 0.3, 0.1)],
            protonCount=protonCount,
        )
    site = TitrationSite(residueIndex=0, residueName="ASP", currentState=0,
                         protonationStates=[_state(0.11, 0), _state(0.99, 1)])
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                        platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())

    sim.protonation.setState(0, 1)                            # selects state 1 via its global parameter
    # Under offsets the base exception stays at the reference (0.11); state 1 is reached by the
    # exception offset scaled by the now-1.0 global, so the effective chargeProd is 0.99.
    assert _effective_exception_chargeprod(nb, sim.context, exc_index) == pytest.approx(0.99)


# =========================================================
# setState
# =========================================================

def test_setState_writes_charges_and_advances(controller):
    nb, ctx = controller.nonbondedForce, controller.context
    controller.setState(0, 1)

    # Site A (indices 0,1) now effectively carries state-1 charges; site B (2,3) is untouched and
    # stays in its state-0 charges (-0.8 each) -- construction registers offsets with base := the
    # reference state, so an untouched site reads its reference charge, not a bare zero.
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.3)
    assert _effective_charge(nb, ctx, 1) == pytest.approx(-0.8)
    assert _effective_charge(nb, ctx, 2) == pytest.approx(-0.8)
    assert controller.getStateVector() == [1, 0]


def test_setState_same_state_warns_when_strict(controller):
    with pytest.warns(UserWarning, match="Current state and new state are the same"):
        controller.setState(0, 0, strict=True)
    assert controller.getState(0) == 0


def test_setState_same_state_silent_when_not_strict(controller):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning would fail the test
        controller.setState(0, 0, strict=False)
    assert controller.getState(0) == 0


def test_setState_invalid_site_index_raises(controller):
    with pytest.raises(ValueError, match="siteIndex .* out of range"):
        controller.setState(5, 0)
    with pytest.raises(ValueError, match="siteIndex .* out of range"):
        controller.setState(-1, 0)


def test_setState_invalid_state_index_raises(controller):
    # Site 0 (ASP) has 2 states; index 5 is out of range and the message names the residue.
    with pytest.raises(ValueError, match="stateIndex .* out of range .* ASP"):
        controller.setState(0, 5)


def test_unbound_atom_index_rejected_at_build():
    # An unbound atom (no topology index) must be caught with a clear message. Under offsets the
    # offsets are built once, at construction (ProtonationLambdas.register), so the guard fires
    # there -- not lazily on the first setState, which now only flips global parameters and never
    # touches atom indices.
    site = TitrationSite(
        residueIndex=0, residueName="ASP", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.8, 1.0, 0.0))], protonCount=0),
            ProtonationState(atoms=[Atom("OD1", None, NonBondedParams(-0.3, 1.0, 0.0))], protonCount=1),
        ],
    )
    system = mm.System()
    nb = mm.NonbondedForce()
    system.addParticle(1.0)
    nb.addParticle(0.0, 1.0, 0.0)
    system.addForce(nb)
    with pytest.raises(ValueError, match="no .*topology index"):
        CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                      platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())


# =========================================================
# setStateVector / setStates -- batching
# =========================================================

def test_setStateVector_length_mismatch_raises(controller):
    with pytest.raises(ValueError, match="must match number of titration sites"):
        controller.setStateVector([1])  # 2 sites, 1 entry


def test_setStateVector_uses_offsets_not_reparametrization(controller, monkeypatch):
    updates = _spy_context_updates(monkeypatch)

    controller.setStateVector([1, 1])  # both sites change

    # The whole point of the offset scheme: a switch is global-parameter writes, so the expensive
    # NonbondedForce.updateParametersInContext is never called.
    assert len(updates) == 0
    assert _effective_charge(controller.nonbondedForce, controller.context, 0) == pytest.approx(-0.3)
    assert _effective_charge(controller.nonbondedForce, controller.context, 2) == pytest.approx(-0.3)
    assert controller.getStateVector() == [1, 1]


def test_setStateVector_is_authoritative_and_always_writes(controller, monkeypatch):
    writes = _spy_lambda_writes(monkeypatch)

    controller.setStateVector([0, 0])  # equals the current state vector

    # Authoritative restore primitive: it writes every site's globals even when nothing changed,
    # because it is used to revert the Context after an external writer (NCMC) where the bookkeeping
    # already matches but the Context does not.
    assert len(writes) == 2  # one setState per site, unconditionally
    assert controller.getStateVector() == [0, 0]


def test_setStates_subset_writes_changed_sites(controller, monkeypatch):
    writes = _spy_lambda_writes(monkeypatch)

    controller.setStates({0: 1, 1: 2})

    assert len(writes) == 2  # both requested sites changed -> one setState each
    assert controller.getStateVector() == [1, 2]
    # Site B moved to its tautomer state 2: OE1 back to -0.8, OE2 to -0.3.
    assert _effective_charge(controller.nonbondedForce, controller.context, 2) == pytest.approx(-0.8)
    assert _effective_charge(controller.nonbondedForce, controller.context, 3) == pytest.approx(-0.3)


def test_setStates_all_noop_skips_write(controller, monkeypatch):
    writes = _spy_lambda_writes(monkeypatch)

    controller.setStates({0: 0})  # already in state 0

    assert len(writes) == 0  # incremental: a site already in its target state is not written
    assert controller.getStateVector() == [0, 0]


# =========================================================
# Observables
# =========================================================

def test_getCharges_reflects_current_state(controller):
    assert controller.getCharges(0) == pytest.approx([-0.8, -0.8])
    controller.setState(0, 1)
    assert controller.getCharges(0) == pytest.approx([-0.3, -0.8])


def test_proton_counts(controller):
    assert controller.getProtonCount(0) == 0
    assert controller.getTotalProtons() == 0

    controller.setStates({0: 1, 1: 1})

    assert controller.getProtonCount(0) == 1
    assert controller.getProtonCount(1) == 1
    assert controller.getTotalProtons() == 2


def test_titratable_charge(controller):
    # Both sites in state 0: (-0.8 - 0.8) + (-0.8 - 0.8) = -3.2
    assert controller.getTitratableCharge() == pytest.approx(-3.2)

    controller.setStates({0: 1, 1: 1})  # each state-1 sums to -1.1
    assert controller.getTitratableCharge() == pytest.approx(-2.2)


def test_residue_accessors(controller):
    assert controller.getResidueName(0) == "ASP"
    assert controller.getResidueIndex(0) == 0
    assert controller.getResidueName(1) == "GLU"
    assert controller.getResidueIndex(1) == 1
    with pytest.raises(ValueError, match="siteIndex .* out of range"):
        controller.getResidueName(2)


# =========================================================
# Edge cases / misuse hardening
# =========================================================

def _fake_sim_with_force(n_particles=1):
    """A minimal stand-in simulation exposing .context/.system/.nonbondedForce/._lambdas,
    enough to construct a ProtonationController without building an MD Context. The empty
    ProtonationLambdas is never driven here (these tests either raise during construction or
    control zero sites), it only satisfies the controller's ``simulation._lambdas`` read."""
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(n_particles):
        system.addParticle(1.0)
        nonbonded.addParticle(0.0, 1.0, 0.0)
    system.addForce(nonbonded)
    return SimpleNamespace(context=None, system=system, nonbondedForce=nonbonded,
                           _lambdas=ProtonationLambdas([]))


# ---- construction validation -------------------------------------------------

def test_construction_rejects_out_of_range_current_state():
    site = TitrationSite(
        residueIndex=0,
        residueName="ASP",
        protonationStates=[
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams())], protonCount=0),
        ],
        currentState=3,  # only one state exists
    )
    with pytest.raises(ValueError, match="currentState .* out of range"):
        ProtonationController(_fake_sim_with_force(), [site])


def test_construction_rejects_site_with_no_states():
    site = TitrationSite(residueIndex=0, residueName="ASP", protonationStates=[], currentState=0)
    with pytest.raises(ValueError, match="no protonation states"):
        ProtonationController(_fake_sim_with_force(), [site])


def test_empty_controller_is_graceful():
    ctrl = ProtonationController(_fake_sim_with_force(), [])
    assert ctrl.getNumSites() == 0
    assert len(ctrl) == 0
    assert ctrl.getStateVector() == []
    assert ctrl.getTotalProtons() == 0
    assert ctrl.getTitratableCharge() == pytest.approx(0.0)
    ctrl.setStateVector([])   # no sites -> no-op, must not raise or touch context
    ctrl.pushCurrentState()   # no sites -> no-op, must not raise or touch context


# ---- type validation ---------------------------------------------------------

def test_non_integer_indices_rejected(controller):
    with pytest.raises(TypeError, match="siteIndex must be an integer"):
        controller.setState(1.0, 1)
    with pytest.raises(TypeError, match="stateIndex must be an integer"):
        controller.setState(0, 1.0)
    with pytest.raises(TypeError, match="siteIndex must be an integer"):
        controller.getCharges("0")


def test_numpy_integer_indices_accepted(controller):
    # Snapshots / move proposals may carry NumPy ints; these must work and leave
    # currentState as clean Python ints.
    controller.setStateVector(np.array([1, 1]))
    assert controller.getStateVector() == [1, 1]
    assert all(type(s) is int for s in controller.getStateVector())
    controller.setState(np.int64(0), np.int64(0), strict=False)
    assert controller.getState(0) == 0


# ---- setStates validation ----------------------------------------------------

def test_setStates_invalid_key_raises(controller):
    with pytest.raises(ValueError, match="siteIndex .* out of range"):
        controller.setStates({5: 0})


def test_setStates_invalid_value_raises(controller):
    with pytest.raises(ValueError, match="stateIndex .* out of range"):
        controller.setStates({0: 9})


# ---- initial sync (the construction gap) -------------------------------------

def test_pushCurrentState_syncs_initial_state(controller):
    nb, ctx = controller.nonbondedForce, controller.context
    # Construction already puts the current state into the Context (offsets registered + globals set
    # to the current state), so it starts in state [0, 0]; pushCurrentState re-asserts the same.
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.8)  # site A state 0
    assert _effective_charge(nb, ctx, 2) == pytest.approx(-0.8)  # site B state 0

    controller.pushCurrentState()

    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.8)
    assert _effective_charge(nb, ctx, 2) == pytest.approx(-0.8)
    assert controller.getStateVector() == [0, 0]  # bookkeeping unchanged


def test_pushCurrentState_no_reparametrization_and_idempotent(controller, monkeypatch):
    updates = _spy_context_updates(monkeypatch)
    controller.pushCurrentState()
    controller.pushCurrentState()
    assert len(updates) == 0  # offsets: never calls updateParametersInContext, even across repeats
    assert _effective_charge(controller.nonbondedForce, controller.context, 0) == pytest.approx(-0.8)


# ---- external-desync robustness (the reject-path bug) ------------------------

def test_setStateVector_forces_revert_after_external_desync(controller):
    nb, ctx = controller.nonbondedForce, controller.context
    controller.pushCurrentState()                 # context in state [0, 0]
    snapshot = controller.getStateVector()        # [0, 0]

    # Mimic a half-finished NCMC switch: an external writer moves a site's global OFF its committed
    # value without advancing currentState, so the bookkeeping still reads [0, 0] but the Context
    # now effectively holds site A in state 1.
    ctx.setParameter(controller._lambdas.globalName(0, 1), 1.0)
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.3)

    # Restore. A skip-if-unchanged revert would no-op here (bookkeeping already equals the snapshot)
    # and leave the stray global in place; the authoritative primitive must force it back to state 0.
    controller.setStateVector(snapshot)

    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.8)


def test_pushCurrentState_reasserts_after_external_desync(controller):
    nb, ctx = controller.nonbondedForce, controller.context
    controller.pushCurrentState()                 # context now holds state [0, 0]

    ctx.setParameter(controller._lambdas.globalName(1, 2), 1.0)   # desync site B to state 2
    assert _effective_charge(nb, ctx, 3) == pytest.approx(-0.3)    # OE2 in site B's tautomer state 2

    controller.pushCurrentState()

    assert _effective_charge(nb, ctx, 3) == pytest.approx(-0.8)


def test_snapshot_restore_round_trip(controller):
    nb, ctx = controller.nonbondedForce, controller.context
    controller.pushCurrentState()            # establish [0, 0] in the context
    snapshot = controller.getStateVector()

    controller.setStates({0: 1, 1: 2})       # move away
    assert controller.getStateVector() == [1, 2]
    assert _effective_charge(nb, ctx, 3) == pytest.approx(-0.3)  # site B state 2 OE2

    controller.setStateVector(snapshot)      # authoritative restore
    assert controller.getStateVector() == [0, 0]
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.8)
    assert _effective_charge(nb, ctx, 3) == pytest.approx(-0.8)

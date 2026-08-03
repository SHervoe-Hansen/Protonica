"""
Unit tests for protonica.protonation.ProtonationController.

These exercise the *apply* side of protonation control against a real (Reference-
platform) Context: batched parameter writes, input validation, and the read-only
observables. The fixtures build a minimal two-site system (2 titratable atoms per
site) so multi-site batching and totals can be asserted directly.
"""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import openmm as mm
from openmm import Platform, unit

from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.protonation import ProtonationController
from protonica.titration_data import ProtonationState, TitrationSite, Atom, NonBondedParams, ExceptionParams


def _charge(nonbonded_force, index):
    charge, _, _ = nonbonded_force.getParticleParameters(index)
    return charge.value_in_unit(unit.elementary_charge)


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
        residue_index=0,
        residue_name="ASP",
        protonation_states=[
            ProtonationState(
                atoms=[
                    Atom("OD1", 0, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                    Atom("OD2", 1, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                ],
                proton_count=0,
            ),
            ProtonationState(
                atoms=[
                    Atom("OD1", 0, NonBondedParams(charge=-0.3, sigma=1.0, epsilon=0.0)),
                    Atom("OD2", 1, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                ],
                proton_count=1,
            ),
        ],
        current_state=0,
    )
    # Site B "GLU" -> atoms at topology indices 2, 3; three states (two are tautomers).
    site_b = TitrationSite(
        residue_index=1,
        residue_name="GLU",
        protonation_states=[
            ProtonationState(
                atoms=[
                    Atom("OE1", 2, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                    Atom("OE2", 3, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                ],
                proton_count=0,
            ),
            ProtonationState(
                atoms=[
                    Atom("OE1", 2, NonBondedParams(charge=-0.3, sigma=1.0, epsilon=0.0)),
                    Atom("OE2", 3, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                ],
                proton_count=1,
            ),
            ProtonationState(
                atoms=[
                    Atom("OE1", 2, NonBondedParams(charge=-0.8, sigma=1.0, epsilon=0.0)),
                    Atom("OE2", 3, NonBondedParams(charge=-0.3, sigma=1.0, epsilon=0.0)),
                ],
                proton_count=1,
            ),
        ],
        current_state=0,
    )
    return [site_a, site_b]


@pytest.fixture
def two_site_simulation(two_site_system, two_site_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    return CpHSimulation(None, two_site_system, integrator, two_site_sites, platform)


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


# =========================================================
# Construction
# =========================================================

def test_reuses_simulation_nonbonded_force(two_site_simulation):
    # Single source of truth: the controller reuses the force the simulation located
    # rather than re-scanning to a different object.
    assert two_site_simulation.protonation.nonbonded_force is two_site_simulation.nonbonded_force


def test_missing_nonbonded_force_raises():
    system = mm.System()
    system.addParticle(1.0)  # a particle, but no NonbondedForce added
    fake_sim = SimpleNamespace(context=None, system=system)
    with pytest.raises(RuntimeError, match="No NonbondedForce"):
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


def test_setStates_atomic_on_bad_index(controller, two_site_simulation):
    # setStates validates every (site, state) before writing any: a bad index in the batch must not
    # leave an earlier site's parameters written into the force (which a later commit would flush as
    # stale charges). Site B has 3 states, so state 99 is invalid; site A -> state 1 is valid.
    nb = two_site_simulation.nonbonded_force

    def _charge(i):
        q = nb.getParticleParameters(i)[0]
        return q.value_in_unit(q.unit)

    q_before = _charge(0)                              # site A's first atom
    with pytest.raises(ValueError):
        controller.setStates({0: 1, 1: 99})           # site A valid, site B index 99 invalid

    assert _charge(0) == pytest.approx(q_before)       # site A's parameters were NOT written
    assert controller.getStateVector() == [0, 0]       # and no bookkeeping advanced


def test_setState_writes_scaled_14_exception_parameters():
    # _writeStateParams also writes a state's scaled 1-4 exceptions -- the branch every other fixture
    # leaves empty. Build a force with one exception and two states that scale its chargeProd
    # differently, then confirm switching state rewrites the exception in the force.
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(1.0)
        nb.addParticle(0.0, 0.3, 0.0)
    # Keep the exception non-excluded (nonzero epsilon) in the initial force and every state: OpenMM
    # forbids updateParametersInContext from turning an exclusion (chargeProd=0, epsilon=0) into a
    # non-excluded exception, so only the exception's values may change across states, not its category.
    exc_index = nb.addException(0, 1, 0.5, 0.3, 0.1)          # one non-excluded 1-4 exception
    system.addForce(nb)

    def _state(charge_prod, proton_count):
        return ProtonationState(
            atoms=[Atom("A", 0, NonBondedParams(0.1, 0.3, 0.0)),
                   Atom("B", 1, NonBondedParams(-0.1, 0.3, 0.0))],
            exceptions=[ExceptionParams(exc_index, 0, 1, charge_prod, 0.3, 0.1)],
            proton_count=proton_count,
        )
    site = TitrationSite(residue_index=0, residue_name="ASP", current_state=0,
                         protonation_states=[_state(0.11, 0), _state(0.99, 1)])
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                        Platform.getPlatformByName("Reference"))

    sim.protonation.setState(0, 1)                            # writes state 1's exception via _writeStateParams
    written = nb.getExceptionParameters(exc_index)[2]         # (p1, p2, chargeProd, sigma, epsilon)[2]
    assert written.value_in_unit(written.unit) == pytest.approx(0.99)


# =========================================================
# setState
# =========================================================

def test_setState_writes_charges_and_advances(controller):
    controller.setState(0, 1)

    # Site A (indices 0,1) now carries state-1 charges; site B (2,3) untouched (still 0).
    assert _charge(controller.nonbonded_force, 0) == pytest.approx(-0.3)
    assert _charge(controller.nonbonded_force, 1) == pytest.approx(-0.8)
    assert _charge(controller.nonbonded_force, 2) == pytest.approx(0.0)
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
    with pytest.raises(ValueError, match="site_index .* out of range"):
        controller.setState(5, 0)
    with pytest.raises(ValueError, match="site_index .* out of range"):
        controller.setState(-1, 0)


def test_setState_invalid_state_index_raises(controller):
    # Site 0 (ASP) has 2 states; index 5 is out of range and the message names the residue.
    with pytest.raises(ValueError, match="state_index .* out of range .* ASP"):
        controller.setState(0, 5)


def test_none_atom_index_raises_runtime_error(controller):
    # Simulate an unbound site: strip the topology index the builder normally assigns.
    controller.titration_sites[0].protonation_states[1].atoms[0].index = None
    with pytest.raises(RuntimeError, match="no .*topology index"):
        controller.setState(0, 1)


# =========================================================
# setStateVector / setStates -- batching
# =========================================================

def test_setStateVector_length_mismatch_raises(controller):
    with pytest.raises(ValueError, match="must match number of titration sites"):
        controller.setStateVector([1])  # 2 sites, 1 entry


def test_setStateVector_single_context_update(controller, monkeypatch):
    calls = _spy_context_updates(monkeypatch)

    controller.setStateVector([1, 1])  # both sites change

    assert len(calls) == 1  # batched: one sync for the whole vector, not one per site
    assert _charge(controller.nonbonded_force, 0) == pytest.approx(-0.3)
    assert _charge(controller.nonbonded_force, 2) == pytest.approx(-0.3)
    assert controller.getStateVector() == [1, 1]


def test_setStateVector_is_authoritative_and_always_syncs(controller, monkeypatch):
    calls = _spy_context_updates(monkeypatch)

    controller.setStateVector([0, 0])  # equals the current state vector

    # Authoritative restore primitive: it forces one sync even when nothing
    # changed, because it is used to revert the Context after an external writer
    # (NCMC) where the bookkeeping already matches but the Context does not.
    assert len(calls) == 1
    assert controller.getStateVector() == [0, 0]


def test_setStates_subset_single_update(controller, monkeypatch):
    calls = _spy_context_updates(monkeypatch)

    controller.setStates({0: 1, 1: 2})

    assert len(calls) == 1
    assert controller.getStateVector() == [1, 2]
    # Site B moved to its tautomer state 2: OE1 back to -0.8, OE2 to -0.3.
    assert _charge(controller.nonbonded_force, 2) == pytest.approx(-0.8)
    assert _charge(controller.nonbonded_force, 3) == pytest.approx(-0.3)


def test_setStates_all_noop_skips_update(controller, monkeypatch):
    calls = _spy_context_updates(monkeypatch)

    controller.setStates({0: 0})  # already in state 0

    assert len(calls) == 0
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
    with pytest.raises(ValueError, match="site_index .* out of range"):
        controller.getResidueName(2)


# =========================================================
# Edge cases / misuse hardening
# =========================================================

def _fake_sim_with_force(n_particles=1):
    """A minimal stand-in simulation exposing .context/.system/.nonbonded_force,
    enough to construct a ProtonationController without building an MD Context."""
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(n_particles):
        system.addParticle(1.0)
        nonbonded.addParticle(0.0, 1.0, 0.0)
    system.addForce(nonbonded)
    return SimpleNamespace(context=None, system=system, nonbonded_force=nonbonded)


# ---- construction validation -------------------------------------------------

def test_construction_rejects_out_of_range_current_state():
    site = TitrationSite(
        residue_index=0,
        residue_name="ASP",
        protonation_states=[
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams())], proton_count=0),
        ],
        current_state=3,  # only one state exists
    )
    with pytest.raises(ValueError, match="current_state .* out of range"):
        ProtonationController(_fake_sim_with_force(), [site])


def test_construction_rejects_site_with_no_states():
    site = TitrationSite(residue_index=0, residue_name="ASP", protonation_states=[], current_state=0)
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
    with pytest.raises(TypeError, match="site_index must be an integer"):
        controller.setState(1.0, 1)
    with pytest.raises(TypeError, match="state_index must be an integer"):
        controller.setState(0, 1.0)
    with pytest.raises(TypeError, match="site_index must be an integer"):
        controller.getCharges("0")


def test_numpy_integer_indices_accepted(controller):
    # Snapshots / move proposals may carry NumPy ints; these must work and leave
    # current_state as clean Python ints.
    controller.setStateVector(np.array([1, 1]))
    assert controller.getStateVector() == [1, 1]
    assert all(type(s) is int for s in controller.getStateVector())
    controller.setState(np.int64(0), np.int64(0), strict=False)
    assert controller.getState(0) == 0


# ---- setStates validation ----------------------------------------------------

def test_setStates_invalid_key_raises(controller):
    with pytest.raises(ValueError, match="site_index .* out of range"):
        controller.setStates({5: 0})


def test_setStates_invalid_value_raises(controller):
    with pytest.raises(ValueError, match="state_index .* out of range"):
        controller.setStates({0: 9})


# ---- initial sync (the construction gap) -------------------------------------

def test_pushCurrentState_syncs_initial_state(controller):
    # Construction does not push the initial state: the raw force charges are 0.
    assert _charge(controller.nonbonded_force, 0) == pytest.approx(0.0)

    controller.pushCurrentState()

    assert _charge(controller.nonbonded_force, 0) == pytest.approx(-0.8)  # site A state 0
    assert _charge(controller.nonbonded_force, 2) == pytest.approx(-0.8)  # site B state 0
    assert controller.getStateVector() == [0, 0]  # bookkeeping unchanged


def test_pushCurrentState_single_update_and_idempotent(controller, monkeypatch):
    calls = _spy_context_updates(monkeypatch)
    controller.pushCurrentState()
    controller.pushCurrentState()
    assert len(calls) == 2  # one sync per call
    assert _charge(controller.nonbonded_force, 0) == pytest.approx(-0.8)


# ---- external-desync robustness (the reject-path bug) ------------------------

def test_setStateVector_forces_revert_after_external_desync(controller):
    # Mimic the NCMC path: an external writer changes Context charges WITHOUT
    # advancing current_state, so the controller's bookkeeping still reads [0, 0].
    snapshot = controller.getStateVector()  # [0, 0]
    controller.nonbonded_force.setParticleParameters(0, 9.9, 1.0, 0.0)
    controller.nonbonded_force.updateParametersInContext(controller.context)
    assert _charge(controller.nonbonded_force, 0) == pytest.approx(9.9)

    # Restore. A skip-if-unchanged revert would no-op here (bookkeeping already
    # equals the snapshot) and leave 9.9 in place; the authoritative primitive
    # must force the write back to state 0.
    controller.setStateVector(snapshot)

    assert _charge(controller.nonbonded_force, 0) == pytest.approx(-0.8)


def test_pushCurrentState_reasserts_after_external_desync(controller):
    controller.pushCurrentState()  # context now holds state [0, 0]
    controller.nonbonded_force.setParticleParameters(2, 5.0, 1.0, 0.0)
    controller.nonbonded_force.updateParametersInContext(controller.context)
    assert _charge(controller.nonbonded_force, 2) == pytest.approx(5.0)

    controller.pushCurrentState()

    assert _charge(controller.nonbonded_force, 2) == pytest.approx(-0.8)


def test_snapshot_restore_round_trip(controller):
    controller.pushCurrentState()            # establish [0, 0] in the context
    snapshot = controller.getStateVector()

    controller.setStates({0: 1, 1: 2})       # move away
    assert controller.getStateVector() == [1, 2]
    assert _charge(controller.nonbonded_force, 3) == pytest.approx(-0.3)  # site B state 2 OE2

    controller.setStateVector(snapshot)      # authoritative restore
    assert controller.getStateVector() == [0, 0]
    assert _charge(controller.nonbonded_force, 0) == pytest.approx(-0.8)
    assert _charge(controller.nonbonded_force, 3) == pytest.approx(-0.8)

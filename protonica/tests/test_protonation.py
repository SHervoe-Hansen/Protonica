"""
Unit tests for protonica.protonation.ProtonationController.

They test how the controller applies protonation states to a real Context on the Reference platform.
This covers the parameter writes through offsets, the validation of input and the read-only
observables. A switch uses ``Context.setParameter`` on the global parameters of the sites and never
``updateParametersInContext``.

The fixtures build a minimal system with two sites of 2 titratable atoms each, so batching over
several sites and totals can be checked directly. A switch changes the ``base + sum(global *
offset)`` of the force and not its base parameters. Atom charges are therefore read through
:func:`_effective_charge`, the value that OpenMM computes internally. ``getParticleParameters``
stays at the reference state.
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
    # 4 particles: 2 titratable sites x 2 atoms. Each is added to a real NonbondedForce with zero
    # charge, so CpHSimulation can find the force.
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(4):
        system.addParticle(1.0)
        nonbonded.addParticle(0.0, 1.0, 0.0)
    system.addForce(nonbonded)
    return system


@pytest.fixture
def two_site_sites():
    # Site A "ASP" has atoms at topology indices 0 and 1, with two states.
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
    # Site B "GLU" has atoms at topology indices 2 and 3, with three states, two of which are
    # tautomers.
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
    """Count the calls of NonbondedForce.updateParametersInContext and return the list that records
    them."""
    calls = []
    real = mm.NonbondedForce.updateParametersInContext

    def spy(self, context):
        calls.append(1)
        return real(self, context)

    monkeypatch.setattr(mm.NonbondedForce, "updateParametersInContext", spy)
    return calls


def _spy_lambda_writes(monkeypatch):
    """
    Count the calls of ProtonationLambdas.setState, which write the parameters of one site.

    With offsets, a switch is a few ``Context.setParameter`` calls, one per site through
    ``setState``. ``setStateVector`` also calls ``setState``. No ``updateParametersInContext`` calls
    are made, so this counter is used to check how many sites were written.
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
    # The controller uses the force that the simulation found and does not search for another one.
    assert two_site_simulation.protonation.nonbondedForce is two_site_simulation.nonbondedForce


def test_missing_nonbonded_force_raises():
    system = mm.System()
    system.addParticle(1.0)  # a particle, but no NonbondedForce
    fake_sim = SimpleNamespace(context=None, system=system)
    with pytest.raises(RuntimeError, match="No NonbondedForce"):
        ProtonationController(fake_sim, [])


def test_missing_lambdas_map_raises_clear_error():
    # Every state change goes through the offset map, so a simulation object without one cannot
    # work. This must raise at construction and not later at the first state write.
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


def test_set_state_rejects_bool_index(controller):
    # bool is a subclass of int, so True and False would be taken as 1 and 0. They are rejected
    # explicitly, so that an error of the caller is not hidden.
    with pytest.raises(TypeError):
        controller.setState(True, 0)
    with pytest.raises(TypeError):
        controller.setState(0, True)


def test_set_state_vector_is_atomic_on_bad_index(controller):
    # Every state is checked before any global parameter is written. A bad index in the vector must
    # not leave an earlier site switched. Site B has 3 states, so state 99 is invalid, while state 1
    # of site A is valid.
    nb, ctx = controller.nonbondedForce, controller.context
    q_before = _effective_charge(nb, ctx, 0)          # first atom of site A, now in state 0 (-0.8)

    with pytest.raises(ValueError):
        controller.setStateVector([1, 99])            # site A valid, site B index 99 invalid

    assert _effective_charge(nb, ctx, 0) == pytest.approx(q_before)   # site A was not switched
    assert controller.getStateVector() == [0, 0]       # and the bookkeeping did not change


def test_set_state_switches_scaled_14_exceptions():
    # The scaled 1-4 exceptions of a state are switched too, and the other fixtures have none. This
    # test builds a force with one exception and two states that scale its chargeProd differently.
    # Switching the state must move the effective chargeProd of the exception (base + offset).
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(1.0)
        nb.addParticle(0.0, 0.3, 0.0)
    # The exception has a nonzero epsilon, so it is non-excluded in the initial force and in every
    # state. OpenMM does not allow an exclusion (chargeProd=0, epsilon=0) to become a non-excluded
    # exception at run time. Only the values of an exception may change between states, not its
    # category.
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
    # The base exception stays at the reference value (0.11). State 1 adds the exception offset
    # times its global parameter, which is now 1.0, so the effective chargeProd is 0.99.
    assert _effective_exception_chargeprod(nb, sim.context, exc_index) == pytest.approx(0.99)


# =========================================================
# setState
# =========================================================

def test_set_state_writes_charges_and_updates_state(controller):
    nb, ctx = controller.nonbondedForce, controller.context
    controller.setState(0, 1)

    # Site A (indices 0, 1) now has the charges of state 1. Site B (2, 3) is not changed and keeps
    # its state 0 charges (-0.8 each). The offsets are registered with the reference state as base,
    # so an untouched site has its reference charge and not zero.
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.3)
    assert _effective_charge(nb, ctx, 1) == pytest.approx(-0.8)
    assert _effective_charge(nb, ctx, 2) == pytest.approx(-0.8)
    assert controller.getStateVector() == [1, 0]


def test_set_state_writes_only_named_site_even_if_unchanged(controller, monkeypatch):
    # The bookkeeping has site A in state 0, but something else has set the Context to state 1.
    ctx = controller.context
    for site in (0, 1):
        ctx.setParameter(controller._lambdas.globalName(site, 1), 1.0)
    writes = _spy_lambda_writes(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        controller.setState(0, 0)
    assert writes == [(0, 0)]
    assert controller.getStateVector() == [0, 0] and controller.getContextStateVector() == [0, 1]


def test_set_state_invalid_site_index_raises(controller):
    with pytest.raises(ValueError, match="siteIndex .* out of range"):
        controller.setState(5, 0)
    with pytest.raises(ValueError, match="siteIndex .* out of range"):
        controller.setState(-1, 0)


def test_set_state_invalid_state_index_raises(controller):
    # Site 0 (ASP) has 2 states, so index 5 is out of range. The message names the residue.
    with pytest.raises(ValueError, match="stateIndex .* out of range .* ASP"):
        controller.setState(0, 5)


def test_unbound_atom_index_rejected_at_build():
    # An atom without a topology index must raise a clear error. The offsets are built once, at
    # construction (ProtonationLambdas.register), so the check happens there. The first setState
    # only changes global parameters and does not use atom indices.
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
# setStateVector: batching
# =========================================================

def test_set_state_vector_length_mismatch_raises(controller):
    with pytest.raises(ValueError, match="must be the number of titration sites"):
        controller.setStateVector([1])  # 2 sites but 1 entry


def test_set_state_vector_does_not_reparametrize_forces(controller, monkeypatch):
    updates = _spy_context_updates(monkeypatch)

    controller.setStateVector([1, 1])  # both sites change

    # A switch only writes global parameters, so the expensive
    # NonbondedForce.updateParametersInContext is never called. This is the purpose of the offsets.
    assert len(updates) == 0
    assert _effective_charge(controller.nonbondedForce, controller.context, 0) == pytest.approx(-0.3)
    assert _effective_charge(controller.nonbondedForce, controller.context, 2) == pytest.approx(-0.3)
    assert controller.getStateVector() == [1, 1]


def test_set_state_vector_always_writes(controller, monkeypatch):
    writes = _spy_lambda_writes(monkeypatch)

    controller.setStateVector([0, 0])  # equals the current state vector

    # This is the restore operation. It writes the parameters of every site, even if nothing
    # changed. It is used to revert the Context after NCMC, or another external writer, has changed
    # it. The bookkeeping is then already correct, but the Context is not.
    assert len(writes) == 2  # one setState per site, unconditionally
    assert controller.getStateVector() == [0, 0]


def test_set_state_vector_writes_each_site_once(controller, monkeypatch):
    writes = _spy_lambda_writes(monkeypatch)

    controller.setStateVector([1, 2])

    assert writes == [(0, 1), (1, 2)]
    assert controller.getStateVector() == [1, 2]
    # Site B is now in its tautomer state 2: OE1 is back at -0.8 and OE2 is at -0.3.
    assert _effective_charge(controller.nonbondedForce, controller.context, 2) == pytest.approx(-0.8)
    assert _effective_charge(controller.nonbondedForce, controller.context, 3) == pytest.approx(-0.3)


# =========================================================
# Observables
# =========================================================

def test_get_charges_reflects_current_state(controller):
    assert controller.getCharges(0) == pytest.approx([-0.8, -0.8])
    controller.setState(0, 1)
    assert controller.getCharges(0) == pytest.approx([-0.3, -0.8])


def test_proton_counts(controller):
    assert controller.getProtonCount(0) == 0
    assert controller.getTotalProtons() == 0

    controller.setStateVector([1, 1])

    assert controller.getProtonCount(0) == 1
    assert controller.getProtonCount(1) == 1
    assert controller.getTotalProtons() == 2


def test_titratable_charge(controller):
    # both sites in state 0: (-0.8 - 0.8) + (-0.8 - 0.8) = -3.2
    assert controller.getTitratableCharge() == pytest.approx(-3.2)

    controller.setStateVector([1, 1])  # each site in state 1 sums to -1.1
    assert controller.getTitratableCharge() == pytest.approx(-2.2)


def test_residue_accessors(controller):
    assert controller.getResidueName(0) == "ASP"
    assert controller.getResidueIndex(0) == 0
    assert controller.getResidueName(1) == "GLU"
    assert controller.getResidueIndex(1) == 1
    with pytest.raises(ValueError, match="siteIndex .* out of range"):
        controller.getResidueName(2)


# =========================================================
# Edge cases and misuse
# =========================================================

def _fake_sim_with_force(n_particles=1):
    """Return a minimal simulation with .context, .system, .nonbondedForce and ._lambdas.

    This is enough to construct a ProtonationController without an MD Context. The empty
    ProtonationLambdas is never used, because these tests raise during construction or control no
    sites. It is only there because the controller reads ``simulation._lambdas``."""
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(n_particles):
        system.addParticle(1.0)
        nonbonded.addParticle(0.0, 1.0, 0.0)
    system.addForce(nonbonded)
    return SimpleNamespace(context=None, system=system, nonbondedForce=nonbonded,
                           _lambdas=ProtonationLambdas([]))


# Validation at construction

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


def test_controller_without_sites_works():
    ctrl = ProtonationController(_fake_sim_with_force(), [])
    assert ctrl.getNumSites() == 0
    assert len(ctrl) == 0
    assert ctrl.getStateVector() == []
    assert ctrl.getTotalProtons() == 0
    assert ctrl.getTitratableCharge() == pytest.approx(0.0)
    ctrl.setStateVector([])   # without sites nothing happens, and the context is not touched
    ctrl.pushCurrentState()   # without sites nothing happens, and the context is not touched


# Validation of types

def test_non_integer_indices_rejected(controller):
    with pytest.raises(TypeError, match="siteIndex must be an integer"):
        controller.setState(1.0, 1)
    with pytest.raises(TypeError, match="stateIndex must be an integer"):
        controller.setState(0, 1.0)
    with pytest.raises(TypeError, match="siteIndex must be an integer"):
        controller.getCharges("0")


def test_numpy_integer_indices_accepted(controller):
    # Snapshots and move proposals may contain NumPy integers. These must work, and currentState
    # must stay a plain Python int.
    controller.setStateVector(np.array([1, 1]))
    assert controller.getStateVector() == [1, 1]
    assert all(type(s) is int for s in controller.getStateVector())
    controller.setState(np.int64(0), np.int64(0))
    assert controller.getState(0) == 0


# Initial synchronization at construction

def test_push_writes_initial_state_to_context(controller):
    nb, ctx = controller.nonbondedForce, controller.context
    # Construction already writes the current state into the Context, by registering the offsets and
    # setting the global parameters. The Context therefore starts in state [0, 0], and
    # pushCurrentState writes the same again.
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.8)  # site A state 0
    assert _effective_charge(nb, ctx, 2) == pytest.approx(-0.8)  # site B state 0

    controller.pushCurrentState()

    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.8)
    assert _effective_charge(nb, ctx, 2) == pytest.approx(-0.8)
    assert controller.getStateVector() == [0, 0]  # the bookkeeping is unchanged


def test_push_is_idempotent_without_reparametrization(controller, monkeypatch):
    updates = _spy_context_updates(monkeypatch)
    controller.pushCurrentState()
    controller.pushCurrentState()
    assert len(updates) == 0  # updateParametersInContext is never called, even when repeated
    assert _effective_charge(controller.nonbondedForce, controller.context, 0) == pytest.approx(-0.8)


# Restoring after an external change of the Context

def test_set_state_vector_overwrites_external_changes(controller):
    nb, ctx = controller.nonbondedForce, controller.context
    controller.pushCurrentState()                 # context in state [0, 0]
    snapshot = controller.getStateVector()        # [0, 0]

    # Imitate a half-finished NCMC switch. An external writer changes the global parameter of a site
    # without updating currentState. The bookkeeping still reads [0, 0], but in the Context site A
    # is in state 1.
    ctx.setParameter(controller._lambdas.globalName(0, 1), 1.0)
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.3)

    # Restore. A revert that skips unchanged sites would do nothing here, because the bookkeeping
    # already equals the snapshot. The changed global parameter would stay. setStateVector must
    # force site A back to state 0.
    controller.setStateVector(snapshot)

    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.8)


def test_push_overwrites_external_changes(controller):
    nb, ctx = controller.nonbondedForce, controller.context
    controller.pushCurrentState()                 # the context is now in state [0, 0]

    ctx.setParameter(controller._lambdas.globalName(1, 2), 1.0)   # set site B to state 2 in the context only
    assert _effective_charge(nb, ctx, 3) == pytest.approx(-0.3)    # OE2 in tautomer state 2 of site B

    controller.pushCurrentState()

    assert _effective_charge(nb, ctx, 3) == pytest.approx(-0.8)


def test_snapshot_restore_round_trip(controller):
    nb, ctx = controller.nonbondedForce, controller.context
    controller.pushCurrentState()            # set [0, 0] in the context
    snapshot = controller.getStateVector()

    controller.setStateVector([1, 2])        # switch to other states
    assert controller.getStateVector() == [1, 2]
    assert _effective_charge(nb, ctx, 3) == pytest.approx(-0.3)  # OE2 in state 2 of site B

    controller.setStateVector(snapshot)      # restore
    assert controller.getStateVector() == [0, 0]
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.8)
    assert _effective_charge(nb, ctx, 3) == pytest.approx(-0.8)

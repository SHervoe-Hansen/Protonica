import copy
import pickle
from dataclasses import replace

import numpy as np
import pytest

from protonica.titration_data import (AngleTerm, Atom, BondTerm, CMAPTerm, ExceptionParams, NonBondedParams, ProtonationState,
                                      TitrationSite, TorsionTerm)


@pytest.fixture
def site() -> TitrationSite:
    # Mock titration site with two protonation states.
    # Added "index" to the mock atoms since the modeller normally assigns them.
    state0 = ProtonationState(
        atoms=[
            Atom(name="A", index=0, nonbondedParams=NonBondedParams(charge=0.0, sigma=1.0, epsilon=0.0)),
            Atom(name="B", index=1, nonbondedParams=NonBondedParams(charge=0.1, sigma=1.0, epsilon=0.0)),
            Atom(name="C", index=2, nonbondedParams=NonBondedParams(charge=-0.1, sigma=1.0, epsilon=0.0))],
        referenceEnergy=0.0,
        protonCount=0
    )
    state1 = ProtonationState(
        atoms=[
            Atom(name="A", index=0, nonbondedParams=NonBondedParams(charge=0.1, sigma=1.0, epsilon=0.0)),
            Atom(name="B", index=1, nonbondedParams=NonBondedParams(charge=0.2, sigma=1.0, epsilon=0.0)),
            Atom(name="C", index=2, nonbondedParams=NonBondedParams(charge=-0.2, sigma=1.0, epsilon=0.0))],
        referenceEnergy=1.0,
        protonCount=1
    )

    # Notice: atom_indices and atomNames are removed from the constructor
    # as they are now derived dynamically by the dataclass methods!
    site = TitrationSite(
        residueIndex=0,
        residueName="TEST",
        protonationStates=[state0, state1],
        currentState=0
    )
    return site


def test_tiration_site(site: TitrationSite):
    # Test if atom index is correctly set using the new getter method
    for state in site.protonationStates:
        assert len(site.getAtomIndices()) == len(state.atoms)

    truth_0 = [0.0, 0.1, -0.1]
    truth_1 = [0.1, 0.2, -0.2]

    # Replaced map() with direct list evaluations for Python 3 assertions
    charges_0 = [atom.nonbondedParams.charge for atom in site.protonationStates[0].atoms]
    charges_1 = [atom.nonbondedParams.charge for atom in site.protonationStates[1].atoms]

    assert charges_0 == truth_0
    assert charges_1 == truth_1

    # Test if NonBondedParams are correctly set
    truth_sigma = [1.0, 1.0, 1.0]
    truth_epsilon = [0.0, 0.0, 0.0]

    sigmas_0 = [atom.nonbondedParams.sigma for atom in site.protonationStates[0].atoms]
    epsilons_0 = [atom.nonbondedParams.epsilon for atom in site.protonationStates[0].atoms]

    assert sigmas_0 == truth_sigma
    assert epsilons_0 == truth_epsilon


# =========================================================
# ProtonationState / TitrationSite accessors
# =========================================================

def test_protonation_state_get_atom_names(site: TitrationSite):
    assert site.protonationStates[0].getAtomNames() == ["A", "B", "C"]


def test_titration_site_atom_names_and_indices(site: TitrationSite):
    assert site.getAtomNames() == ["A", "B", "C"]
    assert site.getAtomIndices() == [0, 1, 2]


def test_titration_site_atom_names_empty_when_no_states():
    empty = TitrationSite(residueIndex=0, residueName="TEST", protonationStates=[])
    assert empty.getAtomNames() == []
    assert empty.getAtomIndices() == []


def test_get_titratable_hydrogens_flags_toggling_hydrogens_only():
    # A titratable proton must (a) toggle between zero and non-zero charge across states AND (b) be a
    # hydrogen by name. "HD1" toggles and is a hydrogen -> returned. "OD1" also drops to 0.0 here but
    # is a heavy atom -> excluded (a heavy atom reaching zero charge must not be mistaken for a
    # titratable proton). "HG" is a hydrogen but never toggles -> excluded.
    def _atom(name, charge):
        return Atom(name=name, index=0, nonbondedParams=NonBondedParams(charge=charge, sigma=1.0, epsilon=0.0))

    protonated = ProtonationState(atoms=[_atom("HD1", 0.4), _atom("OD1", -0.6), _atom("HG", 0.3)],
                                  protonCount=1)
    deprotonated = ProtonationState(atoms=[_atom("HD1", 0.0), _atom("OD1", 0.0), _atom("HG", 0.3)],
                                    protonCount=0)
    site = TitrationSite(residueIndex=0, residueName="TEST",
                         protonationStates=[protonated, deprotonated], currentState=0)
    assert site.getTitratableHydrogens() == ["HD1"]


def test_state_accessors(site: TitrationSite):
    assert site.getNumStates() == 2
    assert site.getCurrentStateIndex() == 0
    assert site.getCurrentState() is site.protonationStates[0]
    assert site.getState(1) is site.protonationStates[1]


def test_get_random_state_returns_a_different_state(site: TitrationSite):
    # With two states and currentState=0, the only alternative is state 1.
    chosen = site.getRandomState(np.random.default_rng(0))
    assert chosen is site.protonationStates[1]


def test_get_random_state_without_rng_builds_a_default(site: TitrationSite):
    # Called with no rng argument, the method must build a default generator internally (the
    # rng-is-None branch). With only two states the alternative is deterministic (state 1), so the
    # assertion holds regardless of the default generator's draw.
    assert site.getRandomState() is site.protonationStates[1]


def test_get_random_state_requires_two_states():
    single = TitrationSite(
        residueIndex=0,
        residueName="TEST",
        protonationStates=[ProtonationState(atoms=[], referenceEnergy=0.0, protonCount=0)],
    )
    with pytest.raises(ValueError):
        single.getRandomState()


def test_get_random_state_never_returns_current_with_many_states():
    # With >2 states the alternative is drawn at random; it must never be the current one.
    states = [ProtonationState(atoms=[], referenceEnergy=float(i), protonCount=i)
              for i in range(4)]
    site = TitrationSite(residueIndex=0, residueName="T",
                         protonationStates=states, currentState=2)
    rng = np.random.default_rng(1)
    drawn = {site.getRandomState(rng).protonCount for _ in range(60)}
    assert 2 not in drawn                 # current state (protonCount=2) never chosen
    assert drawn == {0, 1, 3}             # every other state is reachable


def test_a_state_keeps_in_tuples_what_it_is_given_in_lists():
    # (A list could be changed afterwards, by whoever has it.)
    atoms, map_ = [Atom("A", 0), Atom("B", 1)], [0.0] * 4
    state = ProtonationState(atoms=atoms, exceptions=[ExceptionParams(0)], bonds=[BondTerm(["A", "B"], 0.1, 1.0)],
                             angles=[AngleTerm(["A", "B", "C"], 2.0, 1.0)], torsions=[TorsionTerm(["A", "B", "C", "D"], 2, 0.0, 1.0)],
                             cmap=CMAPTerm(["A"] * 8, 2, map_))
    atoms.pop()
    map_[0] = 1.0
    assert state.atoms == (Atom("A", 0), Atom("B", 1)) and state.getAtomNames() == ["A", "B"]
    assert state.cmap.energies == (0.0,) * 4 and state.cmap.atoms == ("A",) * 8
    assert state.bonds[0].atoms == ("A", "B") and state.angles[0].atoms == ("A", "B", "C") and state.torsions[0].atoms == ("A", "B", "C", "D")
    assert all(isinstance(one, tuple) for one in (state.exceptions, state.bonds, state.angles, state.torsions))
    # Another one that differs in something, and copies in every way, are states like it.
    other = replace(state, protonCount=1)
    assert other.protonCount == 1 and other.atoms is state.atoms and state.protonCount == 0
    assert copy.deepcopy(state) == state == pickle.loads(pickle.dumps(state)) and hash(copy.copy(state)) == hash(state)

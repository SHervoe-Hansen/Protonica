import copy
import pickle
from dataclasses import replace

import numpy as np
import pytest

from protonica.titration_data import (AngleTerm, Atom, BondTerm, CMAPTerm, ExceptionParams, NonBondedParams, ProtonationState,
                                      TitrationSite, TorsionTerm)


@pytest.fixture
def site() -> TitrationSite:
    # Mock titration site with two protonation states. The mock atoms have an "index", which the
    # modeller normally assigns.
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

    # The constructor takes no atom indices or atom names. The methods of the dataclass derive them.
    site = TitrationSite(
        residueIndex=0,
        residueName="TEST",
        protonationStates=[state0, state1],
        currentState=0
    )
    return site


def test_titration_site_keeps_state_parameters(site: TitrationSite):
    # the atom indices are returned for every atom of each state
    for state in site.protonationStates:
        assert len(site.getAtomIndices()) == len(state.atoms)

    truth_0 = [0.0, 0.1, -0.1]
    truth_1 = [0.1, 0.2, -0.2]

    # charges of the atoms in both states
    charges_0 = [atom.nonbondedParams.charge for atom in site.protonationStates[0].atoms]
    charges_1 = [atom.nonbondedParams.charge for atom in site.protonationStates[1].atoms]

    assert charges_0 == truth_0
    assert charges_1 == truth_1

    # the NonBondedParams are set correctly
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
    # A titratable proton must change between zero and non-zero charge across the states and must be
    # a hydrogen by name. "HD1" does both, so it is returned. "OD1" also drops to 0.0 here, but it
    # is a heavy atom and must not be taken for a titratable proton. "HG" is a hydrogen that never
    # changes, so it is excluded.
    def _atom(name, charge):
        return Atom(name=name, index=0, nonbondedParams=NonBondedParams(charge=charge, sigma=1.0, epsilon=0.0))

    protonated = ProtonationState(atoms=[_atom("HD1", 0.4), _atom("OD1", -0.6), _atom("HG", 0.3)],
                                  protonCount=1)
    deprotonated = ProtonationState(atoms=[_atom("HD1", 0.0), _atom("OD1", 0.0), _atom("HG", 0.3)],
                                    protonCount=0)
    site = TitrationSite(residueIndex=0, residueName="TEST",
                         protonationStates=[protonated, deprotonated], currentState=0)
    assert site.getTitratableHydrogens() == ["HD1"]


def test_site_state_accessors_return_current_state(site: TitrationSite):
    assert site.getNumStates() == 2
    assert site.getCurrentStateIndex() == 0
    assert site.getCurrentState() is site.protonationStates[0]
    assert site.getState(1) is site.protonationStates[1]


def test_get_random_state_returns_a_different_state(site: TitrationSite):
    # With two states and currentState=0, the only alternative is state 1.
    chosen = site.getRandomState(np.random.default_rng(0))
    assert chosen is site.protonationStates[1]


def test_get_random_state_works_without_rng(site: TitrationSite):
    # Without an rng argument, the method must create a default generator. With only two states the
    # alternative is always state 1, whatever the generator draws.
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
    # With more than 2 states the alternative is random, but it must never be the current state.
    states = [ProtonationState(atoms=[], referenceEnergy=float(i), protonCount=i)
              for i in range(4)]
    site = TitrationSite(residueIndex=0, residueName="T",
                         protonationStates=states, currentState=2)
    rng = np.random.default_rng(1)
    drawn = {site.getRandomState(rng).protonCount for _ in range(60)}
    assert 2 not in drawn                 # current state (protonCount=2) never chosen
    assert drawn == {0, 1, 3}             # every other state is reachable


def test_state_converts_lists_to_tuples():
    # A list could be changed afterwards by the code that passed it in.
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
    # A state with a changed field can be made with replace(), and every kind of copy equals the
    # original.
    other = replace(state, protonCount=1)
    assert other.protonCount == 1 and other.atoms is state.atoms and state.protonCount == 0
    assert copy.deepcopy(state) == state == pickle.loads(pickle.dumps(state)) and hash(copy.copy(state)) == hash(state)

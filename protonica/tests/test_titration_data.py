import numpy as np
import pytest

from protonica.titration_data import TitrationData, TitrationSite, ProtonationState, Atom, NonBondedParams


@pytest.fixture
def site() -> TitrationSite:
    # Mock titration site with two protonation states.
    # Added "index" to the mock atoms since the builder normally assigns them.
    state0 = ProtonationState(
        atoms=[
            Atom(name="A", index=0, nonbonded_params=NonBondedParams(charge=0.0, sigma=1.0, epsilon=0.0)),
            Atom(name="B", index=1, nonbonded_params=NonBondedParams(charge=0.1, sigma=1.0, epsilon=0.0)),
            Atom(name="C", index=2, nonbonded_params=NonBondedParams(charge=-0.1, sigma=1.0, epsilon=0.0))],
        reference_energy=0.0,
        proton_count=0
    )
    state1 = ProtonationState(
        atoms=[
            Atom(name="A", index=0, nonbonded_params=NonBondedParams(charge=0.1, sigma=1.0, epsilon=0.0)),
            Atom(name="B", index=1, nonbonded_params=NonBondedParams(charge=0.2, sigma=1.0, epsilon=0.0)),
            Atom(name="C", index=2, nonbonded_params=NonBondedParams(charge=-0.2, sigma=1.0, epsilon=0.0))],
        reference_energy=1.0,
        proton_count=1
    )

    # Notice: atom_indices and atom_names are removed from the constructor
    # as they are now derived dynamically by the dataclass methods!
    site = TitrationSite(
        residue_index=0,
        residue_name="TEST",
        protonation_states=[state0, state1],
        current_state=0
    )
    return site


def test_tiration_site(site: TitrationSite):
    # Test if atom index is correctly set using the new getter method
    for state in site.protonation_states:
        assert len(site.getAtomIndices()) == len(state.atoms)

    truth_0 = [0.0, 0.1, -0.1]
    truth_1 = [0.1, 0.2, -0.2]

    # Replaced map() with direct list evaluations for Python 3 assertions
    charges_0 = [atom.nonbonded_params.charge for atom in site.protonation_states[0].atoms]
    charges_1 = [atom.nonbonded_params.charge for atom in site.protonation_states[1].atoms]

    assert charges_0 == truth_0
    assert charges_1 == truth_1

    # Test if NonBondedParams are correctly set
    truth_sigma = [1.0, 1.0, 1.0]
    truth_epsilon = [0.0, 0.0, 0.0]

    sigmas_0 = [atom.nonbonded_params.sigma for atom in site.protonation_states[0].atoms]
    epsilons_0 = [atom.nonbonded_params.epsilon for atom in site.protonation_states[0].atoms]

    assert sigmas_0 == truth_sigma
    assert epsilons_0 == truth_epsilon


# =========================================================
# ProtonationState / TitrationSite accessors
# =========================================================

def test_protonation_state_get_atom_names(site: TitrationSite):
    assert site.protonation_states[0].getAtomNames() == ["A", "B", "C"]


def test_titration_site_atom_names_and_indices(site: TitrationSite):
    assert site.getAtomNames() == ["A", "B", "C"]
    assert site.getAtomIndices() == [0, 1, 2]


def test_titration_site_atom_names_empty_when_no_states():
    empty = TitrationSite(residue_index=0, residue_name="TEST", protonation_states=[])
    assert empty.getAtomNames() == []
    assert empty.getAtomIndices() == []


def test_get_titratable_hydrogens_flags_toggling_hydrogens_only():
    # A titratable proton must (a) toggle between zero and non-zero charge across states AND (b) be a
    # hydrogen by name. "HD1" toggles and is a hydrogen -> returned. "OD1" also drops to 0.0 here but
    # is a heavy atom -> excluded (a heavy atom reaching zero charge must not be mistaken for a
    # titratable proton). "HG" is a hydrogen but never toggles -> excluded.
    def _atom(name, charge):
        return Atom(name=name, index=0, nonbonded_params=NonBondedParams(charge=charge, sigma=1.0, epsilon=0.0))

    protonated = ProtonationState(atoms=[_atom("HD1", 0.4), _atom("OD1", -0.6), _atom("HG", 0.3)],
                                  proton_count=1)
    deprotonated = ProtonationState(atoms=[_atom("HD1", 0.0), _atom("OD1", 0.0), _atom("HG", 0.3)],
                                    proton_count=0)
    site = TitrationSite(residue_index=0, residue_name="TEST",
                         protonation_states=[protonated, deprotonated], current_state=0)
    assert site.getTitratableHydrogens() == ["HD1"]


def test_state_accessors(site: TitrationSite):
    assert site.getNumStates() == 2
    assert site.getCurrentStateIndex() == 0
    assert site.getCurrentState() is site.protonation_states[0]
    assert site.getState(1) is site.protonation_states[1]


def test_get_random_state_returns_a_different_state(site: TitrationSite):
    # With two states and current_state=0, the only alternative is state 1.
    chosen = site.getRandomState(np.random.default_rng(0))
    assert chosen is site.protonation_states[1]


def test_get_random_state_without_rng_builds_a_default(site: TitrationSite):
    # Called with no rng argument, the method must build a default generator internally (the
    # rng-is-None branch). With only two states the alternative is deterministic (state 1), so the
    # assertion holds regardless of the default generator's draw.
    assert site.getRandomState() is site.protonation_states[1]


def test_get_random_state_requires_two_states():
    single = TitrationSite(
        residue_index=0,
        residue_name="TEST",
        protonation_states=[ProtonationState(atoms=[], reference_energy=0.0, proton_count=0)],
    )
    with pytest.raises(ValueError):
        single.getRandomState()


def test_get_random_state_never_returns_current_with_many_states():
    # With >2 states the alternative is drawn at random; it must never be the current one.
    states = [ProtonationState(atoms=[], reference_energy=float(i), proton_count=i)
              for i in range(4)]
    site = TitrationSite(residue_index=0, residue_name="T",
                         protonation_states=states, current_state=2)
    rng = np.random.default_rng(1)
    drawn = {site.getRandomState(rng).proton_count for _ in range(60)}
    assert 2 not in drawn                 # current state (proton_count=2) never chosen
    assert drawn == {0, 1, 3}             # every other state is reachable


def test_repr_contains_identity(site: TitrationSite):
    text = repr(site)
    assert "residue_name='TEST'" in text          # string values are now quoted (repr-correct)
    assert "residue_index=0" in text


# =========================================================
# TitrationData indexed accessors
# =========================================================

def test_titration_data_accessors(site: TitrationSite):
    data = TitrationData([site])
    assert data.getNumSites() == 1
    assert data.getAtomIndices(0) == [0, 1, 2]
    assert data.getCharges(0, 0) == [0.0, 0.1, -0.1]
    assert data.getCharges(0, 1) == [0.1, 0.2, -0.2]
    assert data.getProtonCount(0, 0) == 0
    assert data.getProtonCount(0, 1) == 1


def test_titration_data_get_reference_energy(site: TitrationSite):
    # The per-state reference energy accessor (g_k), indexed by (site, state).
    data = TitrationData([site])
    assert data.getReferenceEnergy(0, 0) == pytest.approx(0.0)   # state0 fixture reference_energy
    assert data.getReferenceEnergy(0, 1) == pytest.approx(1.0)   # state1 fixture reference_energy
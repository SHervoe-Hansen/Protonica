"""
Read and set the protonation states on the simulation, by index or by the name of a form
(``getProtonationStates``, ``setProtonationStates``, ``setProtonationState``,
``TitrationSite.getStateNames``).
"""
import copy
import re

import numpy as np
import pytest
from openmm import app

from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.modeller import CpHModeller
from protonica.titration import assignMacrostates
from protonica.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite
from protonica.tests.test_restart import _energy, _globals, _simulation, _two_acids

FORCE_FIELDS = ("amber10-constph.xml", "ff19SB-constph.xml")

#: The state names of every site that the two force fields titrate, by the key of the site.
NAMES = {
    "AS4": ["ASP"] + 4 * ["ASH"], "GL4": ["GLU"] + 4 * ["GLH"], "HIP": ["HIP", "HID", "HIE"],
    "CYS": ["CYS", "CYM"], "LYS": ["LYS", "LYN"], "TYR": ["TYR", "TYM"],
    "NTERM": ["protonated", "deprotonated"], "NTERM_GLY": ["protonated", "deprotonated"],
    "NTERM_PRO": ["protonated"] + 2 * ["deprotonated"],
    "CTERM": ["deprotonated"] + 4 * ["protonated"], "CTERM_GLY": ["deprotonated"] + 4 * ["protonated"],
    "CTERM_PRO": ["deprotonated"] + 4 * ["protonated"],
    "AP": ["deprotonated", "protonated"], "CP": ["deprotonated", "protonated"],
    "DAP": ["deprotonated", "protonated"], "DCP": ["deprotonated", "protonated"],
    "DG": ["protonated", "deprotonated"], "DT": ["protonated", "deprotonated"],
    "G": ["protonated", "deprotonated"], "U": ["protonated", "deprotonated"],
}


def _site(forcefield, template, currentState=0):
    return TitrationSite(residueIndex=7, residueName=template, currentState=currentState,
                         protonationStates=forcefield.getResidueStates(template),
                         family=forcefield.getResidueFamily(template))


def _held(state):
    """Return the hydrogens of a state, meaning those with a charge."""
    return [a.name for a in state.atoms if a.name.lstrip("0123456789").startswith("H") and a.nonbondedParams.charge]


# ---------------------------------------------------------------------------
# Names of the states of a site
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", FORCE_FIELDS)
def test_state_names_of_shipped_templates_match(name):
    forcefield = CpHForceField(name)
    for template in forcefield.protonationStates:
        site = _site(forcefield, template)
        assert site.getStateNames() == NAMES[site.referenceKey], template


@pytest.mark.parametrize("entries, forms", [
    ({"AS4": {"default": 3.9, "HD11": 4.5}}, 3), ({"HIP": {"default": 6.5}}, 2)], ids=["AS4", "HIP"])
def test_state_names_do_not_depend_on_grouping(entries, forms):
    # If one of the four placements has its own pKa, it is a separate form. A histidine with the
    # same pKa for both protons has its two tautomers in one form. An acid is still ASH, and a
    # histidine HID or HIE.
    (key, pKas), = entries.items()
    site = _site(CpHForceField("amber10-constph.xml"), key)
    assert site.getStateNames() == NAMES[key]
    assignMacrostates([site], {"residues": {key: pKas}})
    assert len({state.macrostate for state in site.protonationStates}) == forms
    assert site.getStateNames() == NAMES[key]


def test_side_chain_with_custom_key_keeps_names():
    # The pKa is looked up under `family`, and a script may set it for a single residue.
    site = _site(CpHForceField("amber10-constph.xml"), "GL4")
    site.family = "GLU35"
    assert site.getStateNames() == NAMES["GL4"]


def test_state_protons_match_amber_residue_of_same_name():
    amber = app.ForceField("amber10.xml")._templates
    forcefield = CpHForceField("amber10-constph.xml")
    compared = set()
    for template in ("AS4", "GL4", "HIP", "CYS", "LYS", "TYR"):
        site = _site(forcefield, template)
        for state, name in zip(site.protonationStates, site.getStateNames()):
            if name in amber:                                       # Amber has no residue TYM
                theirs = [a.name for a in amber[name].atoms if a.element is app.element.hydrogen]
                assert len(_held(state)) == len(theirs), name
                if template == "HIP":
                    assert set(_held(state)) == set(theirs), name
                compared.add(name)
    assert compared == {"ASP", "ASH", "GLU", "GLH", "HIP", "HID", "HIE", "CYS", "CYM", "LYS", "LYN", "TYR"}


def test_multi_proton_states_are_named_by_protons():
    def state(*held):
        return ProtonationState(atoms=[Atom(name, k, NonBondedParams(0.4 if name in held else 0.0, 0.3, 0.1))
                                       for k, name in enumerate(("HA1", "HA2"))], protonCount=len(held))
    site = TitrationSite(0, "DIP", [state("HA2", "HA1"), state("HA1"), state("HA2"), state()])
    assert site.getStateNames() == ["HA1+HA2", "HA1", "HA2", "deprotonated"]
    assert [site.getStateIndex(name) for name in site.getStateNames()] == [0, 1, 2, 3]
    assert site.getStateIndex("protonated") == 0
    # There are two positions for one proton and never none, so the number of protons cannot
    # distinguish the two states.
    pair = TitrationSite(0, "PAIR", [state("HA1"), state("HA2")])
    assert pair.getStateNames() == ["HA1", "HA2"]
    with pytest.raises(ValueError, match=r"PAIR \(residue index 0\) has several names for its protonated form: HA1, HA2\. Give one of these "
                                         r"names\."):
        pair.getStateIndex("protonated")


@pytest.mark.parametrize("name", FORCE_FIELDS)
def test_name_lookup_prefers_current_state_else_first(name):
    acid = _site(CpHForceField(name), "GL4")
    assert acid.getStateIndex("GLH") == 1 and acid.getStateIndex("GLU") == 0
    acid.currentState = 3                                           # another placement of the proton
    assert acid.getStateIndex("GLH") == acid.getStateIndex("protonated") == 3
    assert acid.getStateIndex("GLU") == acid.getStateIndex("deprotonated") == 0


def test_sites_accept_unambiguous_protonation_words():
    forcefield = CpHForceField("ff19SB-constph.xml")
    for template, protonated, deprotonated in (("AS4", 1, 0), ("LYS", 0, 1), ("CALA4", 1, 0), ("NPRO", 0, 1)):
        site = _site(forcefield, template)
        assert site.getStateIndex("protonated") == protonated, template
        assert site.getStateIndex("deprotonated") == deprotonated, template
    histidine = _site(forcefield, "HIP")
    assert histidine.getStateIndex("protonated") == 0
    with pytest.raises(ValueError, match=r"HIP \(residue index 7\) has several names for its deprotonated form: HID, HIE\. Give one of these "
                                         r"names\."):
        histidine.getStateIndex("deprotonated")


@pytest.mark.parametrize("state, error, message", [
    ("HIE", ValueError, r"AS4 \(residue index 7\) has no protonation state named 'HIE'\. The names of its states are ASP, ASH\."),
    ("ash", ValueError, "no protonation state named 'ash'"),
    (5, ValueError, r"AS4 \(residue index 7\) has no protonation state 5\. It has 5 states, counted from 0\."),
    (-1, ValueError, "no protonation state -1"),
    (True, TypeError, "by its index or its name, not as True"),
    (1.0, TypeError, r"by its index or its name, not as 1\.0"),
    (None, TypeError, "by its index or its name, not as None"),
])
def test_invalid_state_of_site_is_refused(state, error, message):
    with pytest.raises(error, match=message):
        _site(CpHForceField("amber10-constph.xml"), "AS4").getStateIndex(state)


def test_site_repr_is_one_line():
    forcefield = CpHForceField("ff19SB-constph.xml")
    assert repr(_site(forcefield, "AS4", 2)) == "<TitrationSite AS4 (residue index 7): state 2 (ASH) of 5>"
    assert repr(_site(forcefield, "NALA")) == "<TitrationSite NALA (residue index 7): state 0 (protonated) of 2>"
    assert repr(TitrationSite(3, "X", [])) == "<TitrationSite X (residue index 3): state 0 of 0>"


@pytest.mark.parametrize("chain, code, label", [
    ("A", " ", "AS4 52 of chain A (index 1)"),
    ("A", "B", "AS4 52B of chain A (index 1)"),
    (" ", " ", "AS4 52 (index 1)"),
])
def test_site_is_identified_by_residue_number(chain, code, label):
    """A user knows a residue by its number in the PDB file.

    Its index in the topology counts from 0 over all chains. It is a different number and is given
    in parentheses."""
    pdb = app.PDBFile(str(DATA_DIR / "pdbs" / "ACE-ASP-NME.pdb"))
    for residue in pdb.topology.residues():
        residue.id, residue.insertionCode, residue.chain.id = str(51 + residue.index), code, chain
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller.addTitratableHydrogens(CpHForceField("amber10-constph.xml"))
    (site,) = modeller.getTitrationSites()
    assert site.label == label
    assert repr(site) == f"<TitrationSite {label}: state 0 (ASP) of 5>"
    with pytest.raises(ValueError, match=re.escape(f"{label} has no protonation state named 'HIE'")):
        site.getStateIndex("HIE")


# ---------------------------------------------------------------------------
# The simulation
# ---------------------------------------------------------------------------

def test_states_are_read_as_indices_or_names():
    simulation = _simulation(states=[1, 2])
    assert simulation.getProtonationStates() == [1, 2]
    assert simulation.getProtonationStates(asNames=True) == ["ASH", "HIE"]
    # The returned list is a copy, so writing into it sets nothing.
    simulation.getProtonationStates()[0] = 0
    assert [site.currentState for site in simulation.titrationSites] == [1, 2]


@pytest.mark.parametrize("states", [[1, 2], ["ASH", "HIE"], ("protonated", 2), np.array([1, 2]), iter([1, "HIE"])])
def test_setting_all_states_updates_simulation_and_context(states):
    simulation = _simulation()
    built = _simulation(states=[1, 2])                              # the states correspond to those given when it was built
    before = simulation.context.getState(getPositions=True, getVelocities=True)
    simulation.titration.numAttempts = 3
    simulation.setProtonationStates(states)
    assert simulation.getProtonationStates() == [1, 2]
    assert all(type(state) is int for state in simulation.getProtonationStates())
    assert _globals(simulation) == _globals(built)
    assert _energy(simulation) == pytest.approx(_energy(built), rel=1e-12)
    after = simulation.context.getState(getPositions=True, getVelocities=True)
    assert np.array_equal(after.getPositions(asNumpy=True)._value, before.getPositions(asNumpy=True)._value)
    assert np.array_equal(after.getVelocities(asNumpy=True)._value, before.getVelocities(asNumpy=True)._value)
    assert simulation.currentStep == 0 and simulation.getTitrationStatistics().numAttempts == 3


def test_site_is_set_by_index_or_object():
    simulation = _simulation()
    acid, histidine = simulation.titrationSites
    simulation.setProtonationState(1, "HID")
    assert simulation.getProtonationStates() == simulation.protonation.getContextStateVector() == [0, 1]
    simulation.setProtonationState(acid, "protonated")
    assert simulation.getProtonationStates() == simulation.protonation.getContextStateVector() == [1, 1]
    simulation.setProtonationState(np.int64(1), np.int64(2))
    assert simulation.getProtonationStates(asNames=True) == ["ASH", "HIE"]
    simulation.setProtonationState(histidine, "HIP")
    assert simulation.getProtonationStates() == [1, 0]


@pytest.mark.parametrize("states, error, message", [
    ([1], ValueError, "1 states were given for 2 titration sites"),
    ([1, "HIP", 0], ValueError, "3 states were given for 2 titration sites"),
    (["ASH", "GLH"], ValueError, r"HIP \(residue index 1\) has no protonation state named 'GLH'\. The names of its states are HIP, HID, HIE"),
    ([1, 3], ValueError, r"HIP \(residue index 1\) has no protonation state 3"),
    ([True, 1], TypeError, "not as True"),
    ("AH", TypeError, "a list with one entry for each of the 2 sites, not 'AH'"),
    ({0: 1, 1: 2}, TypeError, r"setProtonationState\(site, state\) to set a single one"),
    ({1, 2}, TypeError, "a list with one entry"),
    (1, TypeError, "not iterable"),
])
def test_invalid_state_in_list_sets_none(states, error, message):
    simulation = _simulation(states=[0, 1])
    with pytest.raises(error, match=message):
        simulation.setProtonationStates(states)
    assert simulation.getProtonationStates() == simulation.protonation.getContextStateVector() == [0, 1]


@pytest.mark.parametrize("site, error, message", [
    (2, ValueError, r"no titration site 2\. The simulation has 2 sites, counted from 0 \(simulation\.titrationSites\)"),
    (-1, ValueError, "no titration site -1"),
    (True, TypeError, r"by its index in simulation\.titrationSites or as one of these objects, not as True"),
    ("HIP", TypeError, "not as 'HIP'"),
    (1.0, TypeError, r"not as 1\.0"),
])
def test_invalid_site_is_refused(site, error, message):
    simulation = _simulation()
    with pytest.raises(error, match=message):
        simulation.setProtonationState(site, 1)
    assert simulation.getProtonationStates() == [0, 0]


def test_site_of_another_simulation_is_refused():
    simulation, other = _simulation(), _simulation()
    for site in (other.titrationSites[1], copy.deepcopy(simulation.titrationSites[1])):
        with pytest.raises(ValueError, match=r"<TitrationSite HIP \(residue index 1\): state 0 \(HIP\) of 3> is not one of the titrationSites of "
                                             r"this simulation"):
            simulation.setProtonationState(site, "HID")
    assert simulation.getProtonationStates() == other.getProtonationStates() == [0, 0]


def test_set_protonation_state_writes_only_that_site():
    # The first and second sites are put into their other states in the Context by other code.
    simulation = _two_acids()
    elsewhere = _two_acids()
    elsewhere.setProtonationStates([1, 1])
    simulation.context.setState(elsewhere.context.getState(getPositions=True, getVelocities=True, getParameters=True))
    assert simulation.getProtonationStates() == [0, 0]
    assert simulation.protonation.getContextStateVector() == [1, 1]
    simulation.setProtonationState(0, "ASP")
    assert simulation.protonation.getContextStateVector() == [0, 1]
    # The second state was not set by the simulation. The next run warns about this before it
    # restores it.
    with pytest.warns(UserWarning, match=r"The Context has the protonation states \[0, 1\]"):
        simulation.run(0)
    assert simulation.protonation.getContextStateVector() == [0, 0]
    # Setting the states of all sites with a list leaves nothing to warn about.
    simulation.context.setState(elsewhere.context.getState(getPositions=True, getVelocities=True, getParameters=True))
    simulation.setProtonationStates([0, 0])
    simulation.run(0)
    assert simulation.protonation.getContextStateVector() == [0, 0]

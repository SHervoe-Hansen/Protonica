"""
The protonation states of a simulation, read and set on the simulation itself, by index or by the name
of a form (``getProtonationStates``, ``setProtonationStates``, ``setProtonationState``,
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

#: The names of the states of every site the two force fields titrate, by the key of the site.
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
    """The hydrogens a state has: those with a charge."""
    return [a.name for a in state.atoms if a.name.lstrip("0123456789").startswith("H") and a.nonbondedParams.charge]


# ---------------------------------------------------------------------------
# The names of the states of a site
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", FORCE_FIELDS)
def test_the_states_of_every_shipped_template_have_their_names(name):
    forcefield = CpHForceField(name)
    for template in forcefield.protonationStates:
        site = _site(forcefield, template)
        assert site.getStateNames() == NAMES[site.referenceKey], template


@pytest.mark.parametrize("entries, forms", [
    ({"AS4": {"default": 3.9, "HD11": 4.5}}, 3), ({"HIP": {"default": 6.5}}, 2)], ids=["AS4", "HIP"])
def test_the_names_are_those_of_the_template_whatever_the_moves_take_for_one_form(entries, forms):
    # One of the four placements with a pKa of its own is a form of its own, and a histidine with one pKa
    # for both protons has its two tautomers in one. An acid is ASH, and a histidine HID or HIE, all the same.
    (key, pKas), = entries.items()
    site = _site(CpHForceField("amber10-constph.xml"), key)
    assert site.getStateNames() == NAMES[key]
    assignMacrostates([site], {"residues": {key: pKas}})
    assert len({state.macrostate for state in site.protonationStates}) == forms
    assert site.getStateNames() == NAMES[key]


def test_a_side_chain_has_its_names_under_a_key_of_its_own():
    # `family` is what the pKa is looked up under, and a script may set it for one residue of many.
    site = _site(CpHForceField("amber10-constph.xml"), "GL4")
    site.family = "GLU35"
    assert site.getStateNames() == NAMES["GL4"]


def test_a_form_has_the_protons_of_the_residue_amber_calls_by_that_name():
    amber = app.ForceField("amber10.xml")._templates
    forcefield = CpHForceField("amber10-constph.xml")
    compared = set()
    for template in ("AS4", "GL4", "HIP", "CYS", "LYS", "TYR"):
        site = _site(forcefield, template)
        for state, name in zip(site.protonationStates, site.getStateNames()):
            if name in amber:                                       # (AMBER has no residue TYM)
                theirs = [a.name for a in amber[name].atoms if a.element is app.element.hydrogen]
                assert len(_held(state)) == len(theirs), name
                if template == "HIP":
                    assert set(_held(state)) == set(theirs), name
                compared.add(name)
    assert compared == {"ASP", "ASH", "GLU", "GLH", "HIP", "HID", "HIE", "CYS", "CYM", "LYS", "LYN", "TYR"}


def test_states_with_more_than_two_numbers_of_protons_are_named_by_the_protons_they_hold():
    def state(*held):
        return ProtonationState(atoms=[Atom(name, k, NonBondedParams(0.4 if name in held else 0.0, 0.3, 0.1))
                                       for k, name in enumerate(("HA1", "HA2"))], protonCount=len(held))
    site = TitrationSite(0, "DIP", [state("HA2", "HA1"), state("HA1"), state("HA2"), state()])
    assert site.getStateNames() == ["HA1+HA2", "HA1", "HA2", "deprotonated"]
    assert [site.getStateIndex(name) for name in site.getStateNames()] == [0, 1, 2, 3]
    assert site.getStateIndex("protonated") == 0
    # two places for one proton, and never none: the number of protons tells the two apart no more
    pair = TitrationSite(0, "PAIR", [state("HA1"), state("HA2")])
    assert pair.getStateNames() == ["HA1", "HA2"]
    with pytest.raises(ValueError, match=r"PAIR \(residue index 0\) is protonated as HA1 and as HA2\. Give one of these names\."):
        pair.getStateIndex("protonated")


@pytest.mark.parametrize("name", FORCE_FIELDS)
def test_a_name_gives_the_state_the_site_is_in_or_else_the_first_that_has_it(name):
    acid = _site(CpHForceField(name), "GL4")
    assert acid.getStateIndex("GLH") == 1 and acid.getStateIndex("GLU") == 0
    acid.currentState = 3                                           # another placement of the proton
    assert acid.getStateIndex("GLH") == acid.getStateIndex("protonated") == 3
    assert acid.getStateIndex("GLU") == acid.getStateIndex("deprotonated") == 0


def test_every_site_takes_protonated_and_deprotonated_where_they_say_one_name():
    forcefield = CpHForceField("ff19SB-constph.xml")
    for template, protonated, deprotonated in (("AS4", 1, 0), ("LYS", 0, 1), ("CALA4", 1, 0), ("NPRO", 0, 1)):
        site = _site(forcefield, template)
        assert site.getStateIndex("protonated") == protonated, template
        assert site.getStateIndex("deprotonated") == deprotonated, template
    histidine = _site(forcefield, "HIP")
    assert histidine.getStateIndex("protonated") == 0
    with pytest.raises(ValueError, match=r"HIP \(residue index 7\) is deprotonated as HID and as HIE\. Give one of these "
                                         r"names\."):
        histidine.getStateIndex("deprotonated")


@pytest.mark.parametrize("state, error, message", [
    ("HIE", ValueError, r"AS4 \(residue index 7\) has no protonation state named 'HIE'; its states are named ASP, ASH\."),
    ("ash", ValueError, "no protonation state named 'ash'"),
    (5, ValueError, r"AS4 \(residue index 7\) has no protonation state 5; it has 5, counted from 0\."),
    (-1, ValueError, "no protonation state -1"),
    (True, TypeError, "by its index or by its name, not by True"),
    (1.0, TypeError, "by its index or by its name, not by 1.0"),
    (None, TypeError, "by its index or by its name, not by None"),
])
def test_what_is_no_state_of_a_site_is_refused(state, error, message):
    with pytest.raises(error, match=message):
        _site(CpHForceField("amber10-constph.xml"), "AS4").getStateIndex(state)


def test_a_site_prints_as_one_line():
    forcefield = CpHForceField("ff19SB-constph.xml")
    assert repr(_site(forcefield, "AS4", 2)) == "<TitrationSite AS4 (residue index 7): state 2 (ASH) of 5>"
    assert repr(_site(forcefield, "NALA")) == "<TitrationSite NALA (residue index 7): state 0 (protonated) of 2>"
    assert repr(TitrationSite(3, "X", [])) == "<TitrationSite X (residue index 3): state 0 of 0>"


@pytest.mark.parametrize("chain, code, label", [
    ("A", " ", "AS4 52 of chain A (index 1)"),
    ("A", "B", "AS4 52B of chain A (index 1)"),
    (" ", " ", "AS4 52 (index 1)"),
])
def test_a_site_goes_by_the_number_of_its_residue(chain, code, label):
    """A user knows a residue by the number it has in the PDB file. Its index in the topology, which counts
    from 0 over all chains, is another number and stands in brackets."""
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

def test_the_states_are_read_by_index_or_by_name():
    simulation = _simulation(states=[1, 2])
    assert simulation.getProtonationStates() == [1, 2]
    assert simulation.getProtonationStates(asNames=True) == ["ASH", "HIE"]
    # A list of its own: nothing is set by writing into it.
    simulation.getProtonationStates()[0] = 0
    assert [site.currentState for site in simulation.titrationSites] == [1, 2]


@pytest.mark.parametrize("states", [[1, 2], ["ASH", "HIE"], ("protonated", 2), np.array([1, 2]), iter([1, "HIE"])])
def test_the_states_of_all_sites_are_set_in_the_simulation_and_in_the_context(states):
    simulation = _simulation()
    built = _simulation(states=[1, 2])                              # what the states come to: built in them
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


def test_one_site_is_set_by_its_index_or_by_itself():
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
    (["ASH", "GLH"], ValueError, r"HIP \(residue index 1\) has no protonation state named 'GLH'; its states are named HIP, HID, HIE"),
    ([1, 3], ValueError, r"HIP \(residue index 1\) has no protonation state 3"),
    ([True, 1], TypeError, "not by True"),
    ("AH", TypeError, r"a list with one entry for each of the 2 sites, not as 'AH'"),
    ({0: 1, 1: 2}, TypeError, r"setProtonationState\(site, state\) sets a single one"),
    ({1, 2}, TypeError, "a list with one entry"),
    (1, TypeError, "not iterable"),
])
def test_a_list_of_states_with_one_that_is_refused_sets_none(states, error, message):
    simulation = _simulation(states=[0, 1])
    with pytest.raises(error, match=message):
        simulation.setProtonationStates(states)
    assert simulation.getProtonationStates() == simulation.protonation.getContextStateVector() == [0, 1]


@pytest.mark.parametrize("site, error, message", [
    (2, ValueError, r"no titration site 2: the simulation has 2, counted from 0 \(simulation\.titrationSites\)"),
    (-1, ValueError, "no titration site -1"),
    (True, TypeError, "by its index in simulation.titrationSites, or as one of them, not by True"),
    ("HIP", TypeError, "not by 'HIP'"),
    (1.0, TypeError, "not by 1.0"),
])
def test_what_is_no_site_of_the_simulation_is_refused(site, error, message):
    simulation = _simulation()
    with pytest.raises(error, match=message):
        simulation.setProtonationState(site, 1)
    assert simulation.getProtonationStates() == [0, 0]


def test_a_site_of_another_simulation_is_refused():
    simulation, other = _simulation(), _simulation()
    for site in (other.titrationSites[1], copy.deepcopy(simulation.titrationSites[1])):
        with pytest.raises(ValueError, match=r"<TitrationSite HIP \(residue index 1\): state 0 \(HIP\) of 3> is not one of "
                                             r"this simulation's titrationSites"):
            simulation.setProtonationState(site, "HID")
    assert simulation.getProtonationStates() == other.getProtonationStates() == [0, 0]


def test_a_site_is_written_also_when_the_simulation_has_it_there_and_no_other_is():
    # Something else has put the first site into its other state in the Context, and the second as well.
    simulation = _two_acids()
    elsewhere = _two_acids()
    elsewhere.setProtonationStates([1, 1])
    simulation.context.setState(elsewhere.context.getState(getPositions=True, getVelocities=True, getParameters=True))
    assert simulation.getProtonationStates() == [0, 0]
    assert simulation.protonation.getContextStateVector() == [1, 1]
    simulation.setProtonationState(0, "ASP")
    assert simulation.protonation.getContextStateVector() == [0, 1]
    # The second was not set by the simulation, and the next run says so before it puts it back.
    with pytest.warns(UserWarning, match=r"The Context holds the protonation states \[0, 1\]"):
        simulation.run(0)
    assert simulation.protonation.getContextStateVector() == [0, 0]
    # A list for all the sites leaves nothing to be warned of.
    simulation.context.setState(elsewhere.context.getState(getPositions=True, getVelocities=True, getParameters=True))
    simulation.setProtonationStates([0, 0])
    simulation.run(0)
    assert simulation.protonation.getContextStateVector() == [0, 0]

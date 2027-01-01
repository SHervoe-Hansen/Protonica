"""
Tests of CpHModeller, the Modeller that makes a structure titratable.

They check that

- a side chain is made titratable without a warning under each of its names, with the bonds of
  PDBFile or of a prmtop,
- the sites are in the order of the residues,
- the constructor adds the bonds that PDBFile leaves out and no others, and its table agrees with
  the templates of the force fields. These are the peptide bonds of AS4 and GL4 from a tleap file
  and the bonds of the dummies of a C terminus,
- ``residues=`` and ``termini=`` select what their description says. Residues that do not titrate
  are left out with a warning, and the rest is refused with the reason,
- the call can be made once, and a failed call changes neither the modeller nor the topology of the
  caller. No existing atom moves, also on a platform that works in single precision,
- a residue that is already protonated, has some of its hydrogens, or has a hydrogen that no state
  names is completed or refused before OpenMM fails on it,
- with ``pH=``, the residues that do not titrate get the hydrogens of that pH. Each site starts in
  the state that the acceptance of a move favors at that pH, with every proton of its states
  present,
- the sites follow the structure through every method of the modeller that changes it. They are
  discarded when a topology is assigned directly.
"""
import io
import os
import random
import types
import warnings

import numpy as np
import pytest
import openmm as mm
from openmm import app
from openmm import unit as u

from protonica import DATA_DIR
from protonica import modeller as modeller_module
from protonica.cphforcefield import CpHForceField
from protonica.modeller import (
    CpHModeller, TITRATABLE_NAME_MAP, CARBOXYL_GEOMETRY, _FORCED_VARIANTS, _FORMS_BY_PH, _REPAIR_BONDS,
    _TERMINAL_REPAIR_BONDS, _WATER_BOXES, _chainEnds, _dihedral_deg, _formsWithoutTemplate, _inNanometers,
    _missingStateAtoms, _place_atom, _rebuilt, _relaxHydrogens, _rotate_about_axis,
)
from protonica.tests._amber_inputs import AMBER_DIR, amber_input, TITRATABLE_PROTONS, STANDARD_NAME_CASES
from protonica.tests.test_termini import _terminal_peptide, _with_acid_proton
from protonica.tests._one_water import bundledEnergies

REFERENCE = mm.Platform.getPlatformByName("Reference")
FF19SB_CONSTPH = os.path.join(str(DATA_DIR), "ff19SB-constph.xml")
AMBER10_CONSTPH = os.path.join(str(DATA_DIR), "amber10-constph.xml")
C_DUMMIES = {"HO1", "HO2", "HXT1", "HXT2"}


@pytest.fixture(scope="module")
def ff():
    return CpHForceField(FF19SB_CONSTPH)


@pytest.fixture(scope="module")
def amber10():
    return CpHForceField(AMBER10_CONSTPH)


# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------

def _pdb(name):
    return app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", name))


def _capped(residue):
    """Return the shipped ACE-X-NME peptide with the standard hydrogens of X."""
    return _pdb(f"ACE-{residue}-NME.pdb")


def _side_by_side(*structures, spacing=1.5):
    """Combine structures in one plain Modeller, each ``spacing`` nm further along x than the
    previous one."""
    first = app.Modeller(structures[0].topology, structures[0].positions)
    for k, structure in enumerate(structures[1:], start=1):
        x = structure.positions.value_in_unit(u.nanometer)
        first.add(structure.topology, [mm.Vec3(p[0] + k * spacing, p[1], p[2]) for p in x] * u.nanometer)
    return first


def _numbers(positions):
    return np.array(positions.value_in_unit(u.nanometer), dtype=float)


def _described(topology):
    """Return the atoms of a topology, with their residues and chains, and its bonds for comparison."""
    atoms = [(a.name, a.element, a.id, a.residue.name, a.residue.index, a.residue.id, a.residue.insertionCode,
              a.residue.chain.index, a.residue.chain.id) for a in topology.atoms()]
    bonds = sorted(tuple(sorted((a.index, b.index))) for a, b in topology.bonds())
    return atoms, bonds


def _residue_named(topology, name):
    return next(r for r in topology.residues() if r.name == name)


def _fit(modeller, sites):
    """Return whether every atom of every state is the atom of that name in the residue of its site."""
    residues, atoms = list(modeller.topology.residues()), list(modeller.topology.atoms())
    for site in sites:
        for state in site.protonationStates:
            for atom in state.atoms:
                found = atoms[atom.index]
                if found.name != atom.name or found.residue is not residues[site.residueIndex]:
                    return False
    return True


def _disulfide_pair():
    """Return two capped cysteines without HG, bonded through their SG.

    The second is a mirror image of the first through a point beside its SG."""
    first = _capped("CYS")
    one = app.Modeller(first.topology, first.positions)
    one.delete([a for a in one.topology.atoms() if a.name == "HG"])
    x = _numbers(one.positions)
    sg = next(a.index for a in one.topology.atoms() if a.name == "SG")
    center = x[sg] + np.array([0.1, 0.0, -0.02])
    other = app.Modeller(one.topology, one.positions)
    one.add(other.topology, [mm.Vec3(*(2.0 * center - p)) for p in x] * u.nanometer)
    sulfurs = [a for a in one.topology.atoms() if a.name == "SG"]
    one.topology.addBond(sulfurs[0], sulfurs[1])
    return one


def _terminal_cystine():
    """Return two C-terminal cysteines without HG, bonded through their SG."""
    first, second = _terminal_peptide("CYS", "C"), _terminal_peptide("CYS", "C")
    for structure in (first, second):
        structure.delete([a for a in structure.topology.atoms() if a.name == "HG"])
    shifted = [mm.Vec3(p.x + 0.4, p.y, p.z) for p in second.positions.value_in_unit(u.nanometer)] * u.nanometer
    first.add(second.topology, shifted)
    sulfurs = [a for a in first.topology.atoms() if a.name == "SG"]
    first.topology.addBond(sulfurs[0], sulfurs[1])
    return first


# ---------------------------------------------------------------------------
# Side-chain names and the order of the sites
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("as_pdb", [True, False], ids=["pdb", "prmtop"])
@pytest.mark.parametrize("standard, constph", STANDARD_NAME_CASES)
def test_each_input_residue_name_becomes_titratable(amber10, standard, constph, as_pdb):
    # The input is the residue without its titratable protons, under a name that a file may give it.
    # The bonds are those that PDBFile makes from its templates, or those of the prmtop.
    given = amber_input(constph, strip=TITRATABLE_PROTONS[constph], rename_to=standard, as_pdb=as_pdb)
    assert [r.name for r in given.topology.residues()] == ["ACE", standard, "NME"]
    modeller = CpHModeller(given.topology, given.positions)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        modeller.addTitratableHydrogens(amber10, pH=None, platform=REFERENCE)
    sites = modeller.getTitrationSites()
    assert [(s.residueIndex, s.residueName, s.currentState) for s in sites] == [(1, constph, 0)]
    residue = list(modeller.topology.residues())[1]
    assert residue.name == constph and set(TITRATABLE_PROTONS[constph]) <= {a.name for a in residue.atoms()}
    assert _fit(modeller, sites)
    assert [t.name for t in amber10.getMatchingTemplates(modeller.topology)] == ["ACE", constph, "NME"]


def test_sites_with_termini_follow_residue_order(ff):
    given = _side_by_side(_pdb("ALA-NME.pdb"), _pdb("ACE-GLY.pdb"), _capped("ASP"), _capped("HIS"),
                          _capped("LYS"), _capped("GLU"))
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(ff, termini=True, platform=REFERENCE)
    sites = modeller.getTitrationSites()
    # a terminus is listed at the position of its residue, not after the side chains
    assert [(s.residueIndex, s.residueName) for s in sites] == \
        [(0, "NALA"), (3, "CGLY4"), (5, "AS4"), (8, "HIP"), (11, "LYS"), (14, "GL4")]
    assert _fit(modeller, sites)
    # The dummies of the C terminus are inserted among atoms that have IDs. Each dummy gets an ID
    # that no other atom has.
    ids = [atom.id for atom in modeller.topology.atoms()]
    assert len(set(ids)) == len(ids)
    assert C_DUMMIES <= {a.name for a in list(modeller.topology.residues())[3].atoms()}


# ---------------------------------------------------------------------------
# The pH for which the structure is prepared
# ---------------------------------------------------------------------------

def _all_kinds():
    """Return the six titratable side chains and one terminus of each kind, side by side."""
    return _side_by_side(_pdb("ALA-NME.pdb"), *(_capped(name) for name in ("ASP", "GLU", "HIS", "LYS", "CYS", "TYR")),
                         _pdb("ACE-ALA.pdb"))


@pytest.mark.parametrize("asked, states", [
    # ALA's amine, ASP, GLU, HIS, LYS, CYS, TYR, ALA's carboxyl
    ({}, [0, 0, 0, 2, 0, 0, 0, 0]),                      # pH 7: the histidine is HIE, its favored tautomer
    ({"pH": 7}, [0, 0, 0, 2, 0, 0, 0, 0]),
    ({"pH": None}, [0, 0, 0, 0, 0, 0, 0, 0]),            # the first state of each list: the histidine is doubly protonated
    ({"pH": 2.0}, [0, 1, 1, 0, 0, 0, 0, 1]),
    ({"pH": 12.0}, [1, 0, 0, 2, 1, 1, 1, 0]),
])
def test_sites_start_in_state_favored_by_model_pka(ff, asked, states):
    given = _all_kinds()
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(ff, termini=True, platform=REFERENCE, **asked)
    sites = modeller.getTitrationSites()
    assert [s.referenceKey for s in sites] == ["NTERM", "AS4", "GL4", "HIP", "LYS", "CYS", "TYR", "CTERM"]
    assert [s.currentState for s in sites] == states
    # Every proton of every state is in the structure at any pH. This includes the protons that the
    # rules of OpenMM would leave out, such as HZ3 of a lysine above pH 10 and HG of a cysteine
    # above 8.5.
    assert _fit(modeller, sites)
    names = {residue.name: {a.name for a in residue.atoms()} for residue in modeller.topology.residues()}
    assert "HZ3" in names["LYS"] and "HG" in names["CYS"] and {"HD1", "HE2"} <= names["HIP"]
    # The state also stays with its residue when the structure is changed afterwards.
    modeller.delete([next(modeller.topology.chains())])
    assert [s.currentState for s in modeller.getTitrationSites()] == states[1:]


def test_favored_state_matches_acceptance_bias(ff):
    # Without reference energies, the bias of a move is the free energy difference between two forms
    # of a model compound. At any pH, no move away from the chosen state lowers it.
    from protonica.moves import Proposal
    from protonica.titration import protonationBias
    from protonica.titration_data import favoredState, modelPKas
    given = _all_kinds()
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(ff, termini=True, platform=REFERENCE)
    sites, pKas = modeller.getTitrationSites(), modelPKas()
    blank = {"residues": {site.referenceKey: {"default": 0.0} for site in sites}}
    rt = u.MOLAR_GAS_CONSTANT_R * (298.15 * u.kelvin)
    seen = set()
    for pH in np.arange(0.0, 14.01, 0.25):
        for k, site in enumerate(sites):
            chosen = favoredState(site, pKas, pH)
            seen.add((site.referenceKey, chosen))
            for other in range(len(site.protonationStates)):
                if other == chosen:
                    continue
                move = Proposal(sites=[k], oldStates=[chosen], newStates=[other])
                bias = float(protonationBias(move, sites, pKas, blank, pH=pH, rtEnergy=rt) / rt)
                assert bias > -1e-9, (site.referenceKey, pH, chosen, other)
                assert bias > 1e-9 or other > chosen      # at equal bias the first state is chosen
    assert len(seen) == 16                               # two forms of each: a histidine is never HID
    pKas["residues"]["HIP"] = {"HD1": 7.1, "HE2": 6.5}   # Amber's assignment has HID instead
    assert favoredState(sites[3], pKas, 9.0) == 1
    del pKas["residues"]["HIP"]["HE2"]
    with pytest.raises(ValueError, match="no model pKa for the proton HE2 of HIP"):
        favoredState(sites[3], pKas, 9.0)
    assert modelPKas()["residues"]["HIP"] == {"HD1": 6.5, "HE2": 7.1}          # modelPKas() returns a copy for each caller


def test_untitrated_residue_gets_hydrogens_for_ph(ff):
    def prepared(pH, variants=None):
        given = _side_by_side(*(_capped(name) for name in ("ASP", "HIS", "LYS", "CYS", "TYR")))
        given.delete([a for a in given.topology.atoms() if a.element == app.element.hydrogen])
        modeller = CpHModeller(given.topology, given.positions)
        modeller.addTitratableHydrogens(ff, residues=["TYR"], pH=pH, variants=variants, platform=REFERENCE)
        assert [s.residueName for s in modeller.getTitrationSites()] == ["TYR"]
        held = {residue.name: {a.name for a in residue.atoms()} for residue in modeller.topology.residues()}
        return [name for name, proton in (("ASP", "HD2"), ("LYS", "HZ3"), ("CYS", "HG")) if proton in held[name]] \
            + sorted({"HD1", "HE2"} & held["HIS"])

    assert prepared(3.0) == ["ASP", "LYS", "CYS", "HD1", "HE2"]
    at_seven = prepared(7.0)
    assert at_seven[:2] == ["LYS", "CYS"] and len(at_seven) == 3        # one tautomer of the histidine
    assert prepared(None)[:2] == ["LYS", "CYS"]
    assert "LYS" not in prepared(11.0)
    # A variant sets the form at any pH.
    variants = [None] * 15
    variants[7] = "LYS"
    assert "LYS" in prepared(11.0, variants)


def _without_hydrogens(structure):
    given = app.Modeller(structure.topology, structure.positions)
    given.delete([a for a in given.topology.atoms() if a.element == app.element.hydrogen])
    return given


@pytest.mark.parametrize("end", ["N", "C"])
@pytest.mark.parametrize("residue, proton, pH, charge", [
    ("ASP", "HD2", 4.0, -1), ("GLU", "HE2", 4.0, -1), ("CYS", "HG", 9.0, 0), ("LYS", "HZ3", 10.5, 1),
])
def test_chain_end_gets_form_available_in_force_field(ff, amber10, residue, proton, pH,
                                                                             charge, end):
    # The force fields have residue templates of ASH, GLH, CYM and LYN only inside a chain. OpenMM
    # also selects these forms at a chain end, and would then fail with "No template found".
    def prepared(forcefield, pH, structure=None, **selection):
        given = _without_hydrogens(_terminal_peptide(residue, end)) if structure is None else structure
        modeller = CpHModeller(given.topology, given.positions)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            modeller.addTitratableHydrogens(forcefield, residues=[], pH=pH, platform=REFERENCE, **selection)
        return modeller, [str(w.message) for w in caught]

    def held(modeller):
        return {a.name for a in _residue_named(modeller.topology, residue).atoms()}

    for forcefield, termini in ((ff, False), (ff, True), (amber10, False)):
        ordinary, warned = prepared(forcefield, 7.0, termini=termini)
        assert not warned
        modeller, warned = prepared(forcefield, pH, termini=termini)
        assert len(warned) == 1 and f"for the form that they have at pH {pH:g}" in warned[0]
        assert f"['{residue} {1 if end == 'N' else 2} " in warned[0] and warned[0].endswith(f"in their form at pH 7 ({residue}).")
        assert held(modeller) == held(ordinary)
        assert len(modeller.getTitrationSites()) == termini
        system = forcefield.createSystem(modeller.topology)
        nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        total = sum(nonbonded.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
                    for i in range(system.getNumParticles()))
        assert total == pytest.approx(charge + (1 if end == "N" else -1), abs=1e-4)
    # A form that the caller requests is used as it is, even if the force field then finds no
    # template.
    given = _without_hydrogens(_terminal_peptide(residue, end))
    other = {"ASP": "ASH", "GLU": "GLH", "CYS": "CYX", "LYS": "LYN"}[residue]
    with pytest.raises(ValueError, match="No template found"):
        prepared(ff, pH, given, variants=[other if r.name == residue else None for r in given.topology.residues()])
    # A hydrogen that the structure already has is kept, so the pH does not decide anything.
    if residue in ("CYS", "LYS"):
        modeller, warned = prepared(ff, pH, _terminal_peptide(residue, end))
        assert not warned and proton in held(modeller)


def test_ph_forms_match_openmm_hydrogen_definitions(ff):
    given = _capped("ASP")
    app.Modeller(given.topology, given.positions).addHydrogens()               # addHydrogens loads the definitions
    chosen = {}
    for name, definition in app.Modeller._residueHydrogens.items():
        for hydrogen in definition.hydrogens:
            if hydrogen.maxph != float("inf"):
                assert name not in chosen
                chosen[name] = (hydrogen.name, hydrogen.maxph)
                assert (name in hydrogen.variants) == (7.0 <= hydrogen.maxph)  # the plain residue name is the form at pH 7
    assert chosen == {name: (hydrogen, highest) for name, (hydrogen, highest, _) in _FORMS_BY_PH.items()}
    # The force field also has the other form inside a chain, under the name used to look it up.
    for name, (_, _, form) in _FORMS_BY_PH.items():
        assert {form, "N" + name, "C" + name} <= set(ff._templates)


def test_chain_end_follows_ph_if_form_exists(ff, monkeypatch):
    lysine = _without_hydrogens(_terminal_peptide("LYS", "N"))
    assert [r.name for r in _formsWithoutTemplate(lysine.topology, lysine.positions, ff, 11.0)] == ["LYS"]
    assert _formsWithoutTemplate(lysine.topology, lysine.positions, ff, 7.0) == []
    inside = _without_hydrogens(_capped("LYS"))
    assert _formsWithoutTemplate(inside.topology, inside.positions, ff, 11.0) == []
    monkeypatch.setitem(ff._templates, "CLYN", None)                           # the template of the other end
    assert [r.name for r in _formsWithoutTemplate(lysine.topology, lysine.positions, ff, 11.0)] == ["LYS"]
    monkeypatch.setitem(ff._templates, "NLYN", None)
    assert _formsWithoutTemplate(lysine.topology, lysine.positions, ff, 11.0) == []
    # A sulfur that is bonded to another residue has no hydrogen at any pH.
    cystine = _without_hydrogens(_terminal_cystine())
    assert _formsWithoutTemplate(cystine.topology, cystine.positions, ff, 9.0) == []
    modeller = CpHModeller(cystine.topology, cystine.positions)
    modeller.addTitratableHydrogens(ff, residues=[], pH=9.0, platform=REFERENCE)
    assert not [a for a in modeller.topology.atoms() if a.name == "HG"]


@pytest.mark.parametrize("pH, error, message", [
    ("7", TypeError, "pH"), (True, TypeError, "pH"), (float("nan"), ValueError, "pH"),
    (float("inf"), ValueError, "pH"),
])
def test_invalid_ph_is_refused_and_changes_nothing(ff, pH, error, message):
    given = _capped("HIS")
    modeller = CpHModeller(given.topology, given.positions)
    before = _described(modeller.topology)
    with pytest.raises(error, match=message):
        modeller.addTitratableHydrogens(ff, pH=pH, platform=REFERENCE)
    assert _described(modeller.topology) == before
    modeller.addTitratableHydrogens(ff, pH=7.0, platform=REFERENCE)
    assert [s.currentState for s in modeller.getTitrationSites()] == [2]


def test_missing_model_pka_leaves_modeller_unchanged(ff, monkeypatch):
    given = _capped("HIS")
    modeller = CpHModeller(given.topology, given.positions)
    before = _described(modeller.topology)
    monkeypatch.setattr(modeller_module, "modelPKas", lambda: {"residues": {"HIP": {"HD1": 6.5}}})
    for asked in ({"pH": 7.0}, {}):
        with pytest.raises(ValueError, match="no model pKa for the proton HE2 of HIP.*With pH=None,"):
            modeller.addTitratableHydrogens(ff, platform=REFERENCE, **asked)
        assert _described(modeller.topology) == before
    modeller.addTitratableHydrogens(ff, pH=None, platform=REFERENCE)     # no protons are requested, as the message says
    assert [s.currentState for s in modeller.getTitrationSites()] == [0]


def test_simulation_starts_in_states_for_ph(amber10):
    from protonica.cphsimulation import CpHSimulation
    given = _side_by_side(_capped("HIS"), _capped("ASP"))
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(amber10, pH=7.0, platform=REFERENCE)
    sites = modeller.getTitrationSites()
    integrator = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtosecond)
    simulation = CpHSimulation(modeller.topology, amber10.createSystem(modeller.topology), integrator, sites,
                               pH=7.0, platform=REFERENCE,
                               referenceEnergies=bundledEnergies())
    simulation.context.setPositions(modeller.positions)
    # Read the states back from the Context and check the charges of a neutral histidine.
    assert simulation.protonation.pullCurrentState() == [2, 0]
    held = {name: charge for name, charge in zip(sites[0].getAtomNames(), simulation.protonation.getCharges(0))}
    assert held["HD1"] == 0.0 and held["HE2"] != 0.0
    assert sum(held.values()) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("pH, ions", [
    # The charges of the residue templates of ASP, GLU, HIS and LYS are -1, -1, +1 and +1.
    (None, {}),
    (2.0, {"CL": 2}),                                     # both acids start protonated
    (7.0, {"NA": 1}),                                     # the histidine starts as HIE
])
def test_ions_neutralize_starting_states(pH, ions):
    forcefield = CpHForceField(FF19SB_CONSTPH, "amber19/opc3.xml")
    given = _side_by_side(*(_capped(name) for name in ("ASP", "GLU", "HIS", "LYS")), spacing=1.2)
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(forcefield, pH=pH, platform=REFERENCE)
    states = [s.currentState for s in modeller.getTitrationSites()]
    modeller.addSolvent(forcefield, model="opc3", padding=0.3 * u.nanometer)
    names = [r.name for r in modeller.topology.residues()]
    assert {name: names.count(name) for name in ("CL", "NA") if name in names} == ions
    sites = modeller.getTitrationSites()
    assert [s.currentState for s in sites] == states
    solute = sum(atom.nonbondedParams.charge for site in sites for atom in site.getCurrentState().atoms)
    assert solute + ions.get("NA", 0) - ions.get("CL", 0) == pytest.approx(0.0, abs=1e-4)
    # By default, the ion count assumes that a residue template has the charge of its first state.
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.6 * u.nanometer)
    nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    for site in sites:
        first = [(atom.index, atom.nonbondedParams.charge) for atom in site.protonationStates[0].atoms]
        assert sum(nonbonded.getParticleParameters(i)[0].value_in_unit(u.elementary_charge) for i, _ in first) == \
            pytest.approx(sum(charge for _, charge in first), abs=1e-5)


@pytest.mark.parametrize("box, edges", [
    ({"boxSize": mm.Vec3(2.4, 2.5, 2.6) * u.nanometer}, np.diag([2.4, 2.5, 2.6])),
    ({"boxVectors": (mm.Vec3(2.4, 0, 0), mm.Vec3(0.3, 2.5, 0), mm.Vec3(-0.4, 0.5, 2.6)) * u.nanometer},
     [[2.4, 0, 0], [0.3, 2.5, 0], [-0.4, 0.5, 2.6]])], ids=["size", "vectors"])
def test_solvating_given_box_keeps_sites(box, edges):
    forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml")
    given = _side_by_side(_capped("ASP"), _capped("HIS"), spacing=0.9)
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(forcefield, platform=REFERENCE)
    modeller.addSolvent(forcefield, neutralize=False, **box)
    vectors = modeller.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer)
    assert np.array(vectors) == pytest.approx(np.array(edges))
    sites = modeller.getTitrationSites()
    assert [site.residueName for site in sites] == ["AS4", "HIP"] and _fit(modeller, sites)
    assert sum(residue.name == "HOH" for residue in modeller.topology.residues()) > 200


@pytest.mark.slow
def test_membrane_is_added_and_neutralized_for_start_state():
    forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml", "ions_jc_tip3p.xml", "amber14/lipid17.xml")
    given = _capped("ASP")
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(forcefield, platform=REFERENCE)               # deprotonated at pH 7
    modeller.addMembrane(forcefield, lipidType="POPC", minimumPadding=0.2 * u.nanometer,
                         platform=mm.Platform.getPlatformByName("CPU"))
    names = [residue.name for residue in modeller.topology.residues()]
    assert names.count("POP") > 50 and names.count("HOH") > 1000 and names.count("NA") == names.count("CL") + 1
    sites = modeller.getTitrationSites()
    assert [site.residueName for site in sites] == ["AS4"] and _fit(modeller, sites)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME)
    nonbonded = next(force for force in system.getForces() if isinstance(force, mm.NonbondedForce))
    assert sum(nonbonded.getParticleParameters(i)[0]._value for i in range(system.getNumParticles())) == \
        pytest.approx(0.0, abs=1e-3)


def test_force_field_is_unchanged_for_first_state_sites(ff, monkeypatch):
    # addSolvent and addMembrane count the charge of the system to neutralize it.
    handed = []
    for name in ("addSolvent", "addMembrane"):
        monkeypatch.setattr(app.Modeller, name, lambda self, forcefield, *args, **kwargs: handed.append(forcefield))

    def asked(modeller):
        handed.clear()
        modeller.addSolvent(ff)
        modeller.addSolvent(forcefield=ff, padding=1.0)
        modeller.addMembrane(ff, "POPC")
        modeller.addMembrane(forcefield=ff)
        return list(handed)

    given = _side_by_side(_capped("ASP"), _capped("HIS"))
    modeller = CpHModeller(given.topology, given.positions)
    assert asked(modeller) == [ff] * 4                     # nothing titrates yet
    modeller.addTitratableHydrogens(ff, pH=None, platform=REFERENCE)
    assert asked(modeller) == [ff] * 4
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(ff, platform=REFERENCE)                    # the histidine as HIE
    for counting in asked(modeller):
        assert counting is not ff and counting.protonationStates is ff.protonationStates
        for topology, charge in ((modeller.topology, -1.0), (_capped("LYS").topology, 1.0)):
            system = counting.createSystem(topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
            assert system.getNumConstraints() > 0
            nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
            parameters = [nonbonded.getParticleParameters(i) for i in range(system.getNumParticles())]
            assert sum(p[0].value_in_unit(u.elementary_charge) for p in parameters) == pytest.approx(charge, abs=1e-4)
            ordinary = ff.createSystem(topology)
            plain = next(f for f in ordinary.getForces() if isinstance(f, mm.NonbondedForce))
            assert [p[1:] for p in parameters] == [plain.getParticleParameters(i)[1:] for i in range(len(parameters))]


# ---------------------------------------------------------------------------
# Bonds that PDBFile leaves out
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("xml", [AMBER10_CONSTPH, FF19SB_CONSTPH], ids=["amber10", "ff19SB"])
@pytest.mark.parametrize("name", sorted(_REPAIR_BONDS))
def test_repair_table_matches_template_bonds(xml, name):
    template = CpHForceField(xml)._templates[name]
    bonds = {frozenset((template.atoms[a].name, template.atoms[b].name)) for a, b in template.bonds}
    assert bonds == {frozenset(pair) for pair in _REPAIR_BONDS[name]}
    assert len(_REPAIR_BONDS[name]) == len(bonds)                       # no bond twice
    assert sorted(template.atoms[k].name for k in template.externalBonds) == ["C", "N"]
    # the table lists exactly the residues that have dummies on a side-chain carboxyl group
    assert sorted(_REPAIR_BONDS) == sorted(CARBOXYL_GEOMETRY)


@pytest.mark.parametrize("name", sorted(_REPAIR_BONDS))
def test_missing_bonds_of_tleap_file_are_restored(amber10, name):
    path = os.path.join(AMBER_DIR, f"ACE-{name}-NME_leap.pdb")
    pdb = app.PDBFile(path)
    residue = _residue_named(pdb.topology, name)
    assert not [1 for a, b in pdb.topology.bonds() if a.residue is residue or b.residue is residue
                if a.residue is b.residue], "PDBFile bonds the residue now: the repair has lost its reason"
    count = pdb.topology.getNumAtoms()

    modeller = CpHModeller(pdb.topology, pdb.positions)
    assert modeller.topology is pdb.topology                            # repaired in place
    # the bonds match Amber's own topology of the same structure
    reference = amber_input(name)
    assert [a.name for a in pdb.topology.atoms()] == [a.name for a in reference.topology.atoms()]
    assert _described(pdb.topology)[1] == _described(reference.topology)[1]
    assert _chainEnds(pdb.topology, _inNanometers(pdb.positions)) == {}
    # a second repair adds nothing
    again = CpHModeller(pdb.topology, pdb.positions)
    assert _described(again.topology)[1] == _described(reference.topology)[1]

    # The structure already has every hydrogen, so it passes through unchanged.
    before = _numbers(pdb.positions)
    modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    assert modeller.topology.getNumAtoms() == count
    assert np.array_equal(_numbers(modeller.positions), before)
    assert [s.residueName for s in modeller.getTitrationSites()] == [name]


def _tleap_residue_after(first, name="AS4", gap=0.133, protons=1):
    """
    Append the residue ``name`` of the tleap file to ``first``, in one chain.

    The last residue of ``first`` must end in a carbonyl C. The new residue has no bonds, as PDBFile
    leaves it, and is moved so that its N is ``gap`` nm from that C. It gets ``protons`` hydrogens
    on its N.
    """
    leap = app.PDBFile(os.path.join(AMBER_DIR, f"ACE-{name}-NME_leap.pdb"))
    residue = _residue_named(leap.topology, name)
    x = _numbers(leap.positions)
    topology = app.Topology()
    chain = topology.addChain()
    new, positions = {}, []
    y = _numbers(first.positions)
    for old in first.topology.residues():
        r = topology.addResidue(old.name, chain)
        for atom in old.atoms():
            new[atom.index] = topology.addAtom(atom.name, atom.element, r)
            positions.append(y[atom.index])
    for a, b in first.topology.bonds():
        topology.addBond(new[a.index], new[b.index])
    carbon = positions[[a.index for a in topology.atoms() if a.name == "C"][-1]]
    nitrogen = x[next(a.index for a in residue.atoms() if a.name == "N")]
    shift = carbon + np.array([gap, 0.0, 0.0]) - nitrogen
    r = topology.addResidue(name, chain)
    for atom in residue.atoms():
        topology.addAtom(atom.name, atom.element, r)
        positions.append(x[atom.index] + shift)
        if atom.name == "H":
            for k in range(1, protons):
                topology.addAtom(f"H{k + 1}", app.element.hydrogen, r)
                positions.append(x[atom.index] + shift + np.array([0.0, 0.05 * k, 0.05]))
    if protons > 1:
        next(a for a in r.atoms() if a.name == "H").name = "H1"
    return topology, [mm.Vec3(*p) for p in positions] * u.nanometer


def _peptide_bonds(topology):
    return [(a.residue.index, a.name, b.residue.index, b.name) for a, b in topology.bonds()
            if a.residue is not b.residue]


def test_peptide_bond_is_restored_only_if_residues_linked():
    ace = _pdb("ACE-ALA.pdb")
    acetyl = app.Modeller(ace.topology, ace.positions)
    acetyl.delete([r for r in acetyl.topology.residues() if r.name != "ACE"])
    carboxylate = app.Modeller(ace.topology, ace.positions)              # ACE-ALA, whose C has O and OXT

    # An amide N within bond length of a carbonyl C gives one chain with a C to N bond.
    topology, positions = _tleap_residue_after(acetyl)
    CpHModeller(topology, positions)
    assert _peptide_bonds(topology) == [(0, "C", 1, "N")]
    assert _chainEnds(topology, _inNanometers(positions)) == {1: ("C",)}
    # At too large a distance there is no bond, and there are two chains.
    topology, positions = _tleap_residue_after(acetyl, gap=0.25)
    CpHModeller(topology, positions)
    assert _peptide_bonds(topology) == []
    assert _chainEnds(topology, _inNanometers(positions)) == {1: ("N", "C")}
    # Two chain ends that face each other remain two ends. The first case is an N with three
    # protons.
    topology, positions = _tleap_residue_after(acetyl, protons=3)
    CpHModeller(topology, positions)
    assert _peptide_bonds(topology) == []
    assert {frozenset((a.name, b.name)) for a, b in topology.bonds() if a.residue.index == 1 and "N" in (a.name, b.name)} \
        == {frozenset(("N", h)) for h in ("H1", "H2", "H3", "CA")}       # the bonds within the residue of N are still made
    assert _chainEnds(topology, _inNanometers(positions)) == {1: ("N", "C")}
    # The second case is a C with two oxygens. The carboxylate is a chain end. The N of the other
    # residue has one proton and is close to a C, so it is read as a residue whose bond is missing
    # from the topology. No bond is invented for it.
    topology, positions = _tleap_residue_after(carboxylate)
    CpHModeller(topology, positions)
    assert [bond for bond in _peptide_bonds(topology) if 2 in (bond[0], bond[2])] == []
    assert _chainEnds(topology, _inNanometers(positions)) == {1: ("C",), 2: ("C",)}


def test_fully_bonded_residue_is_not_changed():
    # GL4 from Amber's topology has its bonds. If one of them is removed, it is not restored,
    # because PDBFile did not leave this residue unbonded.
    given = amber_input("GL4")
    bonds = [(a, b) for a, b in given.topology.bonds() if {a.name, b.name} != {"CG", "CD"}]
    topology = app.Topology()
    chain = topology.addChain()
    new = {}
    for residue in given.topology.residues():
        r = topology.addResidue(residue.name, chain)
        for atom in residue.atoms():
            new[atom.index] = topology.addAtom(atom.name, atom.element, r)
    for a, b in bonds:
        topology.addBond(new[a.index], new[b.index])
    before = _described(topology)
    CpHModeller(topology, given.positions)
    assert _described(topology) == before


def test_written_structure_is_read_with_dummy_bonds(ff, tmp_path):
    given = _pdb("ACE-GLY.pdb")
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)
    path = tmp_path / "prepared.pdb"
    with open(path, "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle)

    pdb = app.PDBFile(str(path))
    bonded = {frozenset((a.name, b.name)) for a, b in pdb.topology.bonds()}
    assert not any(frozenset(pair) in bonded for pair in (("O", "HO1"), ("OXT", "HXT2")))
    again = CpHModeller(pdb.topology, pdb.positions)
    bonded = {frozenset((a.name, b.name)) for a, b in pdb.topology.bonds()}
    assert all(frozenset(pair) in bonded for pair in (("O", "HO1"), ("O", "HO2"), ("OXT", "HXT1"), ("OXT", "HXT2")))
    # an existing bond is not added again, neither by another modeller nor by the call
    count = pdb.topology.getNumBonds()
    CpHModeller(pdb.topology, pdb.positions)
    assert pdb.topology.getNumBonds() == count
    # a second call with the same selection adds nothing and moves nothing
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)
    assert _described(again.topology) == _described(pdb.topology)
    assert again.topology.getNumBonds() == count
    assert np.array_equal(_numbers(again.positions), _numbers(pdb.positions))
    assert [s.residueName for s in again.getTitrationSites()] == ["CGLY4"]

    # A C terminus that is not selected loses its dummies and matches the ordinary template of the
    # force field again.
    pdb = app.PDBFile(str(path))
    plain = CpHModeller(pdb.topology, pdb.positions)
    with pytest.warns(UserWarning, match="No residue of this structure titrates, because "), \
            pytest.warns(UserWarning, match="but their termini are not selected"):
        plain.addTitratableHydrogens(ff, platform=REFERENCE)
    assert not C_DUMMIES & {a.name for a in plain.topology.atoms()}
    assert [t.name for t in ff.getMatchingTemplates(plain.topology)] == ["ACE", "CGLY"]
    assert plain.getTitrationSites() == []


# ---------------------------------------------------------------------------
# residues=
# ---------------------------------------------------------------------------

SIX = ["ASP", "GLU", "HIS", "LYS", "CYS", "TYR"]


def _six():
    """Return the six capped titratable residues side by side. Residue 1 + 3k is the k-th of SIX."""
    return _side_by_side(*(_capped(name) for name in SIX))


def _prepared(forcefield, structure=None, **selection):
    structure = structure if structure is not None else _six()
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.addTitratableHydrogens(forcefield, platform=REFERENCE, **selection)
    return modeller


def test_default_selects_every_titratable_residue(ff, amber10):
    for forcefield in (ff, amber10):
        modeller = _prepared(forcefield)
        sites = modeller.getTitrationSites()
        assert [(s.residueIndex, s.residueName) for s in sites] == \
            [(1, "AS4"), (4, "GL4"), (7, "HIP"), (10, "LYS"), (13, "CYS"), (16, "TYR")]
        assert [r.name for r in modeller.topology.residues()][1::3] == ["AS4", "GL4", "HIP", "LYS", "CYS", "TYR"]
        assert _fit(modeller, sites)
        assert [s.currentState for s in sites] == [0, 0, 2, 0, 0, 0]           # the states at pH 7: the histidine is HIE
        # Every site has every atom of the states of its residue, including the dummies.
        names = {a.name for a in list(modeller.topology.residues())[1].atoms()}
        assert {"HD11", "HD12", "HD21", "HD22"} <= names


def test_force_field_states_keep_no_atom_indices():
    # A site has copies of the states of the force field. If it used the states themselves, the next
    # structure prepared with this force field would overwrite the atom indices of this one.
    forcefield = CpHForceField(AMBER10_CONSTPH)
    modeller = _prepared(forcefield)
    sites = modeller.getTitrationSites()
    assert len(sites) == 6 and _fit(modeller, sites)
    assert all(atom.index is None for name in forcefield.protonationStates
               for state in forcefield.getResidueStates(name) for atom in state.atoms)
    again = sites[0].protonationStates[0].atoms[0]
    assert again.index is not None and again is not forcefield.getResidueStates(sites[0].residueName)[0].atoms[0]


def test_name_selects_all_residues_of_that_type(ff):
    # The name of the residue in the file does not matter: AS4 and ASP, HIE and HIS, LYN and LYS,
    # CYM and CYS.
    structure = _side_by_side(_capped("ASP"), amber_input("AS4"), _capped("HIS"), _capped("LYS"),
                              amber_input("LYS", strip=("HZ1",), rename_to="LYN"), _capped("GLU"), _capped("CYS"),
                              amber_input("CYS", strip=("HG",), rename_to="CYM"))
    for residue in structure.topology.residues():
        if residue.name == "HIS":
            residue.name = "HIE"
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.addTitratableHydrogens(ff, residues=["ASP", "HIS", "LYN", "CYS"], platform=REFERENCE)
    sites = modeller.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in sites] == \
        [(1, "AS4"), (4, "AS4"), (7, "HIP"), (10, "LYS"), (13, "LYS"), (19, "CYS"), (22, "CYS")]
    # The glutamate was not named, so it keeps its name and gets no dummies.
    residues = list(modeller.topology.residues())
    assert residues[16].name == "GLU" and not {"HE11", "HE12"} & {a.name for a in residues[16].atoms()}
    # The neutral lysine and the thiolate were completed.
    assert {"HZ1", "HZ2", "HZ3"} <= {a.name for a in residues[13].atoms()}
    assert "HG" in {a.name for a in residues[22].atoms()}
    assert _fit(modeller, sites)


def test_residue_objects_and_names_can_be_mixed(ff):
    structure = _six()
    modeller = CpHModeller(structure.topology, structure.positions)
    residues = list(modeller.topology.residues())
    # A repeated name, or a name together with one of its residues, is the same selection. A tuple
    # and a set work like a list.
    modeller.addTitratableHydrogens(ff, residues=("GLU", residues[1], "GLU", residues[4], residues[16]),
                                    platform=REFERENCE)
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(1, "AS4"), (4, "GL4"), (16, "TYR")]
    assert [r.name for r in residues][1::3] == SIX, "the topology the modeller was given is not renamed"
    assert [r.name for r in modeller.topology.residues()][1::3] == ["AS4", "GL4", "HIS", "LYS", "CYS", "TYR"]
    assert modeller.topology is not structure.topology

    assert _prepared(ff, residues={"TYR"}).getTitrationSites()[0].residueName == "TYR"


def test_empty_selection_selects_no_side_chain(ff):
    modeller = _prepared(ff, residues=[])
    assert modeller.getTitrationSites() == []
    assert [r.name for r in modeller.topology.residues()][1::3] == SIX
    # The call was made, so the hydrogens are there and a second call is refused.
    with pytest.raises(RuntimeError, match="already called"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)


@pytest.mark.parametrize("residues, error, message", [
    ("ASP", TypeError, r"residues=\['ASP'\]"),
    (3, TypeError, r"list\(modeller.topology.residues\(\)\)\[index\]"),
    ([3], TypeError, r"list\(modeller.topology.residues\(\)\)\[index\]"),
    ([None], TypeError, "residue names and Residue objects"),
    ({"ASP": True}, TypeError, "must be None or a list"),
    (True, TypeError, r"must be None or a list of residue names and Residue objects, not bool\.$"),
    ([True], TypeError, r"must contain residue names and Residue objects, not True\.$"),
    (["ALA"], ValueError, "'ALA', which is not a titratable residue"),
    (["asp"], ValueError, "not a titratable residue"),
    (["CYX"], ValueError, "not a titratable residue"),
])
def test_invalid_selection_type_is_refused(ff, residues, error, message):
    structure = _six()
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(error, match=message):
        modeller.addTitratableHydrogens(ff, residues=residues, platform=REFERENCE)


@pytest.mark.parametrize("kind", [list, tuple, set, frozenset])
def test_selection_can_be_list_tuple_or_set(ff, kind):
    structure = _side_by_side(_pdb("ALA-NME.pdb"), _capped("ASP"), _capped("LYS"))
    modeller = CpHModeller(structure.topology, structure.positions)
    residues = list(modeller.topology.residues())
    modeller.addTitratableHydrogens(ff, residues=kind(["ASP", residues[6]]), termini=kind([(residues[0], "N")]),
                                    platform=REFERENCE)
    assert [s.residueName for s in modeller.getTitrationSites()] == ["NALA", "AS4", "LYS"]


def test_unselectable_residue_is_refused_with_reason(ff, amber10):
    structure = _six()
    modeller = CpHModeller(structure.topology, structure.positions)
    residues = list(modeller.topology.residues())
    with pytest.raises(TypeError, match=r"residues=\[residue\]"):
        modeller.addTitratableHydrogens(ff, residues=residues[1], platform=REFERENCE)
    with pytest.raises(ValueError, match="ACE 1 .*does not titrate"):
        modeller.addTitratableHydrogens(ff, residues=[residues[0]], platform=REFERENCE)
    other = list(_six().topology.residues())[1]
    with pytest.raises(ValueError, match="not belong to the topology of this modeller"):
        modeller.addTitratableHydrogens(ff, residues=[other], platform=REFERENCE)
    # A residue of a larger topology is also refused. Its index does not exist in this topology.
    beyond = list(_side_by_side(_six(), _six()).topology.residues())[19]
    assert beyond.index >= len(residues)
    for selection in ({"residues": [beyond]}, {"termini": [(beyond, "N")]}):
        with pytest.raises(ValueError, match="not belong to the topology of this modeller"):
            modeller.addTitratableHydrogens(ff, platform=REFERENCE, **selection)
    # A force field that is not a constant-pH force field, and one without states for the residue.
    with pytest.raises(TypeError, match="CpHForceField"):
        modeller.addTitratableHydrogens(app.ForceField("amber14-all.xml"), platform=REFERENCE)
    plain = CpHForceField("amber14-all.xml")
    with pytest.raises(ValueError, match="no protonation states for AS4, which is the residue template for the titration of ASP"):
        modeller.addTitratableHydrogens(plain, residues=["ASP"], platform=REFERENCE)
    with pytest.raises(ValueError, match="no protonation states for AS4, which is the residue template for the titration of the residue ASP"):
        modeller.addTitratableHydrogens(plain, residues=[residues[1]], platform=REFERENCE)
    # If all titratable residues are requested with this force field, nothing titrates.
    with pytest.warns(UserWarning, match="No residue of this structure titrates, because the force field has no protonation"):
        modeller.addTitratableHydrogens(plain, platform=REFERENCE)
    assert modeller.getTitrationSites() == []


def test_chain_end_is_skipped_by_name_refused_as_object(ff):
    def lysines():
        return _side_by_side(_terminal_peptide("LYS", "N"), _capped("LYS"))

    structure = lysines()
    modeller = CpHModeller(structure.topology, structure.positions)
    first = list(modeller.topology.residues())[0]
    with pytest.raises(ValueError, match=r"LYS 1 .*\(index 0\) is at a chain end"):
        modeller.addTitratableHydrogens(ff, residues=[first], platform=REFERENCE)
    for selection in (None, ["LYS"]):
        structure = lysines()
        modeller = CpHModeller(structure.topology, structure.positions)
        with pytest.warns(UserWarning, match=r"side chains of \['LYS 1.*\(index 0\)'\] are left out.*Their termini can titrate \(termini=\)\.$") as caught:
            modeller.addTitratableHydrogens(ff, residues=selection, platform=REFERENCE)
        assert len(caught) == 1
        assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(3, "LYS")]
    # The warning mentions termini= only if a terminus can still be selected. It does not if the
    # terminus is already selected or if the force field titrates no termini.
    for forcefield, termini, sites in ((ff, True, [(0, "NLYS"), (3, "LYS")]),
                                       (ff, [(0, "N")], [(0, "NLYS"), (3, "LYS")]),
                                       (CpHForceField(AMBER10_CONSTPH), False, [(3, "LYS")])):
        structure = lysines()
        modeller = CpHModeller(structure.topology, structure.positions)
        if termini not in (True, False):
            termini = [(list(modeller.topology.residues())[i], end) for i, end in termini]
        with pytest.warns(UserWarning, match=r"are left out.* a chain-terminal residue\.$") as caught:
            modeller.addTitratableHydrogens(forcefield, termini=termini, platform=REFERENCE)
        assert len(caught) == 1
        assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == sites
    # The terminus of this residue titrates and there is no warning, because its side chain was not
    # requested.
    structure = lysines()
    modeller = CpHModeller(structure.topology, structure.positions)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(0, "NLYS")]


def test_disulfide_cys_is_skipped_by_name_refused_as_object(ff):
    structure = _side_by_side(_disulfide_pair(), _capped("CYS"), spacing=3.0)
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(ValueError, match=r"CYS 2 \(index 1\) cannot titrate, because its sulfur is bonded to another residue \(a disulfide bond "
                                         r"or a ligand\)\."):
        modeller.addTitratableHydrogens(ff, residues=[list(modeller.topology.residues())[1]], platform=REFERENCE)
    with pytest.raises(ValueError, match=r"Cannot titrate the cysteines \[\(1, 'CYS'\)\], because their sulfur is bonded to"):
        modeller._addTitratableHydrogens(ff, [1], platform=REFERENCE)
    with pytest.warns(UserWarning, match=r"cysteines \['CYS 2.*\(index 1\)', 'CYS 2.*\(index 4\)'\] are left out, because their sulfur is bonded "
                                         r"to another residue") as caught:
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert len(caught) == 1
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(7, "CYS")]
    assert [sum(1 for a in r.atoms() if a.name == "HG") for r in modeller.topology.residues()][1::3] == [0, 0, 1]


def test_cys_with_ligand_on_sulfur_does_not_titrate():
    # a methyl group as a separate residue replaces the proton, which gives S-methylcysteine
    ligand = """<ForceField><Residues><Residue name="LIG">
        <Atom name="CL" type="protein-CT" charge="-0.1851"/><Atom name="H1" type="protein-H1" charge="0.0977"/>
        <Atom name="H2" type="protein-H1" charge="0.0977"/><Atom name="H3" type="protein-H1" charge="0.0977"/>
        <Bond atomName1="CL" atomName2="H1"/><Bond atomName1="CL" atomName2="H2"/><Bond atomName1="CL" atomName2="H3"/>
        <ExternalBond atomName="CL"/></Residue></Residues></ForceField>"""
    forcefield = CpHForceField(FF19SB_CONSTPH, io.StringIO(ligand))
    given = _capped("CYS")
    given = app.Modeller(given.topology, given.positions)
    given.delete([a for a in given.topology.atoms() if a.name == "HG"])
    topology, x = given.topology, _numbers(given.positions)
    ca, cb, sg = (x[next(a.index for a in topology.atoms() if a.name == n and a.residue.index == 1)]
                  for n in ("CA", "CB", "SG"))
    sulfur = next(a for a in topology.atoms() if a.name == "SG")
    residue = topology.addResidue("LIG", topology.addChain("L"))
    carbon = topology.addAtom("CL", app.element.carbon, residue)
    placed = [_place_atom(ca, cb, sg, 0.181, 100.0, 180.0)]
    topology.addBond(sulfur, carbon)
    for name, torsion in (("H1", 60.0), ("H2", 180.0), ("H3", 300.0)):
        topology.addBond(carbon, topology.addAtom(name, app.element.hydrogen, residue))
        placed.append(_place_atom(cb, sg, placed[0], 0.109, 109.5, torsion))
    structure = _side_by_side(
        app.Modeller(topology, [mm.Vec3(*(float(v) for v in p)) for p in [*x, *placed]] * u.nanometer),
        _capped("CYS"), spacing=3.0)

    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(ValueError, match=r"CYS 2 \(index 1\) cannot titrate, because its sulfur is bonded to another residue"):
        modeller.addTitratableHydrogens(forcefield, residues=[list(modeller.topology.residues())[1]])
    with pytest.warns(UserWarning, match=r"\['CYS 2 \(index 1\)'\] are left out, because their sulfur is bonded") as caught:
        modeller.addTitratableHydrogens(forcefield, platform=REFERENCE)
    assert len(caught) == 1
    assert [s.residueIndex for s in modeller.getTitrationSites()] == [5]
    assert [r.index for r in modeller.topology.residues() if "HG" in {a.name for a in r.atoms()}] == [5]
    assert [t.name for t in forcefield.getMatchingTemplates(modeller.topology)][1] == "CYX"


def test_chain_end_cystine_does_not_titrate(ff):
    # The side chains are at chain ends. The termini belong to a cystine, for which the force field
    # has no template with four proton placements.
    given = _terminal_cystine()
    modeller = CpHModeller(given.topology, given.positions)
    with pytest.warns(UserWarning, match="termini=True selects no terminus, because"), \
            pytest.warns(UserWarning, match="at chain ends") as caught:
        modeller.addTitratableHydrogens(ff, termini=True, platform=REFERENCE)
    assert len(caught) == 2 and modeller.getTitrationSites() == []
    assert not [a for a in modeller.topology.atoms() if a.name in C_DUMMIES | {"HG"}]


@pytest.mark.parametrize("residue", ["LYS", "HIS", "ASP", "CYS", "TYR", "GLU"])
@pytest.mark.parametrize("end", ["N", "C"])
def test_chain_end_side_chain_does_not_titrate(amber10, residue, end):
    # The side-chain states are those of a residue inside a chain. On a terminal residue they would
    # overwrite the charges of the terminal amine or carboxylate (lysozyme's Lys1 carried +1.43).
    index = 0 if end == "N" else 1
    structure = _terminal_peptide(residue, end)
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.warns(UserWarning, match="are left out, because they are at chain ends") as caught:
        modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    assert len(caught) == 1 and modeller.getTitrationSites() == []
    # The residue is prepared as an ordinary residue, without a constant-pH name or a dummy proton.
    prepared = list(modeller.topology.residues())[index]
    assert prepared.name == residue
    assert not {a.name for a in prepared.atoms()} & {"HD11", "HD12", "HD21", "HD22", "HE11", "HE12", "HE21", "HE22"}
    # Selecting this residue explicitly is refused, both as an object and by its index.
    structure = _terminal_peptide(residue, end)
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(ValueError, match="is at a chain end"):
        modeller.addTitratableHydrogens(amber10, residues=[list(modeller.topology.residues())[index]],
                                        platform=REFERENCE)
    with pytest.raises(ValueError, match="side chains of the chain-terminal residues"):
        modeller._addTitratableHydrogens(amber10, [index], platform=REFERENCE)
    assert [r.name for r in modeller.topology.residues()] == [r.name for r in structure.topology.residues()]


# ---------------------------------------------------------------------------
# termini=
# ---------------------------------------------------------------------------

def _two_ends():
    """Return ALA-NME, ACE-GLY and a capped aspartate: an N terminus, a C terminus and a side chain."""
    return _side_by_side(_pdb("ALA-NME.pdb"), _pdb("ACE-GLY.pdb"), _capped("ASP"))


def test_termini_accepts_false_true_or_list(ff):
    assert [s.residueName for s in _prepared(ff, _two_ends()).getTitrationSites()] == ["AS4"]
    assert [s.residueName for s in _prepared(ff, _two_ends(), termini=False).getTitrationSites()] == ["AS4"]
    everything = _prepared(ff, _two_ends(), termini=True)
    sites = everything.getTitrationSites()
    assert [(s.residueIndex, s.residueName, s.family) for s in sites] == \
        [(0, "NALA", "NTERM"), (3, "CGLY4", "CTERM_GLY"), (5, "AS4", None)]
    assert _fit(everything, sites)
    # The residues keep their names. The protons of the N terminus are named as in its template.
    residues = list(everything.topology.residues())
    assert [residues[i].name for i in (0, 3, 5)] == ["ALA", "GLY", "AS4"]
    assert {"H1", "H2", "H3"} <= {a.name for a in residues[0].atoms()}
    assert C_DUMMIES <= {a.name for a in residues[3].atoms()}

    structure = _two_ends()
    modeller = CpHModeller(structure.topology, structure.positions)
    residues = list(modeller.topology.residues())
    modeller.addTitratableHydrogens(ff, residues=[], termini=[(residues[3], "C"), [residues[3], "C"]], platform=REFERENCE)
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(3, "CGLY4")]
    assert "H3" in {a.name for a in list(modeller.topology.residues())[0].atoms()}     # all residues have their hydrogens


def test_c_terminus_dummies_follow_amber_convention(ff):
    # Check the protons as they are placed, before anything turns or relaxes them.
    given = _pdb("ACE-GLY.pdb")
    modeller = CpHModeller(given.topology, given.positions)
    modeller._addTitratableHydrogens(ff, [], [(1, "C")], platform=REFERENCE, fixOrientation=False, relax=False)
    atoms = {a.name: a.index for a in list(modeller.topology.residues())[1].atoms()}
    x = _numbers(modeller.positions)
    for oxygen, (cis, trans) in (("O", ("HO2", "HO1")), ("OXT", ("HXT2", "HXT1"))):
        for proton, want in ((cis, 0.0), (trans, 180.0)):
            angle = _dihedral_deg(*(x[atoms[n]] for n in ("CA", "C", oxygen, proton)))
            assert abs((angle - want + 180.0) % 360.0 - 180.0) < 1.0, (proton, angle)
            assert np.linalg.norm(x[atoms[oxygen]] - x[atoms[proton]]) == pytest.approx(0.096, abs=1e-5)
    names = [a.name for a in list(modeller.topology.residues())[1].atoms()]
    assert names[names.index("O"):names.index("O") + 3] == ["O", "HO1", "HO2"]       # each proton follows its oxygen
    assert names[names.index("OXT"):] == ["OXT", "HXT1", "HXT2"]
    # Check them again as the public call leaves them.
    modeller = _prepared(ff, _pdb("ACE-GLY.pdb"), residues=[], termini=True)
    atoms = {a.name: a.index for a in list(modeller.topology.residues())[1].atoms()}
    x = _numbers(modeller.positions)
    for oxygen, (cis, trans) in (("O", ("HO2", "HO1")), ("OXT", ("HXT2", "HXT1"))):
        for proton, want in ((cis, 0.0), (trans, 180.0)):
            angle = _dihedral_deg(*(x[atoms[n]] for n in ("CA", "C", oxygen, proton)))
            assert abs((angle - want + 180.0) % 360.0 - 180.0) < 30.0, (proton, angle)
    bonded = {frozenset((a.name, b.name)) for a, b in modeller.topology.bonds() if a.residue.index == 1}
    assert {frozenset(pair) for pair in (("O", "HO1"), ("O", "HO2"), ("OXT", "HXT1"), ("OXT", "HXT2"))} <= bonded


def test_flat_c_terminus_dummies_lie_in_plane(ff):
    # The structures from tleap have their carboxyl group at z = 0. In single precision, a round-off
    # of -1e-17 nm places an atom at the far edge of the box. The CPU platform of OpenMM then misses
    # some neighbors of a proton.
    structure = _terminal_peptide("LYS", "C")
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller._addTitratableHydrogens(ff, [], [(1, "C")], platform=REFERENCE, relax=False)
    z = _numbers(modeller.positions)[[a.index for a in modeller.topology.atoms() if a.name in C_DUMMIES], 2]
    assert len(z) == 4 and np.all(z == 0.0) and not np.any(np.signbit(z))


ADDED_ATOMS_CASES = [
    # the structure, the atoms removed from it, the selection and the atoms that are added
    ("ACE-ASP-NME.pdb", (), {}, {(1, name) for name in ("HD11", "HD12", "HD21", "HD22")}),
    ("ACE-LYS-NME.pdb", ((1, "HZ1"), (1, "HB2")), {}, {(1, "HZ1"), (1, "HB2")}),
    ("ACE-GLY.pdb", (), {"residues": [], "termini": True}, {(1, name) for name in C_DUMMIES}),
    ("ACE-GLY.pdb", ((1, "HA2"),), {"residues": [], "termini": True}, {(1, name) for name in C_DUMMIES | {"HA2"}}),
]


@pytest.mark.parametrize("file, lacking, selection, added", ADDED_ATOMS_CASES,
                         ids=["the dummies of a side chain", "hydrogens that a side chain lacks",
                              "the dummies of a C terminus", "the dummies of a C terminus and a hydrogen it lacks"])
def test_relaxation_moves_exactly_the_added_atoms(ff, monkeypatch, file, lacking, selection,
                                                                        added):
    # OpenMM adds some hydrogens, and the dummies of a C terminus are added afterwards in a second
    # topology. Both are added atoms. A single relaxation receives all of them and none of the
    # original atoms.
    relaxed = []
    original = modeller_module._relaxHydrogens

    def recorded(topology, positions, forcefield, mobile, **kwargs):
        before = [tuple(positions[i]) for i in mobile]
        original(topology, positions, forcefield, mobile, **kwargs)
        atoms = list(topology.atoms())
        relaxed.append({(atoms[i].residue.index, atoms[i].name): tuple(positions[i]) != was
                        for i, was in zip(mobile, before)})
    monkeypatch.setattr(modeller_module, "_relaxHydrogens", recorded)

    given = _pdb(file)
    structure = app.Modeller(given.topology, given.positions)
    structure.delete([a for a in structure.topology.atoms() if (a.residue.index, a.name) in lacking])
    there = {(a.residue.index, a.name) for a in structure.topology.atoms()}
    modeller = _prepared(ff, structure, **selection)
    assert {(a.residue.index, a.name) for a in modeller.topology.atoms()} - there == added
    (moved,) = relaxed
    assert set(moved) == added
    # The dummies of a C terminus are placed at the angles of the convention, with a bond of 0.096
    # nm. This is not their equilibrium position in the force field, so the relaxation moves each of
    # them.
    assert all(moved[key] for key in added if key[1] in C_DUMMIES)
    assert any(moved.values())


def test_force_field_without_termini_titrates_no_terminus(amber10):
    with pytest.warns(UserWarning, match="termini=True selects no terminus, because"):
        modeller = _prepared(amber10, _capped("ASP"), termini=True)
    assert [s.residueName for s in modeller.getTitrationSites()] == ["AS4"]


@pytest.mark.parametrize("termini, error, message", [
    (None, TypeError, "termini= must be False"),
    ("N", TypeError, "termini= must be False"),
    (1, TypeError, "termini= must be False"),
    ([(0, "N")], TypeError, r"list\(modeller.topology.residues\(\)\)\[index\]"),
    (["N"], TypeError, r"termini=\[\(residue, 'N'\)\]"),
    ([("N", 0)], TypeError, "pairs"),
    ([(True, "N")], TypeError, r"pairs, but it contains \(True, 'N'\)\.$"),
    ([True], TypeError, r"pairs, but it contains True\.$"),
])
def test_invalid_termini_type_is_refused(ff, termini, error, message):
    structure = _two_ends()
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(error, match=message):
        modeller.addTitratableHydrogens(ff, termini=termini, platform=REFERENCE)


def test_untitratable_terminus_is_refused_with_reason(ff):
    structure = _two_ends()
    modeller = CpHModeller(structure.topology, structure.positions)
    residues = list(modeller.topology.residues())
    with pytest.raises(TypeError, match=r"termini=\[\(residue, 'N'\)\]"):
        modeller.addTitratableHydrogens(ff, termini=[residues[0]], platform=REFERENCE)
    with pytest.raises(ValueError, match="A terminus must be 'N' or 'C', not 'n'"):
        modeller.addTitratableHydrogens(ff, termini=[(residues[0], "n")], platform=REFERENCE)
    # The C terminus is bonded to NME. The message names the residue, as the call does, and not only
    # an index.
    with pytest.raises(ValueError, match=r"^The C terminus of ALA 1.*\(index 0\) cannot titrate, because the residue is not at the C end of a "
                                         r"chain\. The termini that can titrate are the N terminus of ALA 1.*\(index 0\), the C terminus of GLY "
                                         r"2.*\(index 3\)\.$"):
        modeller.addTitratableHydrogens(ff, termini=[(residues[0], "C")], platform=REFERENCE)
    with pytest.raises(ValueError, match="not belong to the topology of this modeller"):
        modeller.addTitratableHydrogens(ff, termini=[(list(_two_ends().topology.residues())[0], "N")],
                                        platform=REFERENCE)
    # a terminus under a force field that titrates no termini
    with pytest.raises(ValueError, match=r"^The N terminus of ALA 1.*cannot titrate, because the force field has no protonation states for it\. "
                                         r"The force field titrates no terminus of this structure\.$"):
        modeller.addTitratableHydrogens(CpHForceField(AMBER10_CONSTPH), termini=[(residues[0], "N")],
                                        platform=REFERENCE)
    # a C terminus without its second oxygen
    structure = _pdb("ACE-GLY.pdb")
    bare = app.Modeller(structure.topology, structure.positions)
    bare.delete([a for a in bare.topology.atoms() if a.name == "OXT"])
    modeller = CpHModeller(bare.topology, bare.positions)
    with pytest.raises(ValueError, match=r"The C terminus of GLY 2.*cannot titrate, because it lacks OXT, the second oxygen of the C terminus\. "
                                         r"The force field titrates no terminus"):
        modeller.addTitratableHydrogens(ff, termini=[(list(modeller.topology.residues())[1], "C")], platform=REFERENCE)


def test_one_residue_chain_cannot_titrate_both_termini(ff):
    structure = _pdb("ACE-ALA.pdb")
    alone = app.Modeller(structure.topology, structure.positions)
    alone.delete([r for r in alone.topology.residues() if r.name == "ACE"])
    modeller = CpHModeller(alone.topology, alone.positions)
    residue = list(modeller.topology.residues())[0]
    with pytest.raises(ValueError, match=r"the residue ALA 2.*\(index 0\) would titrate"):
        modeller.addTitratableHydrogens(ff, termini=[(residue, "N"), (residue, "C")], platform=REFERENCE)
    # The selection by index is refused in the same way. The public method passes indices to it.
    with pytest.raises(ValueError, match=r"^Both termini of the residues \[0\] would titrate, but"):
        CpHModeller(alone.topology, alone.positions)._addTitratableHydrogens(
            ff, [], [(0, "N"), (0, "C")], platform=REFERENCE)
    # With all termini selected, both are left out with a warning that gives no advice. The residue
    # is at both ends of its chain, and OpenMM has no template for it, whichever terminus is
    # selected.
    for termini in (True, np.True_):
        with pytest.warns(UserWarning, match="No residue of this structure titrates, because "), \
                pytest.warns(UserWarning, match=r"termini of \['ALA 2.*\(index 0\)'\] are left out.*\.$"):
            with pytest.raises(ValueError, match="No template found"):
                modeller.addTitratableHydrogens(ff, termini=termini, platform=REFERENCE)
    with pytest.raises(ValueError, match="No template found"):
        modeller.addTitratableHydrogens(ff, termini=[(residue, "N")], platform=REFERENCE)


def test_c_terminus_is_found_by_second_oxygen(ff):
    # The oxygens are named OT1 and OT2 as in CHARMM, with an acid proton on the second. The
    # topology is built without PDBFile, which would rename them.
    structure = _with_acid_proton(_terminal_peptide("ALA", "C"))
    for atom in structure.topology.atoms():
        if atom.residue.name == "ALA":
            atom.name = {"O": "OT1", "OXT": "OT2", "HXT": "HT2"}.get(atom.name, atom.name)
    modeller = _prepared(ff, structure, residues=[], termini=True)
    names = {a.name for a in list(modeller.topology.residues())[1].atoms()}
    assert "HT2" not in names and {"O", "OXT"} | C_DUMMIES <= names
    assert [s.residueName for s in modeller.getTitrationSites()] == ["CALA4"]


# ---------------------------------------------------------------------------
# A single successful call, and failed calls that change nothing
# ---------------------------------------------------------------------------

def test_second_call_is_refused_failed_call_can_be_retried(ff):
    structure = _six()
    names = [r.name for r in structure.topology.residues()]
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(RuntimeError, match=r"no titration sites yet\. Call addTitratableHydrogens"):
        modeller.getTitrationSites()
    topology, positions = modeller.topology, modeller.positions
    before = _described(topology), _numbers(positions)

    # a late failure, after the renaming, the clearing and Modeller.addHydrogens
    def fails(*args, **kwargs):
        raise OSError("no such platform")
    original = modeller_module._orientCarboxylProtons
    modeller_module._orientCarboxylProtons = fails
    try:
        with pytest.raises(OSError, match="no such platform"):
            modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    finally:
        modeller_module._orientCarboxylProtons = original
    assert modeller.topology is topology and modeller.positions is positions
    assert modeller.topology is structure.topology
    assert _described(topology) == before[0] and np.array_equal(_numbers(positions), before[1])
    assert [r.name for r in structure.topology.residues()] == names
    with pytest.raises(RuntimeError, match="no titration sites yet"):
        modeller.getTitrationSites()

    # The same call now succeeds, and any further call is refused.
    modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert len(modeller.getTitrationSites()) == 6
    assert _described(topology) == before[0], "the caller's topology is not the one that was changed"
    prepared = _described(modeller.topology), _numbers(modeller.positions)
    for call in (lambda: modeller.addTitratableHydrogens(ff, platform=REFERENCE),
                 lambda: modeller.addTitratableHydrogens(ff, residues=[], platform=REFERENCE),
                 lambda: modeller._addTitratableHydrogens(ff, [1])):
        with pytest.raises(RuntimeError, match="already called on this modeller"):
            call()
    assert (_described(modeller.topology), _numbers(modeller.positions))[0] == prepared[0]
    assert np.array_equal(_numbers(modeller.positions), prepared[1])
    assert len(modeller.getTitrationSites()) == 6


def test_refused_selection_keeps_caller_residue_names(ff):
    structure = _six()
    modeller = CpHModeller(structure.topology, structure.positions)
    carbon = next(a for a in list(modeller.topology.residues())[4].atoms() if a.name == "CD")
    plain = app.Modeller(modeller.topology, modeller.positions)
    plain.delete([carbon])
    modeller = CpHModeller(plain.topology, plain.positions)
    names = [r.name for r in plain.topology.residues()]
    with pytest.raises(ValueError, match=r"GLU 2.*\(index 4\) lacks heavy atoms of its protonation states: \['CD'\]"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert [r.name for r in modeller.topology.residues()] == names == [r.name for r in plain.topology.residues()]
    assert modeller.topology is plain.topology


def test_mismatched_positions_and_topology_are_refused(ff):
    structure = _capped("ASP")
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.positions = modeller.positions[:-1]
    with pytest.raises(ValueError, match="23 positions, but its topology has 24 atoms"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)


# ---------------------------------------------------------------------------
# Positions of the existing atoms
# ---------------------------------------------------------------------------

def _in_single_precision(monkeypatch):
    """Make Modeller.addHydrogens return positions rounded to single precision, as a GPU platform
    does."""
    original = app.Modeller.addHydrogens

    def rounded(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        x = np.array(self.positions.value_in_unit(u.nanometer), dtype=np.float32).astype(float)
        self.positions = [mm.Vec3(*row) for row in x] * u.nanometer
        return result
    monkeypatch.setattr(app.Modeller, "addHydrogens", rounded)


def _positions_by_name(topology, positions):
    x = _numbers(positions)
    return {(a.residue.index, a.name): tuple(x[a.index]) for a in topology.atoms()}


def test_existing_atom_positions_are_bitwise_unchanged(ff, monkeypatch):
    _in_single_precision(monkeypatch)
    structure = _side_by_side(_capped("ASP"), _capped("HIS"), _pdb("ACE-GLY.pdb"))
    given = _positions_by_name(structure.topology, structure.positions)
    assert any(np.float32(v) != v for xyz in given.values() for v in xyz)     # rounding to single precision would be visible
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.addTitratableHydrogens(ff, termini=True, platform=REFERENCE)
    after = _positions_by_name(modeller.topology, modeller.positions)
    assert len(after) > len(given)
    assert {key: after[key] for key in given} == given
    # Only the titratable protons were added, at the positions that the force field gives them.
    added = sorted(name for _, name in set(after) - set(given))
    assert added == sorted(["HD11", "HD12", "HD21", "HD22", "HD1", "HO1", "HO2", "HXT1", "HXT2"])


def test_relaxation_writes_back_added_atoms_only(ff, monkeypatch):
    # A platform in single precision returns every atom rounded, including the fixed ones. The CPU
    # platform does not, because it keeps the positions in double precision. This minimizer leaves
    # the context with rounded positions on any platform.
    class Rounding:
        @staticmethod
        def minimize(context, *arguments):
            mm.LocalEnergyMinimizer.minimize(context, *arguments)
            x = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
            context.setPositions(np.array(x, dtype=np.float32).astype(float))
    monkeypatch.setattr(modeller_module, "LocalEnergyMinimizer", Rounding)

    structure = _side_by_side(_capped("TYR"), _capped("CYS"))
    plain = app.Modeller(structure.topology, structure.positions)
    plain.delete([a for a in plain.topology.atoms() if a.name in ("HH", "HG")])
    given = _positions_by_name(plain.topology, plain.positions)
    assert any(np.float32(v) != v for xyz in given.values() for v in xyz)     # rounding to single precision would be visible
    modeller = CpHModeller(plain.topology, plain.positions)
    modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    after = _positions_by_name(modeller.topology, modeller.positions)
    assert {key: after[key] for key in given} == given
    added = {key: after[key] for key in set(after) - set(given)}
    assert sorted(name for _, name in added) == ["HG", "HH"]
    assert all(np.float32(v) == v for xyz in added.values() for v in xyz)     # the positions of these two come from the relaxation


@pytest.mark.parametrize("exchanged", [False, True], ids=["names that lie on the template", "names that do not"])
def test_added_atoms_are_identified_by_index_not_name(ff, monkeypatch, exchanged):
    # The N terminus has only one of its three protons, so OpenMM adds two. If the atom names of the
    # residue fit its template, the existing proton keeps its name. If they do not fit (HA and HB1
    # are exchanged), every atom is renamed according to the template match. A new proton may then
    # get the old name of the existing one. Identified by name, it would be mistaken for the
    # existing proton and would not be relaxed. The matcher decides which proton gets which name.
    # The test therefore uses two names, and for at least one of them the existing proton loses its
    # name.
    relaxed = []
    original = modeller_module._relaxHydrogens

    def recorded(topology, positions, forcefield, mobile, **kwargs):
        relaxed.append([(a.name, tuple(positions[a.index])) for a in topology.atoms() if a.index in set(mobile)])
        return original(topology, positions, forcefield, mobile, **kwargs)
    monkeypatch.setattr(modeller_module, "_relaxHydrogens", recorded)

    kept_its_name = []
    for name in ("H2", "H3"):
        structure = _pdb("ALA-NME.pdb")
        plain = app.Modeller(structure.topology, structure.positions)
        protons = [a for a in plain.topology.atoms() if a.residue.index == 0 and a.name in ("H", "H1", "H2", "H3")]
        assert len(protons) == 3
        plain.delete(protons[:2])
        kept = next(a for a in plain.topology.atoms() if a.residue.index == 0 and a.name in ("H", "H1", "H2", "H3"))
        kept.name = name
        if exchanged:
            for atom in list(plain.topology.residues())[0].atoms():
                atom.name = {"HA": "HB1", "HB1": "HA"}.get(atom.name, atom.name)
        where = tuple(_numbers(plain.positions)[kept.index])
        count = plain.topology.getNumAtoms()

        del relaxed[:]
        modeller = CpHModeller(plain.topology, plain.positions)
        modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)

        assert modeller.topology.getNumAtoms() == count + 2
        (mobile,) = relaxed
        assert len(mobile) == 2 and all(xyz != where for _, xyz in mobile)
        first = list(modeller.topology.residues())[0]
        amine = {a.name: tuple(_numbers(modeller.positions)[a.index]) for a in first.atoms()
                 if a.name in ("H1", "H2", "H3")}
        assert len(amine) == 3 and list(amine.values()).count(where) == 1
        assert {name for name, _ in mobile} == {name for name, xyz in amine.items() if xyz != where}
        kept_its_name.append(amine[name] == where)
        # each atom has the name that the template gives it
        bonded = {frozenset((a.name, b.name)) for a, b in modeller.topology.bonds() if a.residue is first is b.residue}
        assert bonded == {frozenset(pair) for pair in (
            ("N", "H1"), ("N", "H2"), ("N", "H3"), ("N", "CA"), ("CA", "HA"), ("CA", "CB"), ("CA", "C"),
            ("CB", "HB1"), ("CB", "HB2"), ("CB", "HB3"), ("C", "O"))}
        assert [s.residueName for s in modeller.getTitrationSites()] == ["NALA"]
    assert kept_its_name == [True, True] if not exchanged else not all(kept_its_name)


def test_wrong_basin_dummy_is_turned_alone(amber10):
    given = amber_input("AS4")
    x = [mm.Vec3(*p) for p in _numbers(given.positions)]
    atoms = {a.name: a.index for a in given.topology.atoms() if a.residue.name == "AS4"}
    x[atoms["HD11"]], x[atoms["HD12"]] = x[atoms["HD12"]], x[atoms["HD11"]]      # exchange the labels
    modeller = CpHModeller(given.topology, x * u.nanometer)
    modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    after = _numbers(modeller.positions)
    moved = sorted(a.name for a in modeller.topology.atoms() if tuple(after[a.index]) != tuple(x[a.index]))
    assert moved == ["HD11", "HD12"]
    def angle(name):
        return _dihedral_deg(*(after[atoms[n]] for n in ("CB", "CG", "OD1", name)))
    assert abs(angle("HD12")) < 90.0 < abs(angle("HD11"))
    # The private call can skip these stages. Without the turn, the labels stay as they were.
    modeller = CpHModeller(given.topology, x * u.nanometer)
    modeller._addTitratableHydrogens(amber10, [1], fixOrientation=False, addHydrogens=False)
    assert np.array_equal(_numbers(modeller.positions), np.array(x))
    assert [s.residueName for s in modeller.getTitrationSites()] == ["AS4"]


def test_dummies_in_same_basin_are_separated(amber10):
    # Modeller.addHydrogens can place both dummies of an oxygen in the same basin. Exchanging them
    # does not separate them. The dummy in the wrong basin is rotated about the C-O bond, which
    # keeps its bond length and angle.
    given = amber_input("AS4")
    x = [mm.Vec3(*p) for p in _numbers(given.positions)]
    atoms = {a.name: a.index for a in given.topology.atoms() if a.residue.name == "AS4"}
    x[atoms["HD11"]] = _rotate_about_axis(x[atoms["HD11"]], x[atoms["CG"]], x[atoms["OD1"]], 180.0)

    def angle(positions, name):
        return _dihedral_deg(*(positions[atoms[n]] for n in ("CB", "CG", "OD1", name)))

    def bond(positions, name):
        return float(np.linalg.norm(np.array(positions[atoms["OD1"]]) - np.array(positions[atoms[name]])))

    assert abs(angle(x, "HD11")) < 90.0 and abs(angle(x, "HD12")) < 90.0          # both are cis
    modeller = CpHModeller(given.topology, x * u.nanometer)
    modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    after = _numbers(modeller.positions)
    assert sorted(a.name for a in modeller.topology.atoms() if tuple(after[a.index]) != tuple(x[a.index])) == ["HD11"]
    assert abs(angle(after, "HD12")) < 90.0 < abs(angle(after, "HD11"))
    assert bond(after, "HD11") == pytest.approx(bond(x, "HD11"), abs=1e-9)


def test_position_units_are_respected(amber10):
    given = amber_input("AS4", strip=TITRATABLE_PROTONS["AS4"])
    random.seed(3)
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    random.seed(3)
    other = CpHModeller(given.topology, given.positions.in_units_of(u.angstrom))
    other.addTitratableHydrogens(amber10, platform=REFERENCE)
    assert other.positions.unit == u.nanometer
    assert np.allclose(_numbers(other.positions), _numbers(modeller.positions), rtol=0.0, atol=1e-9)
    # a plain array of numbers is read in nanometers, as Modeller does
    random.seed(3)
    bare = CpHModeller(given.topology, _numbers(given.positions))
    bare.addTitratableHydrogens(amber10, platform=REFERENCE)
    assert np.array_equal(_numbers(bare.positions), _numbers(modeller.positions))


def test_platform_is_passed_to_both_contexts(amber10, monkeypatch):
    asked = []
    original = app.Modeller.addHydrogens

    def recorded(self, *args, **kwargs):
        asked.append(("addHydrogens", kwargs.get("platform")))
        return original(self, *args, **kwargs)

    class Recorded(mm.Context):
        def __init__(self, system, integrator, platform):
            asked.append(("relaxation", platform.getName()))
            super().__init__(system, integrator, platform)
    monkeypatch.setattr(app.Modeller, "addHydrogens", recorded)
    monkeypatch.setattr(modeller_module, "Context", Recorded)
    cpu = mm.Platform.getPlatformByName("CPU")
    for platform, expected in ((cpu, [("addHydrogens", cpu), ("relaxation", "CPU")]),
                               (None, [("addHydrogens", None), ("relaxation", "Reference")])):
        del asked[:]
        given = amber_input("AS4", strip=TITRATABLE_PROTONS["AS4"])
        CpHModeller(given.topology, given.positions).addTitratableHydrogens(amber10, platform=platform)
        assert asked == expected


# ---------------------------------------------------------------------------
# Residues that are protonated, incomplete or named differently
# ---------------------------------------------------------------------------

def test_dummies_replace_acid_proton_of_protonated_input(ff):
    # protonate an aspartate as Modeller.addHydrogens does at a low pH
    for name, proton, dummies in (("ASP", "HD2", ("HD11", "HD12", "HD21", "HD22")),
                                  ("GLU", "HE2", ("HE11", "HE12", "HE21", "HE22"))):
        given = _capped(name)
        plain = app.Modeller(given.topology, given.positions)
        plain.addHydrogens(pH=2.0, platform=REFERENCE)
        assert proton in {a.name for a in plain.topology.atoms()}
        modeller = CpHModeller(plain.topology, plain.positions)
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
        names = [a.name for a in list(modeller.topology.residues())[1].atoms()]
        assert proton not in names and set(dummies) <= set(names) and len(names) == len(set(names))
        assert len(modeller.getTitrationSites()) == 1


def test_selected_residue_gets_all_titratable_protons(ff):
    # A neutral lysine with OpenMM's two protons (HZ1, HZ2), a thiolate, a neutral histidine in
    # either tautomer and a histidine without a ring proton.
    lysine = app.Modeller(_capped("LYS").topology, _capped("LYS").positions)
    lysine.delete([a for a in lysine.topology.atoms() if a.name == "HZ3"])
    cysteine = app.Modeller(_capped("CYS").topology, _capped("CYS").positions)
    cysteine.delete([a for a in cysteine.topology.atoms() if a.name == "HG"])
    histidines = []
    for missing in (("HD1",), ("HE2",), ("HD1", "HE2")):
        histidine = app.Modeller(_capped("HIS").topology, _capped("HIS").positions)
        histidine.delete([a for a in histidine.topology.atoms() if a.name in missing])
        histidines.append(histidine)
    modeller = _prepared(ff, _side_by_side(lysine, cysteine, *histidines))
    residues = list(modeller.topology.residues())
    assert {"HZ1", "HZ2", "HZ3"} <= {a.name for a in residues[1].atoms()}
    assert "HG" in {a.name for a in residues[4].atoms()}
    for index in (7, 10, 13):
        assert residues[index].name == "HIP" and {"HD1", "HE2"} <= {a.name for a in residues[index].atoms()}
    assert _fit(modeller, modeller.getTitrationSites()) and len(modeller.getTitrationSites()) == 5


@pytest.mark.parametrize("keep", [(), ("HD1",), ("HE2",), ("HD1", "HE2")],
                         ids=["no-hydrogen", "HID", "HIE", "HIP"])
def test_any_input_histidine_is_built_as_hip(amber10, keep):
    # The histidine may have no hydrogen (as in a crystal structure), one ring proton (a neutral
    # tautomer) or both. At pH 7, Modeller.addHydrogens would choose a neutral tautomer. The
    # modeller therefore requests the form with both ring protons, which is the one that titrates.
    given = amber_input("HIP")
    if keep:
        drop = [a for a in given.topology.atoms() if a.name in {"HD1", "HE2"} - set(keep)]
    else:
        drop = [a for a in given.topology.atoms() if a.element is not None and a.element.symbol == "H"]
    given.delete(drop)
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    site, = modeller.getTitrationSites()
    assert site.residueName == "HIP" and site.getNumStates() == 3                # HIP, HID, HIE
    histidine = list(modeller.topology.residues())[1]
    assert histidine.name == "HIP" and {"HD1", "HE2"} <= {a.name for a in histidine.atoms()}
    assert [t.name for t in amber10.getMatchingTemplates(modeller.topology)] == ["ACE", "HIP", "NME"]


@pytest.mark.parametrize("standard, constph", [("ASP", "AS4"), ("GLU", "GL4")])
def test_missing_atoms_follow_titratable_name(amber10, standard, constph):
    # A carboxylate without its dummies, still under its standard name. The missing atoms are
    # determined from the states of the constant-pH name. A residue that does not titrate is missing
    # nothing.
    given = amber_input(constph, strip=TITRATABLE_PROTONS[constph], rename_to=standard, as_pdb=True)
    cap, residue, _ = given.topology.residues()
    assert _missingStateAtoms(amber10, residue) == sorted(TITRATABLE_PROTONS[constph])
    assert _missingStateAtoms(amber10, cap) == []
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    assert [_missingStateAtoms(amber10, r) for r in modeller.topology.residues()] == [[], [], []]
    # a missing heavy atom is listed together with the others
    modeller.delete([a for a in modeller.topology.atoms() if a.name == "CB"])
    assert _missingStateAtoms(amber10, list(modeller.topology.residues())[1]) == ["CB"]


def test_forced_variants_exist_in_openmm():
    app.Modeller._loadStandardHydrogenDefinitions()
    assert _FORCED_VARIANTS == {"HIP": "HIP", "LYS": "LYS", "CYS": "CYS"}
    for residue, variant in (("HIS", "HIP"), ("LYS", "LYS"), ("CYS", "CYS")):
        assert variant in app.Modeller._residueHydrogens[residue].variants
    # Tyrosine has no variants. AS4 and GL4 use the definitions that this module loads.
    assert not app.Modeller._residueHydrogens["TYR"].variants
    for name, geometry in CARBOXYL_GEOMETRY.items():
        defined = {h.name for h in app.Modeller._residueHydrogens[name].hydrogens}
        assert {h for _, pair in geometry["oxygens"] for h in pair} <= defined


def test_unknown_hydrogen_is_refused(ff):
    # With a forced variant, OpenMM removes a hydrogen with another name and adds none in its place.
    for name, old, new in (("LYS", "HZ1", "HZ4"), ("TYR", "HH", "HO"), ("ASP", "HB2", "HB1")):
        given = _capped(name)
        structure = app.Modeller(given.topology, given.positions)
        next(a for a in structure.topology.atoms() if a.name == old).name = new
        modeller = CpHModeller(structure.topology, structure.positions)
        with pytest.raises(ValueError, match=rf"{name} 2.*has hydrogens that are not in its protonation states: \['{new}'\]"):
            modeller.addTitratableHydrogens(ff, platform=REFERENCE)
        # OpenMM handles a residue that is not selected
        modeller.addTitratableHydrogens(ff, residues=[], platform=REFERENCE)


def test_missing_bonds_or_duplicate_atom_names_are_refused(ff):
    given = _capped("LYS")
    topology = app.Topology()
    chain = topology.addChain()
    new = {}
    for residue in given.topology.residues():
        r = topology.addResidue(residue.name, chain)
        for atom in residue.atoms():
            new[atom.index] = topology.addAtom(atom.name, atom.element, r)
    for a, b in given.topology.bonds():
        if "LYS" not in (a.residue.name, b.residue.name):
            topology.addBond(new[a.index], new[b.index])
    modeller = CpHModeller(topology, given.positions)
    with pytest.raises(ValueError, match=r"LYS 2.*\(index 1\) has no bonds between its atoms"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)

    structure = app.Modeller(_capped("TYR").topology, _capped("TYR").positions)
    next(a for a in structure.topology.atoms() if a.name == "HB3").name = "HB2"
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(ValueError, match=r"has the atom names \['HB2'\] more than once"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)


def test_untypable_structure_is_prepared_by_private_call(amber10):
    # The stages that build a System of the whole structure can be skipped. Here a ligand without a
    # template is next to a residue that has all its hydrogens.
    given = amber_input("AS4")
    structure = app.Modeller(given.topology, given.positions)
    ligand = app.Topology()
    ligand.addAtom("XE", app.element.xenon, ligand.addResidue("XEN", ligand.addChain()))
    structure.add(ligand, [mm.Vec3(3.0, 3.0, 3.0)] * u.nanometer)
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(ValueError, match="No template found"):
        modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    modeller._addTitratableHydrogens(amber10, [1], addHydrogens=False)
    assert [s.residueName for s in modeller.getTitrationSites()] == ["AS4"]
    # Without its hydrogens the residue is refused, and the message lists the missing atoms.
    bare = amber_input("AS4", strip=TITRATABLE_PROTONS["AS4"])
    modeller = CpHModeller(bare.topology, bare.positions)
    with pytest.raises(ValueError, match=r"lacks atoms of its protonation states: \['HD11', 'HD12', 'HD21', 'HD22'\]\. Its hydrogens were not added"):
        modeller._addTitratableHydrogens(amber10, [1], addHydrogens=False)
    # A missing heavy atom is also reported on this path. Adding hydrogens could not supply it.
    short = amber_input("AS4", strip=("OD2",))
    with pytest.raises(ValueError, match=r"lacks heavy atoms of its protonation states: \['OD2'\]"):
        CpHModeller(short.topology, short.positions)._addTitratableHydrogens(amber10, [1], addHydrogens=False)
    for indices, message in (([7], "out of range"), ([1, 1], "The residue indices .* were requested more than once"), ([0], "Cannot titrate the "
                             "residues"), ([True], "out of range"), ([1.0], "out of range"), ([-1], "out of range")):
        with pytest.raises(ValueError, match=message):
            modeller._addTitratableHydrogens(amber10, indices)
    # By index, a residue that does not titrate is refused. The public call leaves it out if it was
    # selected by name.
    ff19sb = CpHForceField(FF19SB_CONSTPH)
    with pytest.raises(ValueError, match="side chains of the chain-terminal residues"):
        CpHModeller(*_structure(_terminal_peptide("LYS", "N")))._addTitratableHydrogens(ff19sb, [0])
    with pytest.raises(ValueError, match=r"Cannot titrate the cysteines \[\(1, 'CYS'\)\]"):
        CpHModeller(*_structure(_disulfide_pair()))._addTitratableHydrogens(ff19sb, [1])
    with pytest.raises(ValueError, match=r"no protonation states for \['AS4'\]"):
        CpHModeller(*_structure(_capped("ASP")))._addTitratableHydrogens(CpHForceField("amber14-all.xml"), [1])
    with pytest.raises(ValueError, match="The termini .* were requested more than once"):
        CpHModeller(*_structure(_pdb("ALA-NME.pdb")))._addTitratableHydrogens(
            CpHForceField(FF19SB_CONSTPH), [], [(0, "N"), (0, "N")])
    # a terminus that the chain does not have, and a C terminus without its second oxygen
    with pytest.raises(ValueError, match=r"^Cannot titrate the termini \[\(0, 'C'\)\], because they are not chain ends for which the force field "
                                         r"has protonation states\. The titratable termini are \[\(0, 'N'\)\], as \(residue index, terminus\)\.$"):
        CpHModeller(*_structure(_pdb("ALA-NME.pdb")))._addTitratableHydrogens(ff19sb, [], [(0, "C")])
    bare = _terminal_peptide("ALA", "C")
    bare.delete([a for a in bare.topology.atoms() if a.name == "OXT"])
    with pytest.raises(ValueError, match=r"^Cannot titrate the termini \[\(1, 'C'\)\], because they are not chain ends for which the force field "
                                         r"has protonation states \(\[\(1, 'C'\)\] lack OXT, the second oxygen of the C terminus\)\. The "
                                         r"titratable termini are \[\], as \(residue index, terminus\)\.$"):
        CpHModeller(*_structure(bare))._addTitratableHydrogens(ff19sb, [], [(1, "C")])


def _structure(source):
    return source.topology, source.positions


# ---------------------------------------------------------------------------
# The sites after later changes to the structure
# ---------------------------------------------------------------------------

def _who(modeller, sites):
    """Return what identifies each site: residue name and ID, site name and the names of its atoms."""
    residues = list(modeller.topology.residues())
    return [(residues[s.residueIndex].name, residues[s.residueIndex].id, s.residueName,
             tuple(a.name for a in s.protonationStates[0].atoms)) for s in sites]


def test_sites_follow_structure_through_modeller_methods():
    forcefield = CpHForceField(FF19SB_CONSTPH, "amber19/opc.xml")
    structure = _side_by_side(_pdb("ALA-NME.pdb"), _pdb("ACE-GLY.pdb"), _capped("ASP"), _capped("HIS"), spacing=1.0)
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.addTitratableHydrogens(forcefield, termini=True, platform=REFERENCE)
    sites = modeller.getTitrationSites()
    who = _who(modeller, sites)
    assert [w[2] for w in who] == ["NALA", "CGLY4", "AS4", "HIP"]
    again = modeller.getTitrationSites()
    assert again == sites and all(a is not b for a, b in zip(again, sites))     # new objects at each call

    def unchanged():
        now = modeller.getTitrationSites()
        return _fit(modeller, now) and _who(modeller, now) == who

    # Add solvent and ions. The solute stays first, so even the atom indices do not change.
    modeller.addSolvent(forcefield, model="opc", padding=0.5 * u.nanometer, ionicStrength=0.3 * u.molar)
    waters = [r for r in modeller.topology.residues() if r.name == "HOH"]
    assert len(waters) > 100 and all(len(list(r.atoms())) == 4 for r in waters)     # OPC, with its site
    assert unchanged() and modeller.getTitrationSites() == sites
    # Add a molecule, add hydrogens and extra particles again and convert the water.
    xenon = app.Topology()
    xenon.addAtom("XE", app.element.xenon, xenon.addResidue("XEN", xenon.addChain("A"), "1"))
    modeller.add(xenon, [mm.Vec3(0.0, 0.0, 0.0)] * u.nanometer)
    assert unchanged()
    modeller.delete([r for r in modeller.topology.residues() if r.name == "XEN"])
    modeller.addHydrogens(forcefield, platform=REFERENCE)
    assert unchanged()
    modeller.addExtraParticles(forcefield)
    assert unchanged()
    if hasattr(app.Modeller, "convertWater"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            modeller.convertWater("tip3p")
        assert unchanged()
    # Delete atoms before the sites. The indices move and the sites follow.
    first = modeller.getTitrationSites()[0].protonationStates[0].atoms[0].index
    nme = next(r for r in modeller.topology.residues() if r.name == "NME")
    modeller.delete([a for a in nme.atoms() if a.name == "H1"])
    moved = modeller.getTitrationSites()
    assert unchanged() and moved[0].protonationStates[0].atoms[0].index == first
    assert moved[1].protonationStates[0].atoms[0].index == sites[1].protonationStates[0].atoms[0].index - 1
    # Delete the water, with delete() and a generator, and one prepared residue with it.
    histidine = next(r for r in modeller.topology.residues() if r.name == "HIP")
    modeller.deleteWater()
    assert not [r for r in modeller.topology.residues() if r.name == "HOH"] and unchanged()
    modeller.delete([histidine_atom for histidine_atom in next(
        r for r in modeller.topology.residues() if r.name == "HIP").atoms()])
    del histidine
    left = modeller.getTitrationSites()
    assert _fit(modeller, left) and _who(modeller, left) == who[:3]
    # A residue that lost an atom of its states has a site that cannot be built.
    aspartate = next(r for r in modeller.topology.residues() if r.name == "AS4")
    modeller.delete([a for a in aspartate.atoms() if a.name == "HD21"])
    with pytest.raises(ValueError, match=r"AS4 2 .*lacks the atom 'HD21'"):
        modeller.getTitrationSites()
    # After all these changes, the modeller still refuses a second call.
    with pytest.raises(RuntimeError, match="was already called on this modeller"):
        modeller.addTitratableHydrogens(forcefield, platform=REFERENCE)


def test_duplicate_residue_numbers_are_distinguished_by_order():
    # Three copies of one capped aspartate, so every chain ID and residue number occurs three times.
    forcefield = CpHForceField(FF19SB_CONSTPH)
    structure = _side_by_side(_capped("ASP"), _capped("ASP"), _capped("ASP"))
    modeller = CpHModeller(structure.topology, structure.positions)
    middle = list(modeller.topology.residues())[4]
    assert len({(r.chain.id, r.id, r.insertionCode) for r in modeller.topology.residues()}) == 3
    modeller.addTitratableHydrogens(forcefield, residues=[middle, list(modeller.topology.residues())[7]],
                                    platform=REFERENCE)
    assert [s.residueIndex for s in modeller.getTitrationSites()] == [4, 7]
    assert [r.name for r in modeller.topology.residues()][1::3] == ["ASP", "AS4", "AS4"]
    # Delete the first copy. The two remaining sites are now the first and second with their number.
    modeller.delete(list(modeller.topology.chains())[0:1])
    sites = modeller.getTitrationSites()
    assert [s.residueIndex for s in sites] == [1, 4] and _fit(modeller, sites)
    # Delete the middle one of the three. The remaining site is that of the last one.
    modeller.delete([list(modeller.topology.residues())[1]])
    sites = modeller.getTitrationSites()
    assert [s.residueIndex for s in sites] == [3] and _fit(modeller, sites)
    assert [r.name for r in modeller.topology.residues()] == ["ACE", "NME", "ACE", "AS4", "NME"]
    modeller.delete([a for a in modeller.topology.atoms()])
    assert modeller.getTitrationSites() == []


def test_assigned_topology_invalidates_sites(ff):
    modeller = _prepared(ff, _capped("ASP"))
    assert len(modeller.getTitrationSites()) == 1
    modeller.positions = modeller.positions                              # positions may be assigned
    modeller.topology = modeller.topology                                # and so may the current topology
    assert len(modeller.getTitrationSites()) == 1
    # Another topology cannot be followed, even if it looks identical.
    other = app.Modeller(modeller.topology, modeller.positions)
    other.add(modeller.topology, modeller.positions)
    modeller.topology, modeller.positions = other.topology, other.positions
    with pytest.raises(RuntimeError, match=r"a topology was assigned to modeller\.topology after addTitratableHydrogens\(\)\. Prepare the "
                                           r"structure again in a new one"):
        modeller.getTitrationSites()
    with pytest.raises(RuntimeError, match="no longer knows which residues are titratable"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    modeller.deleteWater()                                               # its methods still work
    # As the message says, a new modeller takes the structure as it is and adds nothing.
    count = modeller.topology.getNumAtoms()
    fresh = CpHModeller(modeller.topology, modeller.positions)
    fresh.addTitratableHydrogens(ff, platform=REFERENCE)
    assert fresh.topology.getNumAtoms() == count
    assert [(s.residueIndex, s.residueName) for s in fresh.getTitrationSites()] == [(1, "AS4"), (4, "AS4")]
    assert np.array_equal(_numbers(fresh.positions), _numbers(modeller.positions))

    # Before the call there is nothing to discard. A structure assigned directly is the one
    # prepared.
    modeller = CpHModeller(app.Topology(), [] * u.nanometer)
    given = _capped("GLU")
    modeller.topology, modeller.positions = given.topology, given.positions
    modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert [s.residueName for s in modeller.getTitrationSites()] == ["GL4"]
    # It gets the bonds that the constructor would have added. They are added in the modeller and
    # not in the topology of the caller, which the constructor never received.
    leap = app.PDBFile(os.path.join(AMBER_DIR, "ACE-AS4-NME_leap.pdb"))
    unbonded = _described(leap.topology)
    modeller = CpHModeller(app.Topology(), [] * u.nanometer)
    modeller.topology, modeller.positions = leap.topology, leap.positions
    modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert [s.residueName for s in modeller.getTitrationSites()] == ["AS4"]
    assert modeller.topology.getNumAtoms() == leap.topology.getNumAtoms()
    assert modeller.topology.getNumBonds() == amber_input("AS4").topology.getNumBonds()
    assert _described(leap.topology) == unbonded


def test_residue_changed_in_place_raises(ff):
    # A molecule is in front, so that what is deleted below is not next to a prepared residue.
    modeller = _prepared(ff, _side_by_side(_pdb("ALA-NME.pdb"), _capped("ASP"), _capped("TYR")))
    aspartate, tyrosine = (list(modeller.topology.residues())[i] for i in (3, 6))
    # The residue is renamed without the modeller, so the site is not returned under another name.
    aspartate.name = "ASP"
    with pytest.raises(RuntimeError, match=r"AS4 2.*is now ASP 2.*\(index 3\)"):
        modeller.getTitrationSites()
    # delete() still follows the residue, and after it gets its name back the sites are returned.
    modeller.delete(list(modeller.topology.residues())[:2])
    list(modeller.topology.residues())[1].name = "AS4"
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(1, "AS4"), (4, "TYR")]
    # A residue that is renumbered, in a relabeled chain, without the modeller is still the same
    # residue.
    tyrosine = list(modeller.topology.residues())[4]
    tyrosine.id, tyrosine.insertionCode, tyrosine.chain.id = "77", "B", "Q"
    sites = modeller.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in sites] == [(1, "AS4"), (4, "TYR")] and _fit(modeller, sites)
    # The methods of the modeller also keep following it under its new number.
    count = modeller.topology.getNumAtoms()
    modeller.delete([a for a in next(modeller.topology.residues()).atoms() if a.name == "H1"])
    assert modeller.topology.getNumAtoms() == count - 1
    modeller.addHydrogens(ff, platform=REFERENCE)
    assert modeller.topology.getNumAtoms() == count
    sites = modeller.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in sites] == [(1, "AS4"), (4, "TYR")] and _fit(modeller, sites)
    assert [(r.id, r.insertionCode, r.chain.id) for r in modeller.topology.residues()][4] == ("77", "B", "Q")
    # A residue that is moved from its place without the modeller is not searched for, and delete()
    # cannot follow it.
    modeller.topology._chains.reverse()
    with pytest.raises(RuntimeError, match=r"AS4 2.*is no longer at its place in the topology\. The topology was changed in a way that the "
                                           r"modeller could not follow"):
        modeller.getTitrationSites()
    modeller.delete([])
    with pytest.raises(RuntimeError, match=r"no longer at its place in the topology when delete\(\) was called\. Prepare the structure again in a "
                                           r"new one"):
        modeller.getTitrationSites()


def _two_lysines(ff, select):
    """Return two capped lysines with the same chain ID and residue numbers, one made titratable."""
    structure = _side_by_side(_capped("LYS"), _capped("LYS"))
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.addTitratableHydrogens(ff, residues=[list(modeller.topology.residues())[select]], platform=REFERENCE)
    assert [s.residueIndex for s in modeller.getTitrationSites()] == [select]
    return modeller


@pytest.mark.parametrize("change", ["id", "chain", "code", "every number"])
@pytest.mark.parametrize("select", [1, 4])
def test_sites_stay_on_same_residue_with_duplicate_numbers(ff, select, change):
    # A number, chain label or insertion code that is changed in place does not change which residue
    # it is. The prepared residue may take the number of the other one, or the reverse. The site
    # stays with the prepared residue.
    modeller = _two_lysines(ff, select)
    residues = list(modeller.topology.residues())
    if change == "id":
        residues[select].id = "22"
    elif change == "chain":
        residues[select].chain.id = "Z"
    elif change == "code":
        residues[5 - select].insertionCode = "B"
    else:
        for place, residue in enumerate(residues):                           # 1 2 3 1 2 3 becomes 0 1 2 11 12 13
            residue.id = str(int(residue.id) - 1 + (11 if place >= 3 else 0))
    sites = modeller.getTitrationSites()
    assert [s.residueIndex for s in sites] == [select] and _fit(modeller, sites)
    # Delete the other molecule, add hydrogens again and add a molecule. The site stays on its
    # residue.
    modeller.delete([list(modeller.topology.chains())[0 if select == 4 else 1]])
    modeller.addHydrogens(ff, platform=REFERENCE)
    modeller.add(_capped("LYS").topology, _capped("LYS").positions)
    sites = modeller.getTitrationSites()
    assert [s.residueIndex for s in sites] == [1] and _fit(modeller, sites)
    assert [a.name for a in list(modeller.topology.residues())[1].atoms()] == \
        [a.name for a in residues[select].atoms()]


def test_atoms_added_to_prepared_residue_are_refused(ff):
    # Delete the cap in front of a prepared lysine. The lysine itself is unchanged, but no System
    # can be built for it.
    modeller = _prepared(ff, _side_by_side(_capped("LYS"), _capped("TYR")))
    modeller.delete([next(modeller.topology.residues())])
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(0, "LYS"), (3, "TYR")]
    with pytest.raises(ValueError, match="No template found for residue 0"):
        ff.createSystem(modeller.topology)
    # With the hydrogens of a chain end, a System treats it as an N-terminal lysine, but its site
    # does not.
    modeller.addHydrogens(ff, platform=REFERENCE)
    assert ff.createSystem(modeller.topology).getNumParticles() == modeller.topology.getNumAtoms()
    with pytest.raises(ValueError, match=r"The residue LYS 2 \(index 0\) has atoms that it did not have when it was made titratable: \['H2', "
                                         r"'H3'\]\. They are not in the protonation states of its site, which are those of the residue template "
                                         r"'LYS'\. A System may use another template for the residue, or find none\. This happens, for example, "
                                         r"if the.*\. Prepare the structure again in a new modeller, CpHModeller\(modeller\.topology, "
                                         r"modeller\.positions\)\.$"):
        modeller.getTitrationSites()
    with pytest.raises(ValueError, match="has atoms that it did not have"):    # at every call
        modeller.getTitrationSites()
    # As the message says, a new modeller treats the residue as a chain end whose terminus may
    # titrate.
    fresh = CpHModeller(modeller.topology, modeller.positions)
    with pytest.warns(UserWarning, match=r"side chains of \['LYS 2 \(index 0\)'\] are left out"):
        fresh.addTitratableHydrogens(ff, termini=True, platform=REFERENCE)
    sites = fresh.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in sites] == [(0, "NLYS"), (3, "TYR")] and _fit(fresh, sites)
    assert fresh.topology.getNumAtoms() == modeller.topology.getNumAtoms()

    # A terminus on a histidine with one ring proton. The histidine then gets the other one, and a
    # System takes it as NHIP.
    peptide = _terminal_peptide("HIS", "N")
    modeller = CpHModeller(peptide.topology, peptide.positions)
    modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)
    assert [s.residueName for s in modeller.getTitrationSites()] == ["NHIE"]
    modeller.addHydrogens(ff, pH=6.0, platform=REFERENCE)
    with pytest.raises(ValueError, match=r"HIS 1.*has atoms that it did not have when it was made titratable: \['HD1'\]\..*those of the residue "
                                         r"template 'NHIE'"):
        modeller.getTitrationSites()

    # add an atom to a prepared residue manually
    modeller = _prepared(ff, _capped("TYR"), residues=[])
    assert modeller.getTitrationSites() == []
    modeller = _prepared(ff, _pdb("ACE-GLY.pdb"), termini=True)
    last = list(modeller.topology.residues())[-1]
    assert [s.residueName for s in modeller.getTitrationSites()] == ["CGLY4"]
    modeller.topology.addAtom("HX", app.element.hydrogen, last)
    with pytest.raises(ValueError, match=r"GLY 2.*has atoms that it did not have.*\['HX'\]\..*those of the residue template 'CGLY4'"):
        modeller.getTitrationSites()
    # The added atom may be other than a hydrogen. A second oxygen on the C of an inner residue
    # makes it a chain end for a System. The atom may also have a name that the residue already
    # contains. A System matches a template by the atoms and their bonds, not by their names.
    for name, element, given in (("OXT", app.element.oxygen, "TYR"), ("HA", app.element.hydrogen, "TYR"),
                                 ("OH", app.element.oxygen, "TYR")):
        modeller = _prepared(ff, _capped("TYR"), residues=[given])
        nme = list(modeller.topology.residues())[2]
        modeller.delete([nme])                                               # the residue is the last of its chain
        residue = list(modeller.topology.residues())[1]
        assert [s.residueName for s in modeller.getTitrationSites()] == ["TYR"]
        modeller.topology.addAtom(name, element, residue)
        with pytest.raises(ValueError, match=rf"TYR 2.*has atoms that it did not have when it was made titratable: \['{name}'\]\."):
            modeller.getTitrationSites()


@pytest.mark.parametrize("name, constph, plain, terminal", [
    ("ASP", "AS4", "ASP", "NASP"), ("GLU", "GL4", "GLU", "NGLU"), ("HIS", "HIP", "HIS", "NHIP")])
def test_constph_named_chain_end_gets_plain_name(ff, amber10, name, constph, plain,
                                                                             terminal):
    # Cutting off the cap in front of a prepared residue leaves a chain end. It has the constant-pH
    # name and the dummies. No chain-end template has these dummies, and OpenMM adds no hydrogens to
    # a residue named HIP.
    dummies = {h for _, pair in CARBOXYL_GEOMETRY.get(constph, {"oxygens": ()})["oxygens"] for h in pair}
    for forcefield, termini, expected in ((ff, True, [(0, terminal), (3, "TYR")]), (ff, False, [(3, "TYR")]),
                                          (amber10, False, [(3, "TYR")])):
        left = _prepared(forcefield, _side_by_side(_capped(name), _capped("TYR")))
        left.delete([next(left.topology.residues())])
        given = _described(left.topology)
        assert [r.name for r in left.topology.residues()][0] == constph
        modeller = CpHModeller(left.topology, left.positions)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            modeller.addTitratableHydrogens(forcefield, termini=termini, platform=REFERENCE)
        # One warning, which names the residue as the structure does. A histidine also gets a
        # warning about its charge.
        assert len(caught) == (2 if name == "HIS" else 1), [str(w.message) for w in caught]
        assert (f"The residues ['{constph} 2 (index 0)'] are at chain ends, and their side chains do not titrate, because "
                f"Protonica has no protonation states for the side chain of a chain-terminal residue. They are "
                f"prepared as {plain}" + (", without the dummy protons of their carboxyl groups." if dummies else ".")
                ) == str(caught[0].message)
        first = next(modeller.topology.residues())
        names = {a.name for a in first.atoms()}
        assert first.name == plain and not names & dummies and {"H2", "H3"} <= names
        if name == "HIS":
            assert {"HD1", "HE2"} <= names                                   # the ring protons it had
        sites = modeller.getTitrationSites()
        assert [(s.residueIndex, s.residueName) for s in sites] == expected and _fit(modeller, sites)
        assert forcefield.createSystem(modeller.topology).getNumParticles() == modeller.topology.getNumAtoms()
        assert _described(left.topology) == given                            # the input structure is unchanged
    # Given as an object, it is refused like any chain end, under the name the caller knows, and
    # without a warning.
    modeller = CpHModeller(left.topology, left.positions)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=rf"The residue {constph} 2 \(index 0\) is at a chain end"):
            modeller.addTitratableHydrogens(amber10, residues=[next(modeller.topology.residues())],
                                            platform=REFERENCE)
        # The private call prepares it in the same way, with the same warning.
        with pytest.raises(UserWarning, match=rf"The residues \['{constph} 2 \(index 0\)'\] are at chain ends"):
            modeller._addTitratableHydrogens(amber10, [3])
    with pytest.warns(UserWarning, match="are at chain ends"):
        modeller._addTitratableHydrogens(amber10, [3])
    assert [(r.name, s.residueName) for r, s in zip(modeller.topology.residues(), modeller.getTitrationSites())] == \
        [(plain, "TYR")]


def test_chain_end_keeping_its_name_warns(ff):
    # Two chain ends, one with a constant-pH name and one without. Each is named once.
    left = _prepared(ff, _side_by_side(_capped("ASP"), _capped("LYS")))
    left.delete([r for r in left.topology.residues() if r.name == "ACE"])
    modeller = CpHModeller(left.topology, left.positions)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    said = [str(w.message) for w in caught]
    assert len(said) == 2
    assert said[0].startswith("The residues ['AS4 2 (index 0)'] are at chain ends")
    assert said[1] == ("The side chains of ['LYS 2 (index 2)'] are left out, because they are at chain ends and "
                       "Protonica has no protonation states for the side chain of a chain-terminal residue. Their "
                       "termini can titrate (termini=).")
    assert modeller.getTitrationSites() == []


def test_sites_follow_residues_through_new_topology(ff, monkeypatch):
    # The modeller expects these things of a topology assigned by one of its methods. Each prepared
    # residue is at its place, with its number and name. It is also at the same position among the
    # residues with that number.
    def after(change):
        def method(self, *arguments, **keywords):
            other = app.Modeller(self.topology, self.positions)
            other.add(_capped("TYR").topology, _capped("TYR").positions)     # a new topology, as every method creates one
            change(other)
            self.topology, self.positions = other.topology, other.positions
        return method

    def renamed(other):
        list(other.topology.residues())[4].name = "LYN"

    def renumbered(other):
        list(other.topology.residues())[4].id = "9"

    def the_one_before_renumbered(other):
        list(other.topology.residues())[1].id = "9"

    def one_in_front(other):
        front = app.Modeller(_capped("TYR").topology, _capped("TYR").positions)
        front.delete(list(front.topology.residues())[1:])
        front.add(other.topology, other.positions)
        other.topology, other.positions = front.topology, front.positions

    def shorter(other):
        other.delete(list(other.topology.residues())[4:])

    for change, followed in ((lambda other: None, True), (renamed, False), (renumbered, False),
                             (the_one_before_renumbered, False), (one_in_front, False), (shorter, False)):
        modeller = _two_lysines(ff, 4)
        with monkeypatch.context() as patch:
            patch.setattr(app.Modeller, "addExtraParticles", after(change))
            modeller.addExtraParticles(ff)
        if followed:
            sites = modeller.getTitrationSites()
            assert [s.residueIndex for s in sites] == [4] and _fit(modeller, sites)
        else:
            with pytest.raises(RuntimeError, match="no longer knows which residues are titratable, because a titratable residue was not at its "
                                                   "place in the topology that one of the modeller's methods created"):
                modeller.getTitrationSites()

    # delete() reports which residues it keeps, and these must be the ones present afterwards.
    plain = app.Modeller.delete

    def deleting(indices):
        return lambda self, toDelete: plain(self, [list(self.topology.residues())[i] for i in indices])

    def number(residue):
        residue.id = "22"

    def name(residue):
        residue.name = "LYN"

    for select, other, asked, done, kept in (
            (4, None, [0, 1, 2], [0, 1, 2], [1]),            # the requested deletion, and the residue is followed
            (4, None, [3, 4, 5], [3, 4, 5], []),             # the residue is deleted with its site
            (1, None, [5], [0], None),                       # the same number of residues, but another one in its place
            (1, None, [3, 4, 5], [5], None),                 # more residues than expected, the first ones correct
            (1, number, [3, 4, 5], [0, 1, 2], None),         # a lysine with another number in its place
            (1, name, [3, 4, 5], [0, 1, 2], None)):          # a residue with the same number and another name in its place
        modeller = _two_lysines(ff, select)
        if other is not None:
            other(list(modeller.topology.residues())[4])
        with monkeypatch.context() as patch:
            patch.setattr(app.Modeller, "delete", deleting(done))
            modeller.delete([list(modeller.topology.residues())[i] for i in asked])
        if kept is None:
            with pytest.raises(RuntimeError, match=r"no longer knows which residues are titratable, because Modeller\.delete\(\) kept other "
                                                   r"residues than this modeller expected"):
                modeller.getTitrationSites()
        else:
            assert [s.residueIndex for s in modeller.getTitrationSites()] == kept
    # After delete(), the modeller follows the other methods as before.
    modeller = _two_lysines(ff, 4)
    modeller.delete(list(modeller.topology.residues())[:3])
    modeller.add(_capped("TYR").topology, _capped("TYR").positions)
    assert [s.residueIndex for s in modeller.getTitrationSites()] == [1]
    # Calling a Modeller method directly, without the modeller's own, counts as assigning a
    # topology.
    modeller = _two_lysines(ff, 4)
    app.Modeller.delete(modeller, [])
    with pytest.raises(RuntimeError, match="a topology was assigned to modeller.topology after"):
        modeller.getTitrationSites()


def test_copied_modeller_has_sites_for_its_own_structure(ff):
    import copy
    import pickle
    modeller = _prepared(ff, _side_by_side(_capped("TYR"), _capped("ASP")))
    sites = modeller.getTitrationSites()
    for kind, other in (("deep", copy.deepcopy(modeller)), ("pickled", pickle.loads(pickle.dumps(modeller))),
                        ("shallow", copy.copy(modeller))):
        assert other.getTitrationSites() == sites and _fit(other, other.getTitrationSites())
        assert (other.topology is modeller.topology) == (kind == "shallow")
        if kind == "deep":
            # OpenMM's deep copy of a topology keeps the bonds between the atoms of the original, so
            # no method of Modeller works on it. add() fails and delete() drops every bond.
            continue
        other.add(_capped("LYS").topology, _capped("LYS").positions)
        other.delete([a for a in next(other.topology.residues()).atoms() if a.name == "H1"])
        moved = other.getTitrationSites()
        assert [(s.residueIndex, s.residueName) for s in moved] == [(1, "TYR"), (4, "AS4")] and _fit(other, moved)
        assert moved[0].protonationStates[0].atoms[0].index == sites[0].protonationStates[0].atoms[0].index - 1
        assert modeller.getTitrationSites() == sites and _fit(modeller, sites)    # the original is unchanged


IRONS = """<ForceField>
 <AtomTypes>
  <Type name="iron2" class="iron2" element="Fe" mass="55.845"/>
  <Type name="iron3" class="iron3" element="Fe" mass="55.845"/>
 </AtomTypes>
 <Residues>
  <Residue name="FE2"><Atom name="FE" type="iron2" charge="2.0"/></Residue>
  <Residue name="FE3"><Atom name="FE" type="iron3" charge="3.0"/></Residue>
 </Residues>
 <NonbondedForce coulomb14scale="0.8333333333333334" lj14scale="0.5">
  <UseAttributeFromResidue name="charge"/>
  <Atom type="iron2" sigma="0.25" epsilon="0.05"/>
  <Atom type="iron3" sigma="0.25" epsilon="0.05"/>
 </NonbondedForce>
</ForceField>"""


def test_ambiguous_residue_gets_its_named_template(tmp_path, monkeypatch):
    (tmp_path / "irons.xml").write_text(IRONS)
    forcefield = CpHForceField(FF19SB_CONSTPH, str(tmp_path / "irons.xml"))

    def structure(acid=False, second="ALA-NME.pdb"):
        """Return ACE-ASP-NME, a second peptide (ALA-NME by default) and an iron ion, FE2 or FE3.

        The aspartate has no hydrogens, except for its acid proton with ``acid``."""
        bare = app.Modeller(*_structure(_capped("ASP")))
        if acid:
            bare.addHydrogens(pH=2.0, platform=REFERENCE)
        bare.delete([a for a in bare.topology.atoms() if a.residue.name == "ASP" and a.element.symbol == "H"
                     and a.name != "HD2"])
        assert ("HD2" in {a.name for a in bare.topology.atoms()}) == acid
        both = _side_by_side(bare, _pdb(second))
        iron = app.Topology()
        iron.addAtom("FE", app.element.iron, iron.addResidue("FE", iron.addChain("X"), "1"))
        both.add(iron, [mm.Vec3(4.0, 0.0, 0.0)] * u.nanometer)
        return CpHModeller(both.topology, both.positions)

    modeller = structure()
    with pytest.raises(Exception, match="Multiple non-identical matching templates found for residue 5"):
        modeller.addTitratableHydrogens(forcefield, platform=REFERENCE)
    # With the template named, hydrogens are added and relaxed. Both Systems of the call receive it.
    relaxed = []
    relax = modeller_module._relaxHydrogens
    monkeypatch.setattr(modeller_module, "_relaxHydrogens", lambda topology, *arguments, **keywords: (
        relaxed.append({residue.name: name for residue, name in keywords["residueTemplates"].items()}),
        relax(topology, *arguments, **keywords))[-1])
    # The same holds if the call creates a new topology before it builds these Systems. It does so
    # when it first removes an acid proton, or when a C terminus gets its dummies before the
    # relaxation.
    for termini, given, sites in ((False, {}, ["AS4"]), (True, {}, ["AS4", "NALA"]),
                                  (False, {"acid": True}, ["AS4"]),
                                  (True, {"second": "ACE-ALA.pdb"}, ["AS4", "CALA4"])):
        modeller = structure(**given)
        iron = list(modeller.topology.residues())[5]
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                   # for example "relaxation was skipped"
            modeller.addTitratableHydrogens(forcefield, termini=termini, platform=REFERENCE,
                                            residueTemplates={iron: "FE3"})
        assert [s.residueName for s in modeller.getTitrationSites()] == sites
        assert relaxed.pop() == {"FE": "FE3"} and not relaxed
        # the residues in the dictionary belonged to the topology before the call
        assert iron is not list(modeller.topology.residues())[5]
        system = forcefield.createSystem(modeller.topology, residueTemplates={list(modeller.topology.residues())[5]: "FE3"})
        nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        assert nonbonded.getParticleParameters(system.getNumParticles() - 1)[0].value_in_unit(u.elementary_charge) == 3.0

    # refused inputs and the reasons
    modeller = structure()
    residues = list(modeller.topology.residues())
    foreign = list(structure().topology.residues())[5]
    for given, error, message in (
            ([residues[5]], TypeError, r"residueTemplates= must be a dictionary that maps residues of modeller\.topology to the names of their "
                                       r"residue templates, not list"),
            ({5: "FE3"}, TypeError, r"not 5: 'FE3' \(to select a residue by its index, use list\(modeller\.topology\.residues\(\)\)\[index\]\)"),
            ({"FE": "FE3"}, TypeError, r"not 'FE': 'FE3'\.$"),
            ({residues[5]: 3}, TypeError, r"not <Residue 5 \(FE\) of chain 2>: 3\.$"),
            ({foreign: "FE3"}, ValueError, r"contains the residue FE 1 of chain X \(index 5\), which does not belong to the topology of this "
                                           r"modeller"),
            ({residues[5]: "FE9"}, ValueError, r"gives the residue FE 1 of chain X \(index 5\) the residue template 'FE9', but the force field "
                                               r"does not have"),
            ({residues[5]: "FE3", residues[1]: "AS4"}, ValueError,
             r"gives the residue template 'AS4' for the residue ASP 2 \(index 1\), which titrates\. The modeller chooses the template of a "
             r"titratable residue")):
        with pytest.raises(error, match=message):
            modeller.addTitratableHydrogens(forcefield, platform=REFERENCE, residueTemplates=given)
    # a terminus counts as a selected residue, like a side chain
    with pytest.raises(ValueError, match=r"'NALA' for the residue ALA 1 of chain A \(index 3\), which titrates"):
        modeller.addTitratableHydrogens(forcefield, residues=[], termini=True, platform=REFERENCE,
                                        residueTemplates={residues[5]: "FE3", residues[3]: "NALA"})
    # A residue that is not selected in this call may be given the template that it already has.
    modeller.addTitratableHydrogens(forcefield, residues=[], platform=REFERENCE,
                                    residueTemplates={residues[5]: "FE2", residues[1]: "ASP"})
    assert modeller.getTitrationSites() == []


@pytest.mark.filterwarnings("ignore:The side chains of the histidines")        # some keep both protons below
def test_variants_apply_to_unselected_residues(ff):
    structure = _side_by_side(_capped("HIS"), _capped("LYS"), _capped("ASP"))
    bare = app.Modeller(structure.topology, structure.positions)
    bare.delete([a for a in bare.topology.atoms() if a.residue.name in ("HIS", "LYS") and a.element.symbol == "H"
                 and a.name not in ("H", "HA")])
    given = _numbers(bare.positions)

    def prepared(variants, **selection):
        modeller = CpHModeller(bare.topology, bare.positions)
        modeller.addTitratableHydrogens(ff, platform=REFERENCE, variants=variants, **selection)
        return modeller

    def protons(modeller, index, names):
        return sorted(a.name for a in list(modeller.topology.residues())[index].atoms() if a.name in names)

    # A histidine and a lysine that do not titrate get the requested forms. Without a request, they
    # get the forms of pH 7.
    for kind in (list, tuple, np.array):
        modeller = prepared(kind([None, "HID", None, None, "LYN", None, None, None, None]), residues=["ASP"])
        assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(7, "AS4")]
        assert protons(modeller, 1, ("HD1", "HE2")) == ["HD1"]
        assert protons(modeller, 4, ("HZ1", "HZ2", "HZ3")) == ["HZ1", "HZ2"]
        kept = [a.index for a in modeller.topology.atoms() if a.element.symbol != "H"]
        assert np.array_equal(_numbers(modeller.positions)[kept],
                              given[[a.index for a in bare.topology.atoms() if a.element.symbol != "H"]])
    modeller = prepared(None, residues=["ASP"])
    assert protons(modeller, 4, ("HZ1", "HZ2", "HZ3")) == ["HZ1", "HZ2", "HZ3"]
    assert len(protons(modeller, 1, ("HD1", "HE2"))) == 1
    # A selected residue gets all its protons. A variant that says the same is accepted, any other
    # is refused.
    modeller = prepared([None, "HIP", None, None, "LYS", None, None, None, None], residues=["HIS", "LYS"])
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(1, "HIP"), (4, "LYS")]
    for variants, selection, error, message in (
            ([None, "HIE"] + [None] * 7, {}, ValueError,
             r"variants= gives the variant 'HIE' for the residue HIS 2 \(index 1\), whose side chain titrates\. Such a residue gets all protons "
             r"of its protonation states \(the variant 'HIP'\)\. Use None for it\."),
            ([None] * 7 + ["ASH", None], {}, ValueError,
             r"'ASH' for the residue ASP 2 \(index 7\), whose side chain titrates\. Such a residue gets all protons of its protonation states\. "
             r"Use None for it\."),
            ([None] * 8, {}, ValueError, r"variants= has 8 entries, but the topology has 9 residues\. Give one entry for each residue, and None "
                                         r"if Modeller\.addHydrogens should choose"),
            ([None] * 10, {}, ValueError, "variants= has 10 entries, but the topology has 9 residues"),
            ("HID", {}, TypeError, r"variants= must be a list with one entry for each residue of modeller\.topology, which is the name of a "
                                   r"variant or None, not str"),
            ({1: "HID"}, {}, TypeError, "not dict"),
            (9, {}, TypeError, "not int"),
            ([None, 3] + [None] * 7, {"residues": []}, TypeError,
             r"variants= must contain the name of a variant or None for each residue, not 3 \(residue HIS 2 \(index 1\)"),
            ([None, "HIX"] + [None] * 7, {"residues": []}, ValueError, "Illegal variant for HIS residue: HIX")):
        with pytest.raises(error, match=message):
            prepared(variants, **selection)

    # Modeller.addHydrogens has no hydrogen definitions for the name of a form itself, for example
    # in a structure prepared earlier or a file from tleap. It would ignore a variant for such a
    # residue without a message, and the residue would keep its form.
    before = _prepared(ff, _side_by_side(_capped("HIS"), _capped("HIS")))
    assert [r.name for r in before.topology.residues()] == ["ACE", "HIP", "NME"] * 2
    # two residues under one name are refused with "that name"
    with pytest.raises(ValueError, match=r"for the residue HIP 2 \(index 1\) \('HID'\), the residue HIP 2 \(index 4\) \('HIE'\), but "
                                         r"Modeller\.addHydrogens has no hydrogen definitions for this name\. It would neither"):
        CpHModeller(before.topology, before.positions).addTitratableHydrogens(
            ff, residues=[], platform=REFERENCE, variants=[None, "HID", None, None, "HIE", None])
    list(before.topology.residues())[4].name = "HIE"
    for variants, message in (
            ([None, "HID", None, None, None, None],
             r"variants= gives a variant for the residue HIP 2 \(index 1\) \('HID'\), but Modeller\.addHydrogens "
             r"has no hydrogen definitions for this name\. It would neither add nor remove a hydrogen, so the residue "
             r"would not change\. A variant belongs to the standard name of its residue: \"HID\", \"HIE\" and \"HIP\" "
             r"to HIS, .*\. Give the residue this name first, or use None to keep it as it is\.$"),
            ([None, "HIP", None, None, "HIP", None],
             r"for the residue HIP 2 \(index 1\) \('HIP'\), the residue HIE 2 \(index 4\) \('HIP'\), but Modeller\.addHydrogens has no hydrogen "
             r"definitions for these names")):
        again = CpHModeller(before.topology, before.positions)
        given = _described(again.topology)
        with pytest.raises(ValueError, match=message):
            again.addTitratableHydrogens(ff, residues=[], platform=REFERENCE, variants=variants)
        assert _described(again.topology) == given
    with pytest.warns(UserWarning, match=r"\['HIP 2 \(index 1\)', 'HIE 2 \(index 4\)'\] do not titrate, and they keep"):
        again.addTitratableHydrogens(ff, residues=[], platform=REFERENCE, variants=[None] * 6)     # the residues are kept as they are
    assert [r.name for r in again.topology.residues()] == ["ACE", "HIP", "NME", "ACE", "HIE", "NME"]

    # A call that is refused because of its variants has not warned about residues it would leave
    # out.
    peptide = _terminal_peptide("LYS", "N")
    for refused in ({"variants": [None]}, {"residueTemplates": {next(peptide.topology.residues()): "NLYS"},
                                           "termini": True}):
        modeller = CpHModeller(peptide.topology, peptide.positions)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="variants= has 1 entries|which titrates"):
                modeller.addTitratableHydrogens(ff, platform=REFERENCE, **refused)
    with pytest.warns(UserWarning, match="are left out"):
        CpHModeller(peptide.topology, peptide.positions).addTitratableHydrogens(ff, platform=REFERENCE)

    # The variant also chooses the form of a residue whose terminus titrates. That form is the
    # template of its site.
    for variant, template, ring in (("HID", "NHID", ["HD1"]), ("HIE", "NHIE", ["HE2"]), ("HIP", "NHIP", ["HD1", "HE2"])):
        peptide = _terminal_peptide("HIS", "N")
        peptide.delete([a for a in peptide.topology.atoms() if a.name in ("HD1", "HE2")])
        modeller = CpHModeller(peptide.topology, peptide.positions)
        modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE, variants=[variant, None])
        sites = modeller.getTitrationSites()
        assert [s.residueName for s in sites] == [template] and _fit(modeller, sites)
        assert protons(modeller, 0, ("HD1", "HE2")) == ring
    # This applies to a residue named HIS. Under the name of a form there is nothing to choose. The
    # same peptide is prepared as HIE and renamed, as a file from tleap would name it. A variant is
    # then refused, as for a residue of which nothing is selected.
    peptide = _terminal_peptide("HIS", "N")
    peptide.delete([a for a in peptide.topology.atoms() if a.name in ("HD1", "HE2")])
    first = CpHModeller(peptide.topology, peptide.positions)
    first.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE, variants=["HIE", None])
    next(first.topology.residues()).name = "HIE"
    given = _described(first.topology)
    again = CpHModeller(first.topology, first.positions)
    with pytest.raises(ValueError, match=r"variants= gives a variant for the residue HIE 1.*\(index 0\) \('HID'\), but Modeller\.addHydrogens has "
                                         r"no hydrogen definitions for this name"):
        again.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE, variants=["HID", None])
    assert _described(again.topology) == given
    again.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE, variants=[None, None])
    assert [s.residueName for s in again.getTitrationSites()] == ["NHIE"]


def _one_residue(names, bonds=()):
    topology = app.Topology()
    residue = topology.addResidue("XXX", topology.addChain())
    atoms = [topology.addAtom(name, app.element.hydrogen if name.startswith("H") else app.element.carbon, residue)
             for name in names]
    for a, b in bonds:
        topology.addBond(atoms[a], atoms[b])
    return topology


def test_atoms_of_changed_residue_are_matched_by_name():
    from protonica.modeller import _origins
    # The same atoms are followed one by one, even with repeated names.
    assert _origins(_one_residue(["C1", "H1", "H1"]), _one_residue(["C1", "H1", "H1"])) == [0, 1, 2]
    # Hydrogens added after their parent atoms and one removed, matched by name.
    assert _origins(_one_residue(["C1", "HX", "C2", "H2"]), _one_residue(["C1", "H1", "C2", "H3", "H2"])) == \
        [0, None, 2, None, 3]
    assert _origins(_one_residue(["C1", "HX"]), _one_residue(["C1", "H1"])) == [0, None]
    # a repeated name, before or after, cannot be followed
    with pytest.raises(ValueError, match=r"has the atom names \['H1'\] more than once"):
        _origins(_one_residue(["C1", "H1", "H1"]), _one_residue(["C1", "H1", "H1", "H2"]))
    with pytest.raises(ValueError, match=r"was given hydrogens with names that it already has \(\['H1'\]\)\. There are two possible reasons\. If "
                                         r"the existing hydrogens have no bonds in the topology, add.*\. If a hydrogen with one of these names is "
                                         r"bonded to a different atom than its name indicates, rename it\."):
        _origins(_one_residue(["C1", "H1"]), _one_residue(["C1", "H1", "H1"]))
    with pytest.raises(ValueError):                                      # completely different residues
        _origins(_one_residue(["C1"]), app.Topology())


# ---------------------------------------------------------------------------
# Modeller's own methods
# ---------------------------------------------------------------------------

def test_water_models_without_box_use_substitute_box(monkeypatch):
    asked = []
    monkeypatch.setattr(app.Modeller, "addSolvent", lambda self, forcefield, model="tip3p", *args, **kwargs:
                        asked.append((model, args, kwargs)))
    modeller = CpHModeller(app.Topology(), [] * u.nanometer)
    modeller.addSolvent("ff", "opc", "size")
    modeller.addSolvent("ff", model="opc", padding=1.0)
    modeller.addSolvent("ff", model="opc3")
    modeller.addSolvent("ff", model="spce", numAdded=5)
    modeller.addSolvent("ff")
    assert asked == [("tip4pew", ("size",), {}), ("tip4pew", (), {"padding": 1.0}), ("tip3p", (), {}),
                     ("spce", (), {"numAdded": 5}), ("tip3p", (), {})]
    assert _WATER_BOXES == {"opc": "tip4pew", "opc3": "tip3p"}


def test_overridden_methods_keep_names_and_signatures():
    import inspect
    for name in ("add", "delete", "deleteWater", "addSolvent", "addHydrogens", "addExtraParticles", "addMembrane"):
        own, inherited = getattr(CpHModeller, name), getattr(app.Modeller, name)
        assert own is not inherited and own.__name__ == name
        assert list(inspect.signature(own).parameters)[:2] == list(inspect.signature(inherited).parameters)[:2]
    assert inspect.signature(CpHModeller.addSolvent) == inspect.signature(app.Modeller.addSolvent)
    assert "opc" in CpHModeller.addSolvent.__doc__ and app.Modeller.addSolvent.__doc__.strip()[:40] in \
        CpHModeller.addSolvent.__doc__


def test_titratable_names_match_force_field_states(ff, amber10):
    for forcefield in (ff, amber10):
        assert set(TITRATABLE_NAME_MAP.values()) <= set(forcefield.protonationStates)
    assert set(TITRATABLE_NAME_MAP.values()) == {"AS4", "GL4", "HIP", "CYS", "TYR", "LYS"}


def test_name_map_covers_all_residue_names():
    # The names of a plain PDB file, of tleap, of CHARMM and of protonation tools (PROPKA, H++,
    # pdb2pqr), each mapped to the residue template that has the states.
    assert TITRATABLE_NAME_MAP == {
        "ASP": "AS4", "AS4": "AS4", "ASH": "AS4",
        "GLU": "GL4", "GL4": "GL4", "GLH": "GL4",
        "HIS": "HIP", "HID": "HIP", "HIE": "HIP", "HIP": "HIP", "HSD": "HIP", "HSE": "HIP", "HSP": "HIP",
        "CYS": "CYS", "CYM": "CYS",
        "LYS": "LYS", "LYN": "LYS",
        "TYR": "TYR",
    }
    # half of a disulfide bond never titrates
    assert "CYX" not in TITRATABLE_NAME_MAP


# ---------------------------------------------------------------------------
# Location of a warning
# ---------------------------------------------------------------------------

def test_warning_points_at_caller_line(ff, tmp_path):
    # The call is run from a file outside the package. The tests are inside it, and its lines are
    # skipped in warnings.
    structure = _side_by_side(_terminal_peptide("LYS", "N"), _capped("LYS"))
    modeller = CpHModeller(structure.topology, structure.positions)
    script = str(tmp_path / "prepare.py")
    line = 7
    with pytest.warns(UserWarning, match="left out") as caught:
        exec(compile("\n" * (line - 1) + "modeller.addTitratableHydrogens(ff, platform=platform)\n", script, "exec"),
             {"modeller": modeller, "ff": ff, "platform": REFERENCE})
    assert [(w.filename, w.lineno) for w in caught] == [(script, line)]


# ---------------------------------------------------------------------------
# Further cases of the preparation
# ---------------------------------------------------------------------------

def test_warning_explains_why_nothing_titrates(ff, amber10):
    def said(forcefield, structure, **selection):
        modeller = CpHModeller(structure.topology, structure.positions)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            modeller.addTitratableHydrogens(forcefield, platform=REFERENCE, **selection)
        return len(modeller.getTitrationSites()), [str(w.message) for w in caught]

    nothing = "No residue of this structure titrates, because "
    # An OpenMM force field without the file that has the states.
    plain = CpHForceField("amber14-all.xml")
    assert said(plain, _capped("ASP")) == (0, [
        nothing + "the force field has no protonation states. Also load a file that contains them, as in "
                  "CpHForceField('amber10-constph.xml', 'tip3p.xml')."])
    # A structure without a titratable residue, and one without the named residues.
    alanines = _pdb("H-AAAAA-NH2.pdb")
    names = "ASP, CYS, GLU, HIS, LYS, TYR"
    assert said(amber10, alanines) == (0, [nothing + f"it has none of the residues that the force field titrates ({names})."])
    assert said(amber10, _capped("ASP"), residues=["HIS", "GLU"]) == (0, [
        nothing + "it has none of the residues in residues= (GLU, HIS)."])
    # termini=True reports that it selects no terminus, with or without a titrating side chain.
    # Termini that were not requested are not mentioned.
    for forcefield, structure, reason in (
            (amber10, _capped("ASP"), "no protonation states for termini (ff19SB-constph.xml has them, but "
                                      "amber10-constph.xml does not)."),
            (ff, _capped("ASP"), "no protonation states for the chain ends of this structure (a C terminus needs "
                                 "its second oxygen, OXT).")):
        assert said(forcefield, structure, termini=True) == (
            1, ["termini=True selects no terminus, because the force field has " + reason])
    assert said(amber10, alanines, termini=True)[1][0].startswith(nothing)
    assert said(amber10, _capped("ASP"), residues=[]) == said(amber10, alanines, residues=[]) == (0, [])
    assert said(ff, alanines, termini=True) == (1, [])                 # its N terminus titrates
    assert said(amber10, _capped("ASP"), residues=["ASP", "HIS"]) == (1, [])


def test_peptide_bond_across_gap_warns(ff):
    def apart(by, box=None):
        """Return a capped aspartate whose NME is moved by ``by`` nm along x, or by the three
        components of ``by``."""
        given = _capped("ASP")
        by = mm.Vec3(*by) if isinstance(by, tuple) else mm.Vec3(by, 0.0, 0.0)
        x = [p + by if atom.residue.name == "NME" else p
             for atom, p in zip(given.topology.atoms(), given.positions.value_in_unit(u.nanometer))]
        if box is not None:
            given.topology.setPeriodicBoxVectors(box)
        return CpHModeller(given.topology, x * u.nanometer)

    modeller = apart(1.0)
    with pytest.warns(UserWarning, match=r"connected by a peptide bond that is much too long: ASP 2.*\(index 1\) and NME 3.*\(index 2\) "
                                         r"\(1\..*nm\)\. Residues are missing") as caught:
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert len(caught) == 1
    assert [s.residueName for s in modeller.getTitrationSites()] == ["AS4"]     # its bonds place it inside its chain
    # A chain that crosses the edge of its box has no gap. The distance is measured to the nearest
    # image.
    for box in ((mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3)),
                (mm.Vec3(3, 0, 0), mm.Vec3(1, 3, 0), mm.Vec3(1, 1, 3))):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            apart(3.0, box).addTitratableHydrogens(ff, platform=REFERENCE)
    with pytest.warns(UserWarning, match="connected by a peptide bond that is much too long"):
        apart(1.5, (mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))).addTitratableHydrogens(ff, platform=REFERENCE)
    # In a non-rectangular box, the nearest image is found by subtracting c, then b, then a. One
    # image along b and c is no image along a, although it is two thirds of a along x.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        apart((2.0, 4.0, 3.0), (mm.Vec3(3, 0, 0), mm.Vec3(1, 3, 0), mm.Vec3(1, 1, 3))).addTitratableHydrogens(
            ff, platform=REFERENCE)
    # A file without a unit cell may contain a 1 A cube (CRYST1 1.000 1.000 1.000), which PDBFile
    # reads as a box of 0.1 nm. This is not a box of the structure, because every atom has an image
    # within bond length of every other atom. No image is used in a box that has any side shorter
    # than two bonds. In the cases with one short side, the gap lies along that side, where an image
    # would close it.
    for sides, by in (((0.1, 0.1, 0.1), (0.0, 0.6, 0.0)), ((0.3, 0.3, 0.3), (0.0, 0.6, 0.0)),
                      ((0.3, 3.0, 3.0), (0.6, 0.0, 0.0)), ((3.0, 0.3, 3.0), (0.0, 0.6, 0.0)),
                      ((3.0, 3.0, 0.3), (0.0, 0.0, 0.6))):
        box = (mm.Vec3(sides[0], 0, 0), mm.Vec3(0, sides[1], 0), mm.Vec3(0, 0, sides[2]))
        with pytest.warns(UserWarning, match=r"connected by a peptide bond that is much too long:.*\(0\..*nm\)\."):
            apart(by, box).addTitratableHydrogens(ff, platform=REFERENCE)
    # A peptide that is entirely inside its box has no gap. A bond that points down an axis is as
    # short as one that points up.
    whole = _pdb("H-AAAAA-NH2.pdb")
    whole.topology.setPeriodicBoxVectors((mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CpHModeller(whole.topology, whole.positions).addTitratableHydrogens(ff, residues=[], platform=REFERENCE)
    # a refused selection has not issued any warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="not a titratable residue"):
            apart(1.0).addTitratableHydrogens(ff, residues=["ALA"], platform=REFERENCE)


def test_structure_copy_keeps_all_topology_data():
    topology = app.Topology()
    topology.setPeriodicBoxVectors((mm.Vec3(2, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 4)))
    first, second = topology.addChain("A"), topology.addChain("B")
    one = topology.addResidue("ONE", first, "7", "A")
    two = topology.addResidue("TWO", second, "1")
    c = topology.addAtom("C1", app.element.carbon, one, "10")
    o = topology.addAtom("O1", app.element.oxygen, one, "11", formalCharge=-1)
    n = topology.addAtom("N1", app.element.nitrogen, two, "12", formalCharge=1)
    topology.addAtom("XE", app.element.xenon, two, "tail")
    topology.addBond(c, o, type=app.Double, order=2)
    topology.addBond(c, n)
    positions = [mm.Vec3(k, 0.5, 0.25) for k in range(4)]

    copy, moved, was = _rebuilt(topology, positions)
    assert copy is not topology and _described(copy) == _described(topology)
    assert copy.getPeriodicBoxVectors() == topology.getPeriodicBoxVectors()
    assert [a.formalCharge for a in copy.atoms()] == [None, -1, 1, None]
    assert [(b[0].index, b[1].index, b.type, b.order) for b in copy.bonds()] == [(0, 1, app.Double, 2), (0, 2, None, None)]
    assert moved == positions and all(type(p) is mm.Vec3 for p in moved) and was == [True] * 4

    # An inserted hydrogen follows its parent, is bonded to it and gets an unused number.
    copy, moved, was = _rebuilt(topology, positions, {0: [("HO", "O1", np.array([9.0, 9.0, 9.0]))],
                                                      1: [("HN", "N1", np.array([8.0, 8.0, 8.0]))]},
                                was=[True, False, True, True])
    assert [(a.name, a.id, a.residue.name) for a in copy.atoms()] == \
        [("C1", "10", "ONE"), ("O1", "11", "ONE"), ("HO", "13", "ONE"), ("N1", "12", "TWO"), ("HN", "14", "TWO"),
         ("XE", "tail", "TWO")]
    assert was == [True, False, False, True, False, True]
    assert moved[2] == mm.Vec3(9.0, 9.0, 9.0) and moved[4] == mm.Vec3(8.0, 8.0, 8.0) and moved[5] == positions[3]
    assert sorted((b[0].name, b[1].name) for b in copy.bonds()) == [("C1", "N1"), ("C1", "O1"), ("N1", "HN"), ("O1", "HO")]
    assert copy.getPeriodicBoxVectors() == topology.getPeriodicBoxVectors()
    # if no ID is a number, the new numbers start at the atom count
    for atom in topology.atoms():
        atom.id = "id" + atom.id
    copy, _, _ = _rebuilt(topology, positions, {0: [("HO", "O1", np.array([9.0, 9.0, 9.0]))]})
    assert [a.id for a in copy.atoms()] == ["id10", "id11", "5", "id12", "idtail"]


def _forces(forcefield, topology, positions, indices):
    """Return the magnitude of the force on each atom in kJ/mol/nm, with flexible water."""
    system = forcefield.createSystem(topology, rigidWater=False)
    context = mm.Context(system, mm.VerletIntegrator(0.001), REFERENCE)
    context.setPositions(positions)
    forces = context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    return [float(np.linalg.norm(forces[i])) for i in indices]


def _energy(forcefield, topology, positions):
    """Return the potential energy in kJ/mol, with flexible water."""
    context = mm.Context(forcefield.createSystem(topology, rigidWater=False), mm.VerletIntegrator(0.001), REFERENCE)
    context.setPositions(positions)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)


@pytest.mark.parametrize("water", ["with its hydrogens", "oxygens alone"])
def test_added_hydrogens_are_relaxed_in_presence_of_water(water, monkeypatch):
    # A lysine that lacks two hydrogens, with three waters around it. The relaxation must use a
    # System with flexible water. With rigid water, a constraint cannot hold a fixed atom, so
    # nothing moves next to a complete water, and hydrogens added to a bare oxygen stop the
    # relaxation.
    forcefield = CpHForceField(AMBER10_CONSTPH, "tip3p.xml")
    given = _capped("LYS")
    structure = app.Modeller(given.topology, given.positions)
    structure.delete([a for a in structure.topology.atoms() if a.name in ("HZ1", "HB2")])
    center = _numbers(structure.positions).mean(axis=0)
    waters, where = app.Topology(), []
    chain = waters.addChain("W")
    for k in range(3):
        oxygen = center + 0.9 * np.eye(3)[k]
        residue = waters.addResidue("HOH", chain, str(k + 1))
        o = waters.addAtom("O", app.element.oxygen, residue)
        where.append(mm.Vec3(*oxygen))
        if water == "with its hydrogens":
            for name, offset in (("H1", (0.09572, 0.0, 0.0)), ("H2", (-0.024, 0.0927, 0.0))):
                waters.addBond(o, waters.addAtom(name, app.element.hydrogen, residue))
                where.append(mm.Vec3(*(oxygen + np.array(offset))))
    structure.add(waters, where * u.nanometer)
    there = {(a.residue.index, a.name) for a in structure.topology.atoms()}

    # The relaxation is measured where it is called: how far it moved each atom, and the energy
    # before and after. There is no limit on the remaining forces, because the point where the
    # minimizer stops on the soft rotations of a water differs between builds of OpenMM.
    moves, energies = [], []
    original = modeller_module._relaxHydrogens

    def recorded(topology, positions, forcefield, mobile, **kwargs):
        before = [positions[i] for i in mobile]
        energies.append(_energy(forcefield, topology, positions * u.nanometer))
        original(topology, positions, forcefield, mobile, **kwargs)
        energies.append(_energy(forcefield, topology, positions * u.nanometer))
        moves.extend(float(np.linalg.norm(np.array(positions[i]) - np.array(b))) for i, b in zip(mobile, before))
    monkeypatch.setattr(modeller_module, "_relaxHydrogens", recorded)

    random.seed(7)
    modeller = CpHModeller(structure.topology, structure.positions)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                   # for example "Hydrogen relaxation was skipped"
        modeller.addTitratableHydrogens(forcefield, platform=REFERENCE)
    added = [a.index for a in modeller.topology.atoms() if (a.residue.index, a.name) not in there]
    assert len(added) == (2 if water == "with its hydrogens" else 8) == len(moves)
    assert max(moves) > 0.0, "the minimizer moved nothing"
    before, after = energies
    assert after < before, "the relaxation did not lower the energy"
    assert [s.residueName for s in modeller.getTitrationSites()] == ["LYS"]


def test_relaxation_continues_until_forces_are_small(ff):
    # Every hydrogen of a capped lysine is displaced a little. Twenty iterations of the minimizer
    # leave forces of tens of kJ/mol/nm. The relaxation must end with almost none.
    given = _capped("LYS")
    hydrogens = [a.index for a in given.topology.atoms() if a.element.symbol == "H"]
    x = _numbers(given.positions)
    rng = np.random.default_rng(3)
    for index in hydrogens:
        x[index] += 0.01 * rng.normal(size=3)
    positions = [mm.Vec3(*row) for row in x]
    assert max(_forces(ff, given.topology, positions * u.nanometer, hydrogens)) > 1000.0
    _relaxHydrogens(given.topology, positions, ff, hydrogens, platform=REFERENCE)
    assert max(_forces(ff, given.topology, positions * u.nanometer, hydrogens)) < 3.0     # about 0.2 here, and 20 after twenty iterations
    heavy = [a.index for a in given.topology.atoms() if a.element.symbol != "H"]
    assert all(tuple(positions[i]) == tuple(x[i]) for i in heavy)


def test_relaxation_continues_after_minimizer_gives_up(ff):
    # The thiol proton of this cysteine points at the amide proton of the neighboring cap. There is
    # almost no force on it, although it is not at a minimum. From some of these starting points, a
    # single minimization gives up and leaves a force above 1000 kJ/mol/nm on the proton. Which
    # starting points these are depends on the last digits.
    given = _capped("CYS")
    names = [a.name for a in given.topology.atoms()]
    sulfur, proton = names.index("SG"), names.index("HG")
    x, rng = _numbers(given.positions), np.random.default_rng(1)
    for start in range(40):
        positions = [mm.Vec3(*row) for row in x]
        positions[proton] = mm.Vec3(*(np.array([0.745, 0.598, -0.055]) + rng.normal(0.0, 0.0005, 3)))
        assert _relaxHydrogens(given.topology, positions, ff, [proton], platform=REFERENCE) is None
        assert _forces(ff, given.topology, positions * u.nanometer, [proton])[0] < 200.0, start
        assert np.linalg.norm(np.array(positions[proton]) - x[sulfur]) == pytest.approx(0.1336, abs=0.001), start


def _minimizer(monkeypatch, *doings):
    """Replace the minimizations of the relaxation by the actions in ``doings``.

    Each call performs the next action, and the last one repeats. An action is ``"works"``, ``"gives
    up"`` (the coordinates are unchanged), ``"uses up its iterations"``, ``"fails"`` or a number. A
    number means that it gives up after moving every free atom by that many nm along x. The list of
    performed actions is returned."""
    minimize, made = mm.LocalEnergyMinimizer.minimize, []

    def minimizer(context, tolerance, iterations, reporter):
        made.append(doings[min(len(made), len(doings) - 1)])
        if made[-1] == "works":
            minimize(context, tolerance, iterations, reporter)
        elif made[-1] == "uses up its iterations":
            for k in range(iterations):
                reporter.report(k, [], [], {})
        elif made[-1] == "fails":
            raise mm.OpenMMException("Particle coordinate is NaN")
        elif made[-1] != "gives up":
            system = context.getSystem()
            x = _numbers(context.getState(getPositions=True).getPositions())
            x[[i for i in range(len(x)) if system.getParticleMass(i)._value > 0], 0] += made[-1]
            context.setPositions(x)

    monkeypatch.setattr(modeller_module, "LocalEnergyMinimizer", types.SimpleNamespace(minimize=minimizer))
    return made


@pytest.mark.parametrize("doings, made, strained", [
    (("works",), 1, False),
    (("gives up", "works"), 2, False),
    (("gives up",) * 4 + ("works",), 5, False),
    (("gives up",), 5, True),
    (("uses up its iterations",), 1, False),                  # for a large structure, the result is accepted as it is
    (("gives up", "uses up its iterations"), 2, False),
    ((0.01, -0.02, -0.02), 5, True),                          # first better, then worse
    ((0.01, -0.02, "fails"), 3, True),
])
def test_failed_minimization_is_followed_by_another(ff, monkeypatch, doings, made, strained):
    given = _capped("CYS")
    proton = [a.name for a in given.topology.atoms()].index("HG")
    x = _numbers(given.positions)
    x[proton] += [0.02, 0.0, 0.0]                                                       # strained
    calls = _minimizer(monkeypatch, *doings)
    positions = [mm.Vec3(*row) for row in x]
    told = _relaxHydrogens(given.topology, positions, ff, [proton], platform=REFERENCE)
    force = _forces(ff, given.topology, positions * u.nanometer, [proton])[0]
    assert len(calls) == made and [tuple(p) for k, p in enumerate(positions) if k != proton] == [
        tuple(p) for k, p in enumerate(x) if k != proton]
    if doings[-1] == "works":
        assert force < 200.0
    else:
        assert force > 1000.0
    if isinstance(doings[0], float):                                                   # the best result is kept
        assert positions[proton][0] == pytest.approx(x[proton][0] - 0.01, abs=1e-6)
    assert told == (None if not strained else
                    f"The added hydrogens are still under strain after {made} minimizations. The force on HG of CYS 2 (index 1) is "
                    f"{force:.4g} kJ/mol/nm. If another atom is too close to it, correct the structure. Otherwise minimize the "
                    f"energy of the simulation before you run it (minimizeEnergy()).")


def test_error_in_first_minimization_is_raised(ff, monkeypatch):
    given = _capped("CYS")
    _minimizer(monkeypatch, "fails")
    with pytest.raises(mm.OpenMMException, match="NaN"):
        _relaxHydrogens(given.topology, _numbers(given.positions).tolist(), ff, [5], platform=REFERENCE)


def test_strained_hydrogen_warns_once(ff, monkeypatch):
    bare = app.Modeller(*_structure(_capped("CYS")))
    bare.delete([a for a in bare.topology.atoms() if a.name == "HG"])
    calls = _minimizer(monkeypatch, 0.02, "gives up")
    with pytest.warns(UserWarning, match=r"still under strain after 5 minimizations\. The force on HG of CYS 2") as told:
        CpHModeller(bare.topology, bare.positions).addTitratableHydrogens(ff, platform=REFERENCE)
    assert len(told) == 1 and len(calls) == 5
    with warnings.catch_warnings():                          # as an error, it is not mistaken for a failed relaxation
        warnings.simplefilter("error")
        del calls[:]
        with pytest.raises(UserWarning, match="^The added hydrogens are still under strain"):
            CpHModeller(bare.topology, bare.positions).addTitratableHydrogens(ff, platform=REFERENCE)


def test_dummies_are_turned_before_relaxation(amber10, monkeypatch):
    # The relaxation must be last, so that its result is returned. A dummy turned afterwards would
    # be at a position that the relaxation never saw.
    stages, left = [], {}
    turn, relax = modeller_module._orientCarboxylProtons, modeller_module._relaxHydrogens

    def turned(topology, positions, **kwargs):
        stages.append("turned")
        return turn(topology, positions, **kwargs)

    def relaxed(topology, positions, forcefield, mobile, **kwargs):
        stages.append("relaxed")
        relax(topology, positions, forcefield, mobile, **kwargs)
        left.update({i: tuple(positions[i]) for i in mobile})
    monkeypatch.setattr(modeller_module, "_orientCarboxylProtons", turned)
    monkeypatch.setattr(modeller_module, "_relaxHydrogens", relaxed)

    modeller = _prepared(amber10, _capped("ASP"))
    assert stages == ["turned", "relaxed"]
    x = _numbers(modeller.positions)
    assert len(left) == 4 and all(tuple(x[i]) == xyz for i, xyz in left.items())


def test_wrong_basin_c_terminus_dummies_are_turned(ff):
    # a structure written by Protonica, with the two dummies of one oxygen exchanged
    written = _prepared(ff, _pdb("ACE-GLY.pdb"), residues=[], termini=True)
    atoms = {a.name: a.index for a in list(written.topology.residues())[1].atoms()}
    x = [mm.Vec3(*row) for row in _numbers(written.positions)]
    x[atoms["HXT1"]], x[atoms["HXT2"]] = x[atoms["HXT2"]], x[atoms["HXT1"]]
    modeller = CpHModeller(written.topology, x * u.nanometer)
    modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)
    after = _numbers(modeller.positions)
    moved = sorted(a.name for a in modeller.topology.atoms() if tuple(after[a.index]) != tuple(x[a.index]))
    assert moved == ["HXT1", "HXT2"]

    def angle(name):
        return _dihedral_deg(*(after[atoms[n]] for n in ("CA", "C", "OXT", name)))
    assert abs(angle("HXT2")) < 90.0 < abs(angle("HXT1"))
    assert [s.residueName for s in modeller.getTitrationSites()] == ["CGLY4"]


def test_terminus_lacking_heavy_atom_is_refused(ff):
    given = _pdb("ALA-NME.pdb")
    structure = app.Modeller(given.topology, given.positions)
    structure.delete([a for a in structure.topology.atoms() if a.residue.name == "ALA" and a.name in ("CB", "HB1", "HB2", "HB3")])
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(ValueError, match=r"ALA 1.*\(index 0\) lacks heavy atoms of its protonation states: \['CB'\]"):
        modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)


def test_second_call_error_precedes_selection_checks(ff):
    modeller = _prepared(ff, _capped("ASP"))
    for selection in ({"residues": "ASP"}, {"residues": ["ALA"]}, {"termini": "N"}):
        with pytest.raises(RuntimeError, match="already called on this modeller"):
            modeller.addTitratableHydrogens(ff, platform=REFERENCE, **selection)
    with pytest.raises(TypeError, match="CpHForceField"):                # an object that is not a force field is rejected first
        modeller.addTitratableHydrogens(None)


def _swapped(modeller):
    """Return the structure of a two-molecule modeller with the molecules in reverse order.

    The molecules have equal size, so the atom count and residue numbers are unchanged."""
    first, second = (app.Modeller(modeller.topology, modeller.positions) for _ in range(2))
    count = modeller.topology.getNumResidues() // 2
    first.delete(list(first.topology.residues())[count:])
    second.delete(list(second.topology.residues())[:count])
    second.add(first.topology, first.positions)
    assert second.topology.getNumAtoms() == modeller.topology.getNumAtoms()
    return second


def test_assigned_topology_of_same_size_is_detected(ff, monkeypatch):
    def two_lysines():
        structure = _side_by_side(_capped("LYS"), _capped("LYS"))
        modeller = CpHModeller(structure.topology, structure.positions)
        modeller.addTitratableHydrogens(ff, residues=[list(modeller.topology.residues())[1]], platform=REFERENCE)
        assert [s.residueIndex for s in modeller.getTitrationSites()] == [1]
        return modeller

    # With the two lysines exchanged, the number and order would identify the second as the first.
    modeller = two_lysines()
    other = _swapped(modeller)
    modeller.topology, modeller.positions = other.topology, other.positions
    with pytest.raises(RuntimeError, match="a topology was assigned to modeller.topology"):
        modeller.getTitrationSites()

    # The same applies after one of the methods of the modeller has failed. The modeller is no
    # longer inside that method.
    def fails(self, *arguments, **keywords):
        raise OSError("out of space")
    names = [name for name in ("add", "delete", "deleteWater", "convertWater", "addSolvent", "addHydrogens",
                               "addExtraParticles", "addMembrane") if hasattr(app.Modeller, name)]
    assert len(names) >= 7
    for name in names:
        modeller = two_lysines()
        with monkeypatch.context() as patch:
            patch.setattr(app.Modeller, name, fails)
            with pytest.raises(OSError, match="out of space"):
                getattr(modeller, name)(*([[]] if name == "delete" else [ff] if name == "addSolvent" else []))
        assert [s.residueIndex for s in modeller.getTitrationSites()] == [1], name
        other = _swapped(modeller)
        modeller.topology, modeller.positions = other.topology, other.positions
        with pytest.raises(RuntimeError, match="a topology was assigned to modeller.topology"):
            modeller.getTitrationSites()


def test_empty_preparation_is_invalidated_by_new_topology(ff):
    modeller = _prepared(ff, _capped("ASP"), residues=[])
    assert modeller.getTitrationSites() == []
    other = _capped("ASP")
    modeller.topology, modeller.positions = other.topology, other.positions
    with pytest.raises(RuntimeError, match="no longer knows which residues are titratable, because a topology was assigned"):
        modeller.getTitrationSites()
    with pytest.raises(RuntimeError, match="with the same selection"):
        modeller.getTitrationSites()


def test_unselected_residue_keeps_hydrogens_adds_ph7_ones(ff):
    # The forms that the inherited addHydrogens gave earlier. A form with at least as many protons
    # as the residue has at pH 7 is kept. A form with fewer protons gets them back.
    for name, variant, lacking, watched, kept in (
            ("HIS", "HID", ("HD1", "HE2"), ("HD1", "HE2"), ["HD1"]),
            ("HIS", "HIE", ("HD1", "HE2"), ("HD1", "HE2"), ["HE2"]),
            ("ASP", "ASH", (), ("HD2",), ["HD2"]),
            ("LYS", "LYN", ("HZ1", "HZ2", "HZ3"), ("HZ1", "HZ2", "HZ3"), ["HZ1", "HZ2", "HZ3"]),
            ("CYS", "CYX", ("HG",), ("HG",), ["HG"])):
        given = _capped(name)
        bare = app.Modeller(given.topology, given.positions)
        bare.delete([a for a in bare.topology.atoms() if a.name in lacking])
        structure = _side_by_side(bare, _capped("TYR"))
        modeller = CpHModeller(structure.topology, structure.positions)
        modeller.addHydrogens(ff, variants=[None, variant, None, None, None, None], platform=REFERENCE)
        modeller.addTitratableHydrogens(ff, residues=["TYR"], platform=REFERENCE)
        residue = list(modeller.topology.residues())[1]
        assert sorted(a.name for a in residue.atoms() if a.name in watched) == kept, (name, variant)
        assert [s.residueName for s in modeller.getTitrationSites()] == ["TYR"]


def _charge_of(forcefield, topology, index):
    """Return the charge of the residue with this index in the System of a structure."""
    system = forcefield.createSystem(topology)                             # the forces live only as long as the System
    force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    return sum(force.getParticleParameters(a.index)[0].value_in_unit(u.elementary_charge)
               for a in list(topology.residues())[index].atoms())


def _messages(call):
    """Return the warning messages of ``call()``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught]


@pytest.mark.parametrize("name, constph, acid", [("ASP", "AS4", "ASH"), ("GLU", "GL4", "GLH")])
def test_unselected_titratable_acid_reverts_to_plain_residue(ff, amber10, name, constph,
                                                                                           acid):
    # With its name and dummies, the residue would be deprotonated at every pH, without any warning.
    dummies = {h for _, pair in CARBOXYL_GEOMETRY[constph]["oxygens"] for h in pair}
    for forcefield, pH, variant, expected in ((ff, 7.0, None, name), (ff, 3.0, None, acid), (ff, 7.0, acid, acid),
                                              (amber10, 7.0, None, name), (amber10, 3.0, name, name)):
        before = _prepared(forcefield, _side_by_side(_capped(name), _capped("TYR")))
        assert [r.name for r in before.topology.residues()][1] == constph
        file = io.StringIO()
        app.PDBFile.writeFile(before.topology, before.positions, file)
        file.seek(0)
        for given in (before, app.PDBFile(file)):                   # as the modeller has it, and after reading it back
            modeller = CpHModeller(given.topology, given.positions)
            said = _messages(lambda: modeller.addTitratableHydrogens(
                forcefield, residues=["TYR"], pH=pH, variants=[None, variant] + [None] * 4, platform=REFERENCE))
            residue = list(modeller.topology.residues())[1]
            assert len(said) == 1 and said[0].startswith(f"The residues ['{constph} 2 ")
            assert said[0].endswith(f"] have the name of a titratable residue, but they are not selected. They are "
                                    f"prepared as {name}, without their dummy protons and with the hydrogens for the given pH.")
            assert residue.name == name and not dummies & ({a.name for a in residue.atoms()} - {"HD2", "HE2"})
            assert forcefield.getMatchingTemplates(modeller.topology)[1].name == expected
            charge = -1.0 if expected == name else 0.0
            assert _charge_of(forcefield, modeller.topology, 1) == pytest.approx(charge, abs=1e-4)
            assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(4, "TYR")]
    # when selected, it stays as it is, without a warning
    modeller = CpHModeller(before.topology, before.positions)
    assert _messages(lambda: modeller.addTitratableHydrogens(amber10, residues=[name], platform=REFERENCE)) == []
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(1, constph)]


def test_histidine_with_both_ring_protons_warns(ff):
    before = _prepared(ff, _side_by_side(_capped("HIS"), _capped("TYR")))
    note = ("The side chains of the histidines ['{} 2 (index 1)'] do not titrate, and they keep both ring protons that "
            "they have in the structure. Each of them has the charge +1, also at pH {}. For a neutral histidine, use "
            "\"HID\" or \"HIE\" in variants=. The residue must have the name HIS for this (residue.name = \"HIS\").")

    def prepared(name, residues=("TYR",), variant=None, without=(), **keywords):
        structure = app.Modeller(before.topology, before.positions)
        structure.delete([a for a in structure.topology.atoms() if a.residue.index == 1 and a.name in without])
        list(structure.topology.residues())[1].name = name
        modeller = CpHModeller(structure.topology, structure.positions)
        said = _messages(lambda: modeller.addTitratableHydrogens(
            ff, residues=list(residues), variants=[None, variant] + [None] * 4, platform=REFERENCE, **keywords))
        return said, _charge_of(ff, modeller.topology, 1)

    # named as the modeller names it, and as PDBFile reads it back
    assert prepared("HIP") == ([note.format("HIP", 7)], pytest.approx(1.0, abs=1e-4))
    assert prepared("HIS") == ([note.format("HIS", 7)], pytest.approx(1.0, abs=1e-4))
    assert prepared("HIS", pH=None)[0] == [note.format("HIS", 7)]
    assert prepared("HIS", pH=6.6)[0] == [note.format("HIS", 6.6)]
    # No warning is given when the form is consistent: at a pH that protonates it, when selected,
    # with its form given, or neutral.
    assert prepared("HIS", pH=6.5) == ([], pytest.approx(1.0, abs=1e-4))
    assert prepared("HIP", residues=["HIS", "TYR"])[0] == []
    for variant in ("HID", "HIE"):
        assert prepared("HIS", variant=variant) == ([], pytest.approx(0.0, abs=1e-4))
    assert prepared("HIS", without=("HE2",)) == ([], pytest.approx(0.0, abs=1e-4))


@pytest.mark.parametrize("name, acid, proton, constph", [("ASP", "ASH", "HD2", "AS4"), ("GLU", "GLH", "HE2", "GL4")])
def test_protonated_acid_name_titrates_normally(ff, name, acid, proton, constph):
    # AmberPrmtopFile keeps the names ASH and GLH, which PDBFile reads as ASP and GLU
    given = _capped(name)
    structure = app.Modeller(given.topology, given.positions)
    structure.addHydrogens(ff, pH=2.0, platform=REFERENCE)
    residue = _residue_named(structure.topology, name)
    assert proton in {a.name for a in residue.atoms()}
    residue.name = acid
    for residues in (None, [name], [acid], [constph]):
        modeller = _prepared(ff, structure, residues=residues)
        sites = modeller.getTitrationSites()
        assert [(s.residueIndex, s.residueName) for s in sites] == [(1, constph)] and _fit(modeller, sites)
        assert proton not in {a.name for a in _residue_named(modeller.topology, constph).atoms()}
    # a residue that is not selected is treated according to its name
    modeller = CpHModeller(structure.topology, structure.positions)
    assert _messages(lambda: modeller.addTitratableHydrogens(ff, residues=[], platform=REFERENCE)) == []
    assert proton in {a.name for a in _residue_named(modeller.topology, acid).atoms()}
    assert _charge_of(ff, modeller.topology, 1) == pytest.approx(0.0, abs=1e-4)


def test_unselected_acid_with_uncharged_proton_is_refused(amber10):
    structure = _side_by_side(_capped("ASP"), _capped("GLU"), _capped("TYR"))
    modeller = CpHModeller(structure.topology, structure.positions)
    held = modeller.topology
    with pytest.raises(ValueError, match=r"do not titrate: ASP 2, GLU 2\. The residue templates of this force field for them \(ASH and GLH\) give "
                                         r"this proton no charge"):
        modeller.addTitratableHydrogens(amber10, residues=["TYR"], pH=3.0, platform=REFERENCE)
    assert modeller.topology is held                         # the structure is unchanged
    # As the message says, request the deprotonated forms or let the residues titrate.
    variants = [None, "ASP", None, None, "GLU"] + [None] * 4
    modeller.addTitratableHydrogens(amber10, residues=["TYR"], pH=3.0, variants=variants, platform=REFERENCE)
    assert [_charge_of(amber10, modeller.topology, k) for k in (1, 4)] == [pytest.approx(-1.0, abs=1e-4)] * 2
    modeller = _prepared(amber10, structure, pH=3.0)
    assert [(s.residueName, s.getStateNames()[s.currentState]) for s in modeller.getTitrationSites()] == \
        [("AS4", "ASH"), ("GL4", "GLH"), ("TYR", "TYR")]


def test_removing_acid_proton_as_advised_works(amber10):
    # An existing proton is kept at every pH, so the warning must not suggest a higher pH.
    given = _side_by_side(_capped("ASP"), _capped("GLU"), _capped("TYR"))
    structure = app.Modeller(given.topology, given.positions)
    structure.addHydrogens(pH=2.0, platform=REFERENCE)
    variants = [None, "ASP", None, None, "GLU"] + [None] * 4
    refused = lambda: pytest.raises(ValueError, match=r'"ASP" and "GLU" in variants= of the same method, after renaming an ASH or a GLH\. A '
                                                      r'residue without the proton in the structure gets none at a pH above 4\.4')
    acids = [_residue_named(structure.topology, name) for name in ("ASP", "GLU")]
    for names in (("ASP", "GLU"), ("ASH", "GLH")):
        for residue, name in zip(acids, names):
            residue.name = name
        modeller = CpHModeller(structure.topology, structure.positions)
        with refused():
            modeller.addTitratableHydrogens(amber10, residues=["TYR"], pH=9.0, platform=REFERENCE)
        if names == ("ASP", "GLU"):
            modeller.addTitratableHydrogens(amber10, residues=["TYR"], variants=variants, platform=REFERENCE)
            assert [_charge_of(amber10, modeller.topology, k) for k in (1, 4)] == [pytest.approx(-1.0, abs=1e-4)] * 2
        else:
            with refused():
                modeller.addTitratableHydrogens(amber10, residues=["TYR"], variants=variants, platform=REFERENCE)
    # Adding the hydrogens first, as is usual with OpenMM, causes a problem here and is not needed.
    modeller = CpHModeller(given.topology, given.positions)
    with pytest.raises(ValueError, match="which also adds the other hydrogens, so do not call addHydrogens before it"):
        modeller.addHydrogens(amber10, pH=2.0, platform=REFERENCE)
    modeller.addTitratableHydrogens(amber10, pH=2.0, platform=REFERENCE)
    assert len(modeller.getTitrationSites()) == 3


def _reversed(structure):
    """Return ``structure`` with the atoms of each residue in reverse order."""
    x = _numbers(structure.positions)
    topology, new, positions = app.Topology(), {}, []
    for chain in structure.topology.chains():
        copy = topology.addChain(chain.id)
        for residue in chain.residues():
            into = topology.addResidue(residue.name, copy, residue.id)
            for atom in list(residue.atoms())[::-1]:
                new[atom.index] = topology.addAtom(atom.name, atom.element, into)
                positions.append(mm.Vec3(*(float(v) for v in x[atom.index])))
    for a, b in structure.topology.bonds():
        topology.addBond(new[a.index], new[b.index])
    return app.Modeller(topology, positions * u.nanometer)


def test_terminus_atoms_keep_input_names(ff):
    # The atoms of a terminus get the names of its residue template. With equivalent atoms (HB2 and
    # HB3, O and OXT), the template matches the residue in more than one way. The names do not
    # depend on the match that the force field found. An atom that already has a template name keeps
    # it, so no two atoms exchange names.
    def renamed(structure):
        modeller = CpHModeller(structure.topology, structure.positions)
        came = {tuple(x): (a.residue.index, a.name) for a, x in zip(modeller.topology.atoms(), _numbers(modeller.positions))}
        modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)
        went = {tuple(x): (a.residue.index, a.name) for a, x in zip(modeller.topology.atoms(), _numbers(modeller.positions))}
        return sorted((was, went[x]) for x, was in came.items() if went[x] != was), modeller

    # a C-terminal lysine with reversed atom order, which affects O and OXT and each pair of
    # hydrogens
    changed, modeller = renamed(_reversed(_terminal_peptide("LYS", "C")))
    sites = modeller.getTitrationSites()
    assert changed == [] and [s.residueName for s in sites] == ["CLYS4"] and _fit(modeller, sites)
    # An N-terminal aspartate with HB2 and without HB3. The added proton is inserted before the
    # existing one and is named HB3.
    peptide = _terminal_peptide("ASP", "N")
    peptide.delete([a for a in peptide.topology.atoms() if a.residue.index == 0 and a.name == "HB3"])
    changed, modeller = renamed(peptide)
    names = [a.name for a in next(modeller.topology.residues()).atoms()]
    assert changed == [] and {"HB2", "HB3", "H1", "H2", "H3"} <= set(names) and len(names) == len(set(names))
    assert [s.residueName for s in modeller.getTitrationSites()] == ["NASP"]
    # Only names that are not in the template are changed. These are the amine protons as
    # Modeller.addHydrogens names them (H, H2, H3).
    peptide = _terminal_peptide("ASP", "N")
    peptide.addHydrogens(platform=REFERENCE)
    assert {"H", "H2", "H3"} <= {a.name for a in next(peptide.topology.residues()).atoms()}
    changed, modeller = renamed(peptide)
    assert changed == [((0, "H"), (0, "H1"))]
    # Template names on the wrong atoms are not kept. The residue is named according to the template
    # match of the force field.
    peptide = _terminal_peptide("ASP", "N")
    first = next(peptide.topology.residues())
    atoms = {a.name: a for a in first.atoms()}
    atoms["HA"].name, atoms["HB2"].name = "HB2", "HA"
    changed, modeller = renamed(peptide)
    assert changed == [((0, "HA"), (0, "HB2")), ((0, "HB2"), (0, "HA"))]
    bonded = {frozenset((a.name, b.name)) for a, b in modeller.topology.bonds() if a.residue.index == b.residue.index == 0}
    assert {frozenset(("CA", "HA")), frozenset(("CB", "HB2")), frozenset(("CB", "HB3"))} <= bonded


TOY_TEMPLATES = """
<ForceField>
  <AtomTypes>
    <Type name="toy-C" class="toy-C" element="C" mass="12.011"/>
    <Type name="toy-H" class="toy-H" element="H" mass="1.008"/>
    <Type name="toy-F" class="toy-F" element="F" mass="18.998"/>
  </AtomTypes>
  <Residues>
    <Residue name="HCF">
      <Atom name="C1" type="toy-C"/><Atom name="H1" type="toy-H"/><Atom name="F1" type="toy-F"/>
      <Bond atomName1="C1" atomName2="H1"/><Bond atomName1="C1" atomName2="F1"/>
    </Residue>
    <Residue name="CC">
      <Atom name="C1" type="toy-C"/><Atom name="C2" type="toy-C"/>
      <Bond atomName1="C1" atomName2="C2"/>
      <ExternalBond atomName="C1"/>
    </Residue>
    <Residue name="ETF">
      <Atom name="C1" type="toy-C"/><Atom name="H1" type="toy-H"/><Atom name="H2" type="toy-H"/>
      <Atom name="C2" type="toy-C"/><Atom name="H3" type="toy-H"/><Atom name="F1" type="toy-F"/>
      <Atom name="F2" type="toy-F"/>
      <Bond atomName1="C1" atomName2="H1"/><Bond atomName1="C1" atomName2="H2"/><Bond atomName1="C1" atomName2="C2"/>
      <Bond atomName1="C2" atomName2="H3"/><Bond atomName1="C2" atomName2="F1"/><Bond atomName1="C2" atomName2="F2"/>
    </Residue>
    <Residue name="ETH">
      <Atom name="C1" type="toy-C"/><Atom name="H1" type="toy-H"/><Atom name="H2" type="toy-H"/>
      <Atom name="C2" type="toy-C"/><Atom name="H3" type="toy-H"/><Atom name="H4" type="toy-H"/>
      <Bond atomName1="C1" atomName2="H1"/><Bond atomName1="C1" atomName2="H2"/><Bond atomName1="C1" atomName2="C2"/>
      <Bond atomName1="C2" atomName2="H3"/><Bond atomName1="C2" atomName2="H4"/>
      <ExternalBond atomName="C1"/>
    </Residue>
    <Residue name="DFM">
      <Atom name="C1" type="toy-C"/><Atom name="H1" type="toy-H"/><Atom name="H2" type="toy-H"/>
      <Atom name="F1" type="toy-F"/><Atom name="F2" type="toy-F"/>
      <Bond atomName1="C1" atomName2="H1"/><Bond atomName1="C1" atomName2="H2"/>
      <Bond atomName1="C1" atomName2="F1"/><Bond atomName1="C1" atomName2="F2"/>
    </Residue>
    <Residue name="MTL">
      <Atom name="C1" type="toy-C"/><Atom name="H1" type="toy-H"/><Atom name="H2" type="toy-H"/><Atom name="H3" type="toy-H"/>
      <Bond atomName1="C1" atomName2="H1"/><Bond atomName1="C1" atomName2="H2"/><Bond atomName1="C1" atomName2="H3"/>
      <ExternalBond atomName="C1"/>
    </Residue>
    <Residue name="END">
      <Atom name="C1" type="toy-C"/>
      <ExternalBond atomName="C1"/>
    </Residue>
  </Residues>
</ForceField>
"""


def test_template_atom_name_is_kept_only_if_it_fits(tmp_path):
    # The match uses the element of an atom and its bond to another residue, besides the internal
    # bonds. A name on an atom of another element, or on the atom that is not bonded outward, does
    # not fit the template. The atoms are then named as the force field matched them.
    (tmp_path / "toy.xml").write_text(TOY_TEMPLATES)
    forcefield = app.ForceField(str(tmp_path / "toy.xml"))
    elements = {"C": app.element.carbon, "H": app.element.hydrogen, "F": app.element.fluorine}

    def names(residue, atoms, bonds, outward=None):
        """Return the names given to a residue of ``atoms`` with ``bonds`` between them.

        ``atoms`` is a sequence of (name, element) pairs and ``bonds`` uses their indices. The atom
        ``outward`` is bonded to a second residue of one carbon."""
        topology = app.Topology()
        chain = topology.addChain()
        first = topology.addResidue(residue, chain)
        made = [topology.addAtom(name, elements[symbol], first) for name, symbol in atoms]
        for i, j in bonds:
            topology.addBond(made[i], made[j])
        if outward is not None:
            topology.addBond(made[outward], topology.addAtom("C1", app.element.carbon, topology.addResidue("END", chain)))
        bonded = forcefield._buildBondedToAtomList(topology)
        template, matches = forcefield._getResidueTemplateMatches(first, bonded)
        assert template.name == residue
        return modeller_module._templateNames(first, template, matches, bonded)

    # Template names on the correct atoms, in a different order than in the template, are kept.
    assert names("HCF", (("F1", "F"), ("C1", "C"), ("H1", "H")), ((1, 0), (1, 2))) == ["F1", "C1", "H1"]
    # a name that is not in the template is replaced by the remaining one
    assert names("HCF", (("F1", "F"), ("C1", "C"), ("HX", "H")), ((1, 0), (1, 2))) == ["F1", "C1", "H1"]
    # The hydrogen and fluorine names are exchanged. The bonds between the names match the template,
    # the elements do not.
    assert names("HCF", (("H1", "F"), ("C1", "C"), ("F1", "H")), ((1, 0), (1, 2))) == ["F1", "C1", "H1"]
    # two carbons, with C2 bonded outward although the template bonds C1 outward
    assert names("CC", (("C1", "C"), ("C2", "C")), ((0, 1),), outward=0) == ["C1", "C2"]
    assert names("CC", (("C1", "C"), ("C2", "C")), ((0, 1),), outward=1) == ["C2", "C1"]
    # a repeated name belongs to neither atom, so both are renamed
    assert names("CC", (("C1", "C"), ("C1", "C")), ((0, 1),), outward=1) == ["C2", "C1"]

    # Two carbons again, with two hydrogens on the first and one hydrogen and two fluorines on the
    # second. The hydrogen of the second carbon is between those of the first. The force field
    # decides which of two equivalent atoms gets which name, so the test first obtains its match
    # with names that are not in the template.
    bonds = ((0, 1), (0, 2), (1, 3), (0, 4), (1, 5), (1, 6))

    def ethane(*others):
        return names("ETF", (("C1", "C"), ("C2", "C")) + tuple(zip(others, "HHHFF")), bonds)
    match = ethane("X1", "X2", "X3", "X4", "X5")
    assert match[:2] == ["C1", "C2"] and match[3] == "H3"
    assert {match[2], match[4]} == {"H1", "H2"} and {match[5], match[6]} == {"F1", "F2"}
    # A hydrogen of the first carbon keeps a name that the match assigns to the other hydrogen.
    # Among the atoms without a template name, the hydrogen of the second carbon takes H3 first,
    # because the match has a free name for it. The others then take the remaining names. In atom
    # order it would get a name of the first carbon, which does not fit the template.
    assert ethane(match[4], "X2", "X3", "X4", "X5") == ["C1", "C2", match[4], "H3", match[2], match[5], match[6]]
    # A repeated name belongs to no atom, so those atoms are renamed. The others keep their names,
    # here the fluorines, which are named in the reverse order of the match.
    assert ethane("H1", "H3", "H1", match[6], match[5]) == ["C1", "C2", match[2], "H3", match[4], match[6], match[5]]

    # Three equivalent hydrogens. The last one has the name that the match gives the first. The
    # second takes its matched name, which is free, and the first takes the remaining one.
    def methyl(*others):
        return names("MTL", (("C1", "C"),) + tuple(zip(others, "HHH")), ((0, 1), (0, 2), (0, 3)), outward=0)
    match = methyl("X1", "X2", "X3")
    assert methyl("X1", "X2", match[1]) == ["C1", match[3], match[2], match[1]]

    # A fluorine and a hydrogen have no template name, and the remaining names come in the other
    # order. Each takes the name of its own element, and the atoms with template names keep them. In
    # name order the fluorine would get a hydrogen name, which does not fit the template. The match
    # would then rename two atoms that already had names.
    mixed_bonds = ((0, 1), (1, 2), (0, 3), (1, 4), (0, 5), (1, 6))      # C1, C2, F, H, H, H, F

    def mixed(*others):
        return names("ETF", (("C1", "C"), ("C2", "C")) + tuple(zip(others, "FHHHF")), mixed_bonds)
    match = mixed("X1", "X2", "X3", "X4", "X5")
    assert match[:2] == ["C1", "C2"] and match[4] == "H3"
    assert {match[3], match[5]} == {"H1", "H2"} and {match[2], match[6]} == {"F1", "F2"}
    assert mixed("FX", match[5], "H3", "HX", match[2]) == ["C1", "C2", match[6], match[5], "H3", match[3], match[2]]

    # Two hydrogens have no name, with that of the second carbon before that of the first. The two
    # remaining names are in the other order. Each takes a name that the template has on its own
    # carbon, and the two named hydrogens keep their names. Each carbon has two hydrogens, named by
    # the match in the reverse order.
    pairs = ((0, 1), (1, 2), (0, 3), (0, 4), (1, 5))                    # C1, C2, H of C2, H, H of C1, H of C2

    def two_carbons(*others):
        return names("ETH", (("C1", "C"), ("C2", "C")) + tuple(zip(others, "HHHH")), pairs, outward=0)
    match = two_carbons("X1", "X2", "X3", "X4")
    assert match[:2] == ["C1", "C2"]
    assert {match[3], match[4]} == {"H1", "H2"} and {match[2], match[5]} == {"H3", "H4"}
    # The named hydrogen of the first carbon precedes that of the second, so its other name is the
    # first remaining one.
    assert two_carbons("HX", "HY", match[3], match[2]) == ["C1", "C2", match[5], match[4], match[3], match[2]]

    # One carbon with two hydrogens and two fluorines. A fluorine and a hydrogen lack template
    # names, and the names that the match gives them are used by the two named atoms. Both remaining
    # names are on the same carbon, the hydrogen name first. Each atom takes the name of its own
    # element. Using neighbors alone would give the fluorine the hydrogen name.
    def one_carbon(*others):
        return names("DFM", (("C1", "C"),) + tuple(zip(others, "FHHF")), ((0, 1), (0, 2), (0, 3), (0, 4)))
    match = one_carbon("X1", "X2", "X3", "X4")
    assert match[0] == "C1" and {match[1], match[4]} == {"F1", "F2"} and {match[2], match[3]} == {"H1", "H2"}
    assert one_carbon("FX", "HX", match[2], match[1]) == ["C1", match[4], match[3], match[2], match[1]]


@pytest.mark.parametrize("name, constph", [("ASP", "AS4"), ("GLU", "GL4"), ("HIS", "HIP")])
def test_constph_named_last_residue_gets_plain_name(ff, name, constph):
    # the C-terminal residue of a tleap file, with the constant-pH name of its side chain
    peptide = _terminal_peptide(name, "C")
    list(peptide.topology.residues())[-1].name = constph
    modeller = CpHModeller(peptide.topology, peptide.positions)
    with pytest.warns(UserWarning, match=rf"The residues \['{constph} 2 of chain 1 \(index 1\)'\] are at chain "
                                         rf"ends") as caught:
        modeller.addTitratableHydrogens(ff, termini=True, platform=REFERENCE)
    assert len(caught) == 1
    sites = modeller.getTitrationSites()
    last = list(modeller.topology.residues())[-1]
    assert last.name == name and C_DUMMIES <= {a.name for a in last.atoms()}
    assert [(s.residueIndex, s.family) for s in sites] == [(1, "CTERM")] and _fit(modeller, sites)
    assert ff.createSystem(modeller.topology).getNumParticles() == modeller.topology.getNumAtoms()


def test_impossible_relaxation_is_skipped_with_warning(ff, monkeypatch):
    # The hydrogens are already placed at this point. A failed minimization only loses their
    # relaxation. The structure is the one that Modeller.addHydrogens produced, and a warning
    # reports this.
    def fails(*arguments, **keywords):
        raise mm.OpenMMException("no context on this platform")

    monkeypatch.setattr(modeller_module, "_relaxHydrogens", fails)
    bare = app.Modeller(*_structure(_capped("LYS")))
    bare.delete([a for a in bare.topology.atoms() if a.name.startswith("HZ")])
    modeller = CpHModeller(bare.topology, bare.positions)
    with pytest.warns(UserWarning, match=r"The added hydrogens were not relaxed \(OpenMMException: no context on this platform\)\. They keep the "
                                         r"positions from Modeller\.") as caught:
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert len(caught) == 1
    sites = modeller.getTitrationSites()
    assert [s.residueName for s in sites] == ["LYS"] and _fit(modeller, sites)
    # if nothing was added, there is nothing to relax and no warning
    monkeypatch.setattr(modeller_module, "_relaxHydrogens", fails)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CpHModeller(modeller.topology, modeller.positions).addTitratableHydrogens(ff, platform=REFERENCE)


def test_input_water_must_match_water_model_sites():
    # A crystal water is only an oxygen. With a water model that has a virtual site,
    # Modeller.addHydrogens fails on it with OpenMM's message. The description explains what to do,
    # and both ways work.
    forcefield = CpHForceField(FF19SB_CONSTPH, "amber19/opc.xml")

    def structure():
        water = app.Topology()
        water.addAtom("O", app.element.oxygen, water.addResidue("HOH", water.addChain("W"), "1"))
        both = app.Modeller(*_structure(_capped("LYS")))
        both.add(water, [mm.Vec3(1.5, 1.5, 1.5)] * u.nanometer)
        return CpHModeller(both.topology, both.positions)

    with pytest.raises(ValueError, match=r"No template found for residue 3 \(HOH\)\..* missing 1 extra (site|particle)"):
        structure().addTitratableHydrogens(forcefield, platform=REFERENCE)
    without = structure()
    without.deleteWater()
    without.addTitratableHydrogens(forcefield, platform=REFERENCE)
    kept = structure()
    kept.addHydrogens(platform=REFERENCE)
    kept.addExtraParticles(forcefield)
    kept.addTitratableHydrogens(forcefield, platform=REFERENCE)
    assert [a.name for a in list(kept.topology.residues())[3].atoms()] == ["O", "H1", "H2", "M"]
    for modeller in (without, kept):
        sites = modeller.getTitrationSites()
        assert [(s.residueIndex, s.residueName) for s in sites] == [(1, "LYS")] and _fit(modeller, sites)
        assert forcefield.createSystem(modeller.topology).getNumParticles() == modeller.topology.getNumAtoms()


def test_simulation_refuses_stale_sites(amber10):
    # Take the sites, then delete a molecule that precedes the prepared residue.
    from protonica.cphsimulation import CpHSimulation
    structure = _side_by_side(_capped("TYR"), _capped("ASP"))
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.addTitratableHydrogens(amber10, residues=["ASP"], platform=REFERENCE)
    early = modeller.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in early] == [(4, "AS4")]

    def simulation(sites):
        system = amber10.createSystem(modeller.topology)
        integrator = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtosecond)
        return CpHSimulation(modeller.topology, system, integrator, sites, platform=REFERENCE,
                             referenceEnergies=bundledEnergies())

    simulation(early)                                                    # the structure from which the sites were taken
    modeller.delete(list(modeller.topology.chains())[:1])
    with pytest.raises(ValueError, match=r"The titration site AS4 belongs to the residue with index 4, but the topology has only 3 "
                                         r"residues\..*Take the sites after the last change to the structure \(modeller\.getTitrationSites\(\)\)"):
        simulation(early)
    now = modeller.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in now] == [(1, "AS4")]
    assert simulation(now).topology is modeller.topology
    # hydrogens added before the residue shift its atoms but not its index
    bare = app.Modeller(*_structure(_capped("TYR")))
    bare.delete([a for a in bare.topology.atoms() if a.name == "HH"])
    structure = _side_by_side(bare, amber_input("AS4"))
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller._addTitratableHydrogens(amber10, [4], addHydrogens=False)
    early = modeller.getTitrationSites()
    modeller.addHydrogens(amber10, platform=REFERENCE)
    with pytest.raises(ValueError, match=r"The titration site AS4 of the residue with index 4 does not fit the topology\. Its atom '.*' has the "
                                         r"index.*, but this residue of the topology \(AS4 2\) has this atom at index.*\. "):
        simulation(early)
    assert simulation(modeller.getTitrationSites()).topology is modeller.topology
    # A residue that only resembles the residue of the site. It is the same tyrosine at the end of
    # its chain. After the first molecule is deleted, its atoms have the indices of the site atoms,
    # plus one extra atom. A System uses the C-terminal template for it. The charge of the second
    # oxygen would then be combined with the charges of an inner tyrosine.
    structure = _side_by_side(_capped("TYR"), _terminal_peptide("TYR", "C"))
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.warns(UserWarning, match="are left out"):
        modeller.addTitratableHydrogens(amber10, residues=["TYR"], platform=REFERENCE)
    early = modeller.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in early] == [(1, "TYR")]
    simulation(early)
    modeller.delete(list(modeller.topology.chains())[:1])
    assert modeller.getTitrationSites() == []
    with pytest.raises(ValueError, match=r"The titration site TYR of the residue with index 1 does not fit the topology\. This residue of the "
                                         r"topology \(TYR 2\) has the atoms \['OXT'\], which are not in the states of the site"):
        simulation(early)

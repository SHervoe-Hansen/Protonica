"""
Tests of CpHModeller, the Modeller that makes a structure titratable.

They check that

- a side chain that arrives under any of its names, with the bonds of PDBFile or of a prmtop, is
  made titratable without a warning, and the sites come in the order of the residues;
- the constructor bonds what PDBFile leaves unbonded (AS4 and GL4 of a tleap file with their peptide
  bond, the dummies of a C terminus) and nothing else, and its table is the force fields' templates;
- ``residues=`` and ``termini=`` select what their description says, leave out with a warning what
  does not titrate, and refuse the rest with the reason;
- a call may be made once, a failed one changes nothing (not the modeller, not the caller's
  topology), and no atom that was there moves, on a platform that works in single precision too;
- a residue that arrives protonated, or with part of its hydrogens, or with a hydrogen its states
  do not name, is completed or refused before OpenMM fails on it;
- ``pH=`` gives the residues that do not titrate the hydrogens of that pH and has each site start in
  the state that the acceptance of a move favors at it, with every proton of its states there;
- the sites are those of the structure as it is, through every method of the modeller that changes
  it, and are forgotten when a topology is put in by hand.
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
    """The shipped ACE-X-NME, with X's standard hydrogens."""
    return _pdb(f"ACE-{residue}-NME.pdb")


def _side_by_side(*structures, spacing=1.5):
    """The structures in one plain Modeller, each ``spacing`` nm further along x than the one before."""
    first = app.Modeller(structures[0].topology, structures[0].positions)
    for k, structure in enumerate(structures[1:], start=1):
        x = structure.positions.value_in_unit(u.nanometer)
        first.add(structure.topology, [mm.Vec3(p[0] + k * spacing, p[1], p[2]) for p in x] * u.nanometer)
    return first


def _numbers(positions):
    return np.array(positions.value_in_unit(u.nanometer), dtype=float)


def _described(topology):
    """What a topology holds, for a comparison: its atoms with their residues and chains, and its bonds."""
    atoms = [(a.name, a.element, a.id, a.residue.name, a.residue.index, a.residue.id, a.residue.insertionCode,
              a.residue.chain.index, a.residue.chain.id) for a in topology.atoms()]
    bonds = sorted(tuple(sorted((a.index, b.index))) for a, b in topology.bonds())
    return atoms, bonds


def _residue_named(topology, name):
    return next(r for r in topology.residues() if r.name == name)


def _fit(modeller, sites):
    """Whether every atom of every state of every site is the atom of that name in the site's residue."""
    residues, atoms = list(modeller.topology.residues()), list(modeller.topology.atoms())
    for site in sites:
        for state in site.protonationStates:
            for atom in state.atoms:
                found = atoms[atom.index]
                if found.name != atom.name or found.residue is not residues[site.residueIndex]:
                    return False
    return True


def _disulfide_pair():
    """Two capped cysteines without their HG, the second a mirror image of the first through a point
    beside its SG, and the two SG bonded."""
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
    """Two C-terminal cysteines without their HG, bonded through their SG."""
    first, second = _terminal_peptide("CYS", "C"), _terminal_peptide("CYS", "C")
    for structure in (first, second):
        structure.delete([a for a in structure.topology.atoms() if a.name == "HG"])
    shifted = [mm.Vec3(p.x + 0.4, p.y, p.z) for p in second.positions.value_in_unit(u.nanometer)] * u.nanometer
    first.add(second.topology, shifted)
    sulfurs = [a for a in first.topology.atoms() if a.name == "SG"]
    first.topology.addBond(sulfurs[0], sulfurs[1])
    return first


# ---------------------------------------------------------------------------
# A side chain under each of its names, and the order of the sites
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("as_pdb", [True, False], ids=["pdb", "prmtop"])
@pytest.mark.parametrize("standard, constph", STANDARD_NAME_CASES)
def test_a_side_chain_is_made_titratable_under_each_name_it_arrives_with(amber10, standard, constph, as_pdb):
    # the residue without its titratable protons, under a name that a file may give it, with the bonds
    # that PDBFile makes of its templates or those of the prmtop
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


def test_the_sites_of_a_peptide_with_termini_come_in_the_order_of_the_residues(ff):
    given = _side_by_side(_pdb("ALA-NME.pdb"), _pdb("ACE-GLY.pdb"), _capped("ASP"), _capped("HIS"),
                          _capped("LYS"), _capped("GLU"))
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(ff, termini=True, platform=REFERENCE)
    sites = modeller.getTitrationSites()
    # a terminus is listed where its residue is, not after the side chains
    assert [(s.residueIndex, s.residueName) for s in sites] == \
        [(0, "NALA"), (3, "CGLY4"), (5, "AS4"), (8, "HIP"), (11, "LYS"), (14, "GL4")]
    assert _fit(modeller, sites)
    # the dummies of the C terminus are put in among atoms that have ids: each gets one that no atom has
    ids = [atom.id for atom in modeller.topology.atoms()]
    assert len(set(ids)) == len(ids)
    assert C_DUMMIES <= {a.name for a in list(modeller.topology.residues())[3].atoms()}


# ---------------------------------------------------------------------------
# The pH the structure is prepared for
# ---------------------------------------------------------------------------

def _all_kinds():
    """The six side chains that titrate and one terminus of each kind, side by side."""
    return _side_by_side(_pdb("ALA-NME.pdb"), *(_capped(name) for name in ("ASP", "GLU", "HIS", "LYS", "CYS", "TYR")),
                         _pdb("ACE-ALA.pdb"))


@pytest.mark.parametrize("asked, states", [
    # ALA's amine, ASP, GLU, HIS, LYS, CYS, TYR, ALA's carboxyl
    ({}, [0, 0, 0, 2, 0, 0, 0, 0]),                      # of pH 7: the histidine as HIE, its favored tautomer
    ({"pH": 7}, [0, 0, 0, 2, 0, 0, 0, 0]),
    ({"pH": None}, [0, 0, 0, 0, 0, 0, 0, 0]),            # the first of each list: the histidine doubly protonated
    ({"pH": 2.0}, [0, 1, 1, 0, 0, 0, 0, 1]),
    ({"pH": 12.0}, [1, 0, 0, 2, 1, 1, 1, 0]),
])
def test_each_site_starts_in_the_state_its_model_pka_favors(ff, asked, states):
    given = _all_kinds()
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(ff, termini=True, platform=REFERENCE, **asked)
    sites = modeller.getTitrationSites()
    assert [s.referenceKey for s in sites] == ["NTERM", "AS4", "GL4", "HIP", "LYS", "CYS", "TYR", "CTERM"]
    assert [s.currentState for s in sites] == states
    # Every proton of every state is in the structure whatever the pH is, also those that OpenMM's
    # rules would leave out: HZ3 of a lysine above pH 10, HG of a cysteine above 8.5.
    assert _fit(modeller, sites)
    names = {residue.name: {a.name for a in residue.atoms()} for residue in modeller.topology.residues()}
    assert "HZ3" in names["LYS"] and "HG" in names["CYS"] and {"HD1", "HE2"} <= names["HIP"]
    # and the state stays with its residue through what is done to the structure afterwards
    modeller.delete([next(modeller.topology.chains())])
    assert [s.currentState for s in modeller.getTitrationSites()] == states[1:]


def test_the_state_a_ph_favors_is_the_one_the_acceptance_favors(ff):
    # The bias of a move, without reference energies, is the free energy of a model compound's form
    # over another's: no move away from the state chosen lowers it, at any pH.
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
                assert bias > 1e-9 or other > chosen      # the first of those that weigh the same
    assert len(seen) == 16                               # two forms of each: a histidine is never HID
    pKas["residues"]["HIP"] = {"HD1": 7.1, "HE2": 6.5}   # AMBER's assignment has HID in its place
    assert favoredState(sites[3], pKas, 9.0) == 1
    del pKas["residues"]["HIP"]["HE2"]
    with pytest.raises(ValueError, match="No model pKa is known for the proton HE2 of HIP"):
        favoredState(sites[3], pKas, 9.0)
    assert modelPKas()["residues"]["HIP"] == {"HD1": 6.5, "HE2": 7.1}          # a copy of the caller's own


def test_a_residue_that_does_not_titrate_gets_the_hydrogens_of_the_ph(ff):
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
    # a variant says it whatever the pH is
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
def test_a_residue_at_a_chain_end_gets_a_form_that_the_force_field_has_there(ff, amber10, residue, proton, pH,
                                                                             charge, end):
    # The force fields have residue templates of ASH, GLH, CYM and LYN inside a chain only, and OpenMM
    # gives those forms at a chain end as well: "No template found".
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
        assert len(warned) == 1 and f"for the form that pH {pH:g} gives them" in warned[0]
        assert f"['{residue} {1 if end == 'N' else 2} " in warned[0] and warned[0].endswith(f"of pH 7 ({residue}).")
        assert held(modeller) == held(ordinary)
        assert len(modeller.getTitrationSites()) == termini
        system = forcefield.createSystem(modeller.topology)
        nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        total = sum(nonbonded.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
                    for i in range(system.getNumParticles()))
        assert total == pytest.approx(charge + (1 if end == "N" else -1), abs=1e-4)
    # A form that is asked for is the caller's to answer for, ...
    given = _without_hydrogens(_terminal_peptide(residue, end))
    other = {"ASP": "ASH", "GLU": "GLH", "CYS": "CYX", "LYS": "LYN"}[residue]
    with pytest.raises(ValueError, match="No template found"):
        prepared(ff, pH, given, variants=[other if r.name == residue else None for r in given.topology.residues()])
    # ... and a hydrogen that the structure came with is kept, so the pH has nothing to choose.
    if residue in ("CYS", "LYS"):
        modeller, warned = prepared(ff, pH, _terminal_peptide(residue, end))
        assert not warned and proton in held(modeller)


def test_the_forms_that_openmm_chooses_by_the_ph_are_those_of_its_hydrogen_definitions(ff):
    given = _capped("ASP")
    app.Modeller(given.topology, given.positions).addHydrogens()               # which reads them
    chosen = {}
    for name, definition in app.Modeller._residueHydrogens.items():
        for hydrogen in definition.hydrogens:
            if hydrogen.maxph != float("inf"):
                assert name not in chosen
                chosen[name] = (hydrogen.name, hydrogen.maxph)
                assert (name in hydrogen.variants) == (7.0 <= hydrogen.maxph)  # the plain name is the form of pH 7
    assert chosen == {name: (hydrogen, highest) for name, (hydrogen, highest, _) in _FORMS_BY_PH.items()}
    # and the force field has the other form inside a chain, under the name it is looked for by
    for name, (_, _, form) in _FORMS_BY_PH.items():
        assert {form, "N" + name, "C" + name} <= set(ff._templates)


def test_a_chain_end_is_left_to_the_ph_where_the_force_field_has_the_form_or_none_is_chosen(ff, monkeypatch):
    lysine = _without_hydrogens(_terminal_peptide("LYS", "N"))
    assert [r.name for r in _formsWithoutTemplate(lysine.topology, lysine.positions, ff, 11.0)] == ["LYS"]
    assert _formsWithoutTemplate(lysine.topology, lysine.positions, ff, 7.0) == []
    inside = _without_hydrogens(_capped("LYS"))
    assert _formsWithoutTemplate(inside.topology, inside.positions, ff, 11.0) == []
    monkeypatch.setitem(ff._templates, "CLYN", None)                           # of the other end
    assert [r.name for r in _formsWithoutTemplate(lysine.topology, lysine.positions, ff, 11.0)] == ["LYS"]
    monkeypatch.setitem(ff._templates, "NLYN", None)
    assert _formsWithoutTemplate(lysine.topology, lysine.positions, ff, 11.0) == []
    # a sulfur that is bonded to another residue has no hydrogen at any pH
    cystine = _without_hydrogens(_terminal_cystine())
    assert _formsWithoutTemplate(cystine.topology, cystine.positions, ff, 9.0) == []
    modeller = CpHModeller(cystine.topology, cystine.positions)
    modeller.addTitratableHydrogens(ff, residues=[], pH=9.0, platform=REFERENCE)
    assert not [a for a in modeller.topology.atoms() if a.name == "HG"]


@pytest.mark.parametrize("pH, error, message", [
    ("7", TypeError, "pH"), (True, TypeError, "pH"), (float("nan"), ValueError, "pH"),
    (float("inf"), ValueError, "pH"),
])
def test_a_ph_that_is_none_is_refused_and_nothing_is_changed(ff, pH, error, message):
    given = _capped("HIS")
    modeller = CpHModeller(given.topology, given.positions)
    before = _described(modeller.topology)
    with pytest.raises(error, match=message):
        modeller.addTitratableHydrogens(ff, pH=pH, platform=REFERENCE)
    assert _described(modeller.topology) == before
    modeller.addTitratableHydrogens(ff, pH=7.0, platform=REFERENCE)
    assert [s.currentState for s in modeller.getTitrationSites()] == [2]


def test_a_proton_without_a_model_pka_leaves_the_modeller_as_it_was(ff, monkeypatch):
    given = _capped("HIS")
    modeller = CpHModeller(given.topology, given.positions)
    before = _described(modeller.topology)
    monkeypatch.setattr(modeller_module, "modelPKas", lambda: {"residues": {"HIP": {"HD1": 6.5}}})
    for asked in ({"pH": 7.0}, {}):
        with pytest.raises(ValueError, match="No model pKa is known for the proton HE2 of HIP.*With pH=None, "):
            modeller.addTitratableHydrogens(ff, platform=REFERENCE, **asked)
        assert _described(modeller.topology) == before
    modeller.addTitratableHydrogens(ff, pH=None, platform=REFERENCE)     # as the message says: none is asked for
    assert [s.currentState for s in modeller.getTitrationSites()] == [0]


def test_a_simulation_starts_in_the_states_of_the_ph(amber10):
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
    # the states that the Context holds, read back from it, and the charges of a neutral histidine
    assert simulation.protonation.pullCurrentState() == [2, 0]
    held = {name: charge for name, charge in zip(sites[0].getAtomNames(), simulation.protonation.getCharges(0))}
    assert held["HD1"] == 0.0 and held["HE2"] != 0.0
    assert sum(held.values()) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("pH, ions", [
    # ASP, GLU, HIS and LYS: the charge of the residue templates is -1 -1 +1 +1
    (None, {}),
    (2.0, {"CL": 2}),                                     # both acids start protonated
    (7.0, {"NA": 1}),                                     # the histidine starts as HIE
])
def test_the_ions_neutralize_the_states_that_the_sites_start_in(pH, ions):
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
    # What the count rests on where nothing is said: a residue template has its first state's charge.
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
def test_a_box_that_is_given_is_filled_and_the_sites_stay_where_they_are(box, edges):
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
def test_a_membrane_is_put_around_a_site_and_neutralized_for_the_state_it_starts_in():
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


def test_the_force_field_is_handed_on_as_it_is_where_every_site_starts_in_its_first_state(ff, monkeypatch):
    # To the methods that count a charge to neutralize it: addSolvent and addMembrane.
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
# The bonds that PDBFile leaves out
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("xml", [AMBER10_CONSTPH, FF19SB_CONSTPH], ids=["amber10", "ff19SB"])
@pytest.mark.parametrize("name", sorted(_REPAIR_BONDS))
def test_the_repair_table_holds_the_bonds_of_the_residue_template(xml, name):
    template = CpHForceField(xml)._templates[name]
    bonds = {frozenset((template.atoms[a].name, template.atoms[b].name)) for a, b in template.bonds}
    assert bonds == {frozenset(pair) for pair in _REPAIR_BONDS[name]}
    assert len(_REPAIR_BONDS[name]) == len(bonds)                       # no bond twice
    assert sorted(template.atoms[k].name for k in template.externalBonds) == ["C", "N"]
    # the table's residues are the ones with dummies on a side-chain carboxyl group, and no others
    assert sorted(_REPAIR_BONDS) == sorted(CARBOXYL_GEOMETRY)


@pytest.mark.parametrize("name", sorted(_REPAIR_BONDS))
def test_a_tleap_file_gets_the_bonds_that_pdbfile_leaves_out(amber10, name):
    path = os.path.join(AMBER_DIR, f"ACE-{name}-NME_leap.pdb")
    pdb = app.PDBFile(path)
    residue = _residue_named(pdb.topology, name)
    assert not [1 for a, b in pdb.topology.bonds() if a.residue is residue or b.residue is residue
                if a.residue is b.residue], "PDBFile bonds the residue now: the repair has lost its reason"
    count = pdb.topology.getNumAtoms()

    modeller = CpHModeller(pdb.topology, pdb.positions)
    assert modeller.topology is pdb.topology                            # repaired in place
    # the bonds are those of AMBER's own topology of the same structure
    reference = amber_input(name)
    assert [a.name for a in pdb.topology.atoms()] == [a.name for a in reference.topology.atoms()]
    assert _described(pdb.topology)[1] == _described(reference.topology)[1]
    assert _chainEnds(pdb.topology, _inNanometers(pdb.positions)) == {}
    # a second repair adds nothing
    again = CpHModeller(pdb.topology, pdb.positions)
    assert _described(again.topology)[1] == _described(reference.topology)[1]

    # and the structure, which has every hydrogen, passes through unchanged
    before = _numbers(pdb.positions)
    modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    assert modeller.topology.getNumAtoms() == count
    assert np.array_equal(_numbers(modeller.positions), before)
    assert [s.residueName for s in modeller.getTitrationSites()] == [name]


def _tleap_residue_after(first, name="AS4", gap=0.133, protons=1):
    """
    A chain of ``first`` (a structure whose last residue ends in a carbonyl C) and the residue
    ``name`` of the tleap file, unbonded as PDBFile leaves it, moved so that its N is ``gap`` nm
    from that C; with ``protons`` hydrogens on its N.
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


def test_the_peptide_bond_is_restored_only_between_residues_that_are_linked():
    ace = _pdb("ACE-ALA.pdb")
    acetyl = app.Modeller(ace.topology, ace.positions)
    acetyl.delete([r for r in acetyl.topology.residues() if r.name != "ACE"])
    carboxylate = app.Modeller(ace.topology, ace.positions)              # ACE-ALA, whose C has O and OXT

    # an amide N within a bond length of a carbonyl C: one chain, bonded C to N
    topology, positions = _tleap_residue_after(acetyl)
    CpHModeller(topology, positions)
    assert _peptide_bonds(topology) == [(0, "C", 1, "N")]
    assert _chainEnds(topology, _inNanometers(positions)) == {1: ("C",)}
    # too far for a bond: two chains
    topology, positions = _tleap_residue_after(acetyl, gap=0.25)
    CpHModeller(topology, positions)
    assert _peptide_bonds(topology) == []
    assert _chainEnds(topology, _inNanometers(positions)) == {1: ("N", "C")}
    # two chain ends that face each other stay two ends: an N with its three protons ...
    topology, positions = _tleap_residue_after(acetyl, protons=3)
    CpHModeller(topology, positions)
    assert _peptide_bonds(topology) == []
    assert {frozenset((a.name, b.name)) for a, b in topology.bonds() if a.residue.index == 1 and "N" in (a.name, b.name)} \
        == {frozenset(("N", h)) for h in ("H1", "H2", "H3", "CA")}       # (and the N's own bonds are made)
    assert _chainEnds(topology, _inNanometers(positions)) == {1: ("N", "C")}
    # ... and a C with its two oxygens (the carboxylate is an end; the N, with one proton and that
    # close to a C, is read as a residue whose bond the topology lacks, and none is made up for it)
    topology, positions = _tleap_residue_after(carboxylate)
    CpHModeller(topology, positions)
    assert [bond for bond in _peptide_bonds(topology) if 2 in (bond[0], bond[2])] == []
    assert _chainEnds(topology, _inNanometers(positions)) == {1: ("C",), 2: ("C",)}


def test_a_residue_with_its_bonds_is_left_alone():
    # GL4 from AMBER's topology has its bonds; one of them taken out is not put back, because the
    # residue is not one that PDBFile left unbonded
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


def test_a_structure_that_protonica_wrote_is_read_back_with_its_dummies_bonded(ff, tmp_path):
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
    # a bond that is there is not made a second time, by a further modeller or by the call
    count = pdb.topology.getNumBonds()
    CpHModeller(pdb.topology, pdb.positions)
    assert pdb.topology.getNumBonds() == count
    # prepared again with the same selection, nothing is added and nothing moves
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)
    assert _described(again.topology) == _described(pdb.topology)
    assert again.topology.getNumBonds() == count
    assert np.array_equal(_numbers(again.positions), _numbers(pdb.positions))
    assert [s.residueName for s in again.getTitrationSites()] == ["CGLY4"]

    # left out of the selection, the C terminus loses its dummies and is the force field's own again
    pdb = app.PDBFile(str(path))
    plain = CpHModeller(pdb.topology, pdb.positions)
    with pytest.warns(UserWarning, match="No residue of this structure titrates: "), \
            pytest.warns(UserWarning, match="dummy protons, but their termini are not selected"):
        plain.addTitratableHydrogens(ff, platform=REFERENCE)
    assert not C_DUMMIES & {a.name for a in plain.topology.atoms()}
    assert [t.name for t in ff.getMatchingTemplates(plain.topology)] == ["ACE", "CGLY"]
    assert plain.getTitrationSites() == []


# ---------------------------------------------------------------------------
# residues=
# ---------------------------------------------------------------------------

SIX = ["ASP", "GLU", "HIS", "LYS", "CYS", "TYR"]


def _six():
    """The six capped residues that titrate, side by side: residue 1 + 3k is the k-th of SIX."""
    return _side_by_side(*(_capped(name) for name in SIX))


def _prepared(forcefield, structure=None, **selection):
    structure = structure if structure is not None else _six()
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.addTitratableHydrogens(forcefield, platform=REFERENCE, **selection)
    return modeller


def test_without_a_selection_every_residue_that_titrates_is_made_titratable(ff, amber10):
    for forcefield in (ff, amber10):
        modeller = _prepared(forcefield)
        sites = modeller.getTitrationSites()
        assert [(s.residueIndex, s.residueName) for s in sites] == \
            [(1, "AS4"), (4, "GL4"), (7, "HIP"), (10, "LYS"), (13, "CYS"), (16, "TYR")]
        assert [r.name for r in modeller.topology.residues()][1::3] == ["AS4", "GL4", "HIP", "LYS", "CYS", "TYR"]
        assert _fit(modeller, sites)
        assert [s.currentState for s in sites] == [0, 0, 2, 0, 0, 0]           # those of pH 7: the histidine as HIE
        # every site holds every atom of its residue's states, the dummies among them
        names = {a.name for a in list(modeller.topology.residues())[1].atoms()}
        assert {"HD11", "HD12", "HD21", "HD22"} <= names


def test_the_states_of_the_force_field_keep_no_index_of_a_structure():
    # A site holds copies of the force field's states. Were they the states themselves, the next
    # structure prepared with the force field would be given the atom indices of this one.
    forcefield = CpHForceField(AMBER10_CONSTPH)
    modeller = _prepared(forcefield)
    sites = modeller.getTitrationSites()
    assert len(sites) == 6 and _fit(modeller, sites)
    assert all(atom.index is None for name in forcefield.protonationStates
               for state in forcefield.getResidueStates(name) for atom in state.atoms)
    again = sites[0].protonationStates[0].atoms[0]
    assert again.index is not None and again is not forcefield.getResidueStates(sites[0].residueName)[0].atoms[0]


def test_a_name_selects_every_residue_that_titrates_as_it_does(ff):
    # whatever the file calls it: AS4 and ASP, HIE and HIS, LYN and LYS, CYM and CYS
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
    # the glutamate was not named: it keeps its name and gets no dummies
    residues = list(modeller.topology.residues())
    assert residues[16].name == "GLU" and not {"HE11", "HE12"} & {a.name for a in residues[16].atoms()}
    # the neutral lysine and the thiolate were completed
    assert {"HZ1", "HZ2", "HZ3"} <= {a.name for a in residues[13].atoms()}
    assert "HG" in {a.name for a in residues[22].atoms()}
    assert _fit(modeller, sites)


def test_residues_are_selected_as_objects_and_together_with_names(ff):
    structure = _six()
    modeller = CpHModeller(structure.topology, structure.positions)
    residues = list(modeller.topology.residues())
    # a name twice, and a name with one of its residues, are one selection; a tuple and a set are lists
    modeller.addTitratableHydrogens(ff, residues=("GLU", residues[1], "GLU", residues[4], residues[16]),
                                    platform=REFERENCE)
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(1, "AS4"), (4, "GL4"), (16, "TYR")]
    assert [r.name for r in residues][1::3] == SIX, "the topology the modeller was given is not renamed"
    assert [r.name for r in modeller.topology.residues()][1::3] == ["AS4", "GL4", "HIS", "LYS", "CYS", "TYR"]
    assert modeller.topology is not structure.topology

    assert _prepared(ff, residues={"TYR"}).getTitrationSites()[0].residueName == "TYR"


def test_an_empty_selection_is_no_side_chain_and_differs_from_none(ff):
    modeller = _prepared(ff, residues=[])
    assert modeller.getTitrationSites() == []
    assert [r.name for r in modeller.topology.residues()][1::3] == SIX
    # the call was made all the same: the hydrogens are there, and it is not made twice
    with pytest.raises(RuntimeError, match="already been called"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)


@pytest.mark.parametrize("residues, error, message", [
    ("ASP", TypeError, r"residues=\['ASP'\]"),
    (3, TypeError, r"list\(modeller.topology.residues\(\)\)\[index\]"),
    ([3], TypeError, r"list\(modeller.topology.residues\(\)\)\[index\]"),
    ([None], TypeError, "residue names and Residue objects"),
    ({"ASP": True}, TypeError, "takes None, or a list"),
    (True, TypeError, r"takes None, or a list of residue names and Residue objects; got bool\.$"),
    ([True], TypeError, r"takes residue names and Residue objects; got True\.$"),
    (["ALA"], ValueError, "'ALA', which is no residue that titrates"),
    (["asp"], ValueError, "no residue that titrates"),
    (["CYX"], ValueError, "no residue that titrates"),
])
def test_a_selection_of_another_form_is_refused(ff, residues, error, message):
    structure = _six()
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(error, match=message):
        modeller.addTitratableHydrogens(ff, residues=residues, platform=REFERENCE)


@pytest.mark.parametrize("kind", [list, tuple, set, frozenset])
def test_a_selection_is_a_list_a_tuple_or_a_set(ff, kind):
    structure = _side_by_side(_pdb("ALA-NME.pdb"), _capped("ASP"), _capped("LYS"))
    modeller = CpHModeller(structure.topology, structure.positions)
    residues = list(modeller.topology.residues())
    modeller.addTitratableHydrogens(ff, residues=kind(["ASP", residues[6]]), termini=kind([(residues[0], "N")]),
                                    platform=REFERENCE)
    assert [s.residueName for s in modeller.getTitrationSites()] == ["NALA", "AS4", "LYS"]


def test_a_residue_that_cannot_be_selected_is_refused_with_the_reason(ff, amber10):
    structure = _six()
    modeller = CpHModeller(structure.topology, structure.positions)
    residues = list(modeller.topology.residues())
    with pytest.raises(TypeError, match=r"residues=\[residue\]"):
        modeller.addTitratableHydrogens(ff, residues=residues[1], platform=REFERENCE)
    with pytest.raises(ValueError, match="ACE 1 .*does not titrate"):
        modeller.addTitratableHydrogens(ff, residues=[residues[0]], platform=REFERENCE)
    other = list(_six().topology.residues())[1]
    with pytest.raises(ValueError, match="not a residue of this modeller's topology"):
        modeller.addTitratableHydrogens(ff, residues=[other], platform=REFERENCE)
    # ... nor is one of a larger topology, whose index this one does not have
    beyond = list(_side_by_side(_six(), _six()).topology.residues())[19]
    assert beyond.index >= len(residues)
    for selection in ({"residues": [beyond]}, {"termini": [(beyond, "N")]}):
        with pytest.raises(ValueError, match="not a residue of this modeller's topology"):
            modeller.addTitratableHydrogens(ff, platform=REFERENCE, **selection)
    # a force field that is no constant-pH force field, and one without states for the residue
    with pytest.raises(TypeError, match="CpHForceField"):
        modeller.addTitratableHydrogens(app.ForceField("amber14-all.xml"), platform=REFERENCE)
    plain = CpHForceField("amber14-all.xml")
    with pytest.raises(ValueError, match="no protonation states for AS4, the residue template on which ASP titrates"):
        modeller.addTitratableHydrogens(plain, residues=["ASP"], platform=REFERENCE)
    with pytest.raises(ValueError, match="no protonation states for AS4, the residue template on which the residue ASP"):
        modeller.addTitratableHydrogens(plain, residues=[residues[1]], platform=REFERENCE)
    # ... which, asked for everything it titrates, titrates nothing
    with pytest.warns(UserWarning, match="No residue of this structure titrates: the force field has no protonation"):
        modeller.addTitratableHydrogens(plain, platform=REFERENCE)
    assert modeller.getTitrationSites() == []


def test_a_chain_end_is_left_out_of_a_name_and_refused_as_an_object(ff):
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
        with pytest.warns(UserWarning, match=r"side chains of \['LYS 1 .*\(index 0\)'\] are left out.* Their "
                                             r"termini may titrate \(termini=\)\.$") as caught:
            modeller.addTitratableHydrogens(ff, residues=selection, platform=REFERENCE)
        assert len(caught) == 1
        assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(3, "LYS")]
    # the warning points to termini= only while a terminus is there to select: not when it is
    # selected, and not under a force field that titrates none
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
    # its terminus titrates, and then nothing warns: the side chain was not asked for
    structure = lysines()
    modeller = CpHModeller(structure.topology, structure.positions)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(0, "NLYS")]


def test_a_cysteine_in_a_disulfide_bond_is_left_out_of_a_name_and_refused_as_an_object(ff):
    structure = _side_by_side(_disulfide_pair(), _capped("CYS"), spacing=3.0)
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(ValueError, match=r"CYS 2 \(index 1\) cannot titrate: its sulfur is bonded to another residue "
                                         r"\(a disulfide bond, or a ligand\)\."):
        modeller.addTitratableHydrogens(ff, residues=[list(modeller.topology.residues())[1]], platform=REFERENCE)
    with pytest.raises(ValueError, match=r"Cannot titrate the cysteines \[\(1, 'CYS'\)\]: their sulfur is bonded to"):
        modeller._addTitratableHydrogens(ff, [1], platform=REFERENCE)
    with pytest.warns(UserWarning, match=r"cysteines \['CYS 2 .*\(index 1\)', 'CYS 2 .*\(index 4\)'\] are left out: "
                                         r"their sulfur is bonded to another residue") as caught:
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert len(caught) == 1
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(7, "CYS")]
    assert [sum(1 for a in r.atoms() if a.name == "HG") for r in modeller.topology.residues()][1::3] == [0, 0, 1]


def test_a_cysteine_with_a_ligand_on_its_sulfur_does_not_titrate():
    # a methyl group, a residue of its own, in the place of the proton: S-methylcysteine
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
    with pytest.raises(ValueError, match=r"CYS 2 \(index 1\) cannot titrate: its sulfur is bonded to another residue"):
        modeller.addTitratableHydrogens(forcefield, residues=[list(modeller.topology.residues())[1]])
    with pytest.warns(UserWarning, match=r"\['CYS 2 \(index 1\)'\] are left out: their sulfur is bonded") as caught:
        modeller.addTitratableHydrogens(forcefield, platform=REFERENCE)
    assert len(caught) == 1
    assert [s.residueIndex for s in modeller.getTitrationSites()] == [5]
    assert [r.index for r in modeller.topology.residues() if "HG" in {a.name for a in r.atoms()}] == [5]
    assert [t.name for t in forcefield.getMatchingTemplates(modeller.topology)][1] == "CYX"


def test_a_cystine_at_a_chain_end_titrates_neither_way(ff):
    # the side chains are at chain ends, and the termini are cystine's, for which the force field has
    # no four-placement template
    given = _terminal_cystine()
    modeller = CpHModeller(given.topology, given.positions)
    with pytest.warns(UserWarning, match="termini=True selects no terminus: "), \
            pytest.warns(UserWarning, match="at chain ends") as caught:
        modeller.addTitratableHydrogens(ff, termini=True, platform=REFERENCE)
    assert len(caught) == 2 and modeller.getTitrationSites() == []
    assert not [a for a in modeller.topology.atoms() if a.name in C_DUMMIES | {"HG"}]


@pytest.mark.parametrize("residue", ["LYS", "HIS", "ASP", "CYS", "TYR", "GLU"])
@pytest.mark.parametrize("end", ["N", "C"])
def test_the_side_chain_of_a_residue_at_either_chain_end_does_not_titrate(amber10, residue, end):
    # Its side-chain states are those of the residue inside a chain: on a terminal residue they would
    # overwrite the charges of the terminal amine or carboxylate (lysozyme's Lys1 carried +1.43).
    index = 0 if end == "N" else 1
    structure = _terminal_peptide(residue, end)
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.warns(UserWarning, match=r"are left out: they are at chain ends") as caught:
        modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    assert len(caught) == 1 and modeller.getTitrationSites() == []
    # it is prepared as the plain residue: no constant-pH name, no dummy proton
    prepared = list(modeller.topology.residues())[index]
    assert prepared.name == residue
    assert not {a.name for a in prepared.atoms()} & {"HD11", "HD12", "HD21", "HD22", "HE11", "HE12", "HE21", "HE22"}
    # asked for by itself it is refused, as an object and by its index
    structure = _terminal_peptide(residue, end)
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(ValueError, match="is at a chain end"):
        modeller.addTitratableHydrogens(amber10, residues=[list(modeller.topology.residues())[index]],
                                        platform=REFERENCE)
    with pytest.raises(ValueError, match="side chains of chain-terminal residues"):
        modeller._addTitratableHydrogens(amber10, [index], platform=REFERENCE)
    assert [r.name for r in modeller.topology.residues()] == [r.name for r in structure.topology.residues()]


# ---------------------------------------------------------------------------
# termini=
# ---------------------------------------------------------------------------

def _two_ends():
    """ALA-NME, ACE-GLY and a capped aspartate: an N terminus, a C terminus and a side chain."""
    return _side_by_side(_pdb("ALA-NME.pdb"), _pdb("ACE-GLY.pdb"), _capped("ASP"))


def test_termini_are_none_all_or_a_list(ff):
    assert [s.residueName for s in _prepared(ff, _two_ends()).getTitrationSites()] == ["AS4"]
    assert [s.residueName for s in _prepared(ff, _two_ends(), termini=False).getTitrationSites()] == ["AS4"]
    everything = _prepared(ff, _two_ends(), termini=True)
    sites = everything.getTitrationSites()
    assert [(s.residueIndex, s.residueName, s.family) for s in sites] == \
        [(0, "NALA", "NTERM"), (3, "CGLY4", "CTERM_GLY"), (5, "AS4", None)]
    assert _fit(everything, sites)
    # the residues keep their names; the N terminus's protons are named as its template names them
    residues = list(everything.topology.residues())
    assert [residues[i].name for i in (0, 3, 5)] == ["ALA", "GLY", "AS4"]
    assert {"H1", "H2", "H3"} <= {a.name for a in residues[0].atoms()}
    assert C_DUMMIES <= {a.name for a in residues[3].atoms()}

    structure = _two_ends()
    modeller = CpHModeller(structure.topology, structure.positions)
    residues = list(modeller.topology.residues())
    modeller.addTitratableHydrogens(ff, residues=[], termini=[(residues[3], "C"), [residues[3], "C"]], platform=REFERENCE)
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(3, "CGLY4")]
    assert "H3" in {a.name for a in list(modeller.topology.residues())[0].atoms()}     # hydrogens everywhere


def test_the_dummies_of_a_c_terminus_are_placed_in_the_amber_convention(ff):
    # as they are placed, before anything turns or relaxes them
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
    assert names[names.index("O"):names.index("O") + 3] == ["O", "HO1", "HO2"]       # each after its oxygen
    assert names[names.index("OXT"):] == ["OXT", "HXT1", "HXT2"]
    # and as the public call leaves them
    modeller = _prepared(ff, _pdb("ACE-GLY.pdb"), residues=[], termini=True)
    atoms = {a.name: a.index for a in list(modeller.topology.residues())[1].atoms()}
    x = _numbers(modeller.positions)
    for oxygen, (cis, trans) in (("O", ("HO2", "HO1")), ("OXT", ("HXT2", "HXT1"))):
        for proton, want in ((cis, 0.0), (trans, 180.0)):
            angle = _dihedral_deg(*(x[atoms[n]] for n in ("CA", "C", oxygen, proton)))
            assert abs((angle - want + 180.0) % 360.0 - 180.0) < 30.0, (proton, angle)
    bonded = {frozenset((a.name, b.name)) for a, b in modeller.topology.bonds() if a.residue.index == 1}
    assert {frozenset(pair) for pair in (("O", "HO1"), ("O", "HO2"), ("OXT", "HXT1"), ("OXT", "HXT2"))} <= bonded


def test_the_dummies_of_a_flat_c_terminus_stand_in_its_plane(ff):
    # The structures of tleap's have their carboxyl group at z = 0. Round-off of -1e-17 nm is the far edge of
    # the box in single precision, where OpenMM's CPU platform loses some of a proton's neighbors.
    structure = _terminal_peptide("LYS", "C")
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller._addTitratableHydrogens(ff, [], [(1, "C")], platform=REFERENCE, relax=False)
    z = _numbers(modeller.positions)[[a.index for a in modeller.topology.atoms() if a.name in C_DUMMIES], 2]
    assert len(z) == 4 and np.all(z == 0.0) and not np.any(np.signbit(z))


ADDED_ATOMS_CASES = [
    # the structure, what is left out of it, the selection, and the atoms that are added to it
    ("ACE-ASP-NME.pdb", (), {}, {(1, name) for name in ("HD11", "HD12", "HD21", "HD22")}),
    ("ACE-LYS-NME.pdb", ((1, "HZ1"), (1, "HB2")), {}, {(1, "HZ1"), (1, "HB2")}),
    ("ACE-GLY.pdb", (), {"residues": [], "termini": True}, {(1, name) for name in C_DUMMIES}),
    ("ACE-GLY.pdb", ((1, "HA2"),), {"residues": [], "termini": True}, {(1, name) for name in C_DUMMIES | {"HA2"}}),
]


@pytest.mark.parametrize("file, lacking, selection, added", ADDED_ATOMS_CASES,
                         ids=["the dummies of a side chain", "hydrogens that a side chain lacks",
                              "the dummies of a C terminus", "the dummies of a C terminus and a hydrogen it lacks"])
def test_the_relaxation_is_given_every_atom_that_was_added_and_no_other(ff, monkeypatch, file, lacking, selection,
                                                                        added):
    # The hydrogens that OpenMM adds and the dummies that are put on a C terminus afterwards (into
    # one more topology) are atoms that were added alike: one relaxation is given all of them, and
    # none of the atoms that came with the structure.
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
    # a dummy of a C terminus is placed at the angles of the convention with a bond of 0.096 nm,
    # which is not where the force field has it at rest: the relaxation moves each of them
    assert all(moved[key] for key in added if key[1] in C_DUMMIES)
    assert any(moved.values())


def test_a_force_field_without_termini_titrates_none(amber10):
    with pytest.warns(UserWarning, match="termini=True selects no terminus: "):
        modeller = _prepared(amber10, _capped("ASP"), termini=True)
    assert [s.residueName for s in modeller.getTitrationSites()] == ["AS4"]


@pytest.mark.parametrize("termini, error, message", [
    (None, TypeError, "termini= takes False"),
    ("N", TypeError, "termini= takes False"),
    (1, TypeError, "termini= takes False"),
    ([(0, "N")], TypeError, r"list\(modeller.topology.residues\(\)\)\[index\]"),
    (["N"], TypeError, r"termini=\[\(residue, 'N'\)\]"),
    ([("N", 0)], TypeError, "pairs"),
    ([(True, "N")], TypeError, r"pairs; got \(True, 'N'\)\.$"),
    ([True], TypeError, r"pairs; got True\.$"),
])
def test_termini_of_another_form_are_refused(ff, termini, error, message):
    structure = _two_ends()
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(error, match=message):
        modeller.addTitratableHydrogens(ff, termini=termini, platform=REFERENCE)


def test_a_terminus_that_cannot_titrate_is_refused_with_the_reason(ff):
    structure = _two_ends()
    modeller = CpHModeller(structure.topology, structure.positions)
    residues = list(modeller.topology.residues())
    with pytest.raises(TypeError, match=r"termini=\[\(residue, 'N'\)\]"):
        modeller.addTitratableHydrogens(ff, termini=[residues[0]], platform=REFERENCE)
    with pytest.raises(ValueError, match="A terminus is 'N' or 'C'; got 'n'"):
        modeller.addTitratableHydrogens(ff, termini=[(residues[0], "n")], platform=REFERENCE)
    # bonded to NME: named as the call names it, by the residue and not by an index
    with pytest.raises(ValueError, match=r"^The C terminus of ALA 1 .*\(index 0\) cannot titrate: the residue is "
                                         r"not at the C end of a chain\. The termini that can: the N terminus of "
                                         r"ALA 1 .*\(index 0\), the C terminus of GLY 2 .*\(index 3\)\.$"):
        modeller.addTitratableHydrogens(ff, termini=[(residues[0], "C")], platform=REFERENCE)
    with pytest.raises(ValueError, match="not a residue of this modeller's topology"):
        modeller.addTitratableHydrogens(ff, termini=[(list(_two_ends().topology.residues())[0], "N")],
                                        platform=REFERENCE)
    # a terminus of a force field that titrates none
    with pytest.raises(ValueError, match=r"^The N terminus of ALA 1 .*cannot titrate: the force field has no "
                                         r"protonation states for it\. The force field titrates no terminus of "
                                         r"this structure\.$"):
        modeller.addTitratableHydrogens(CpHForceField(AMBER10_CONSTPH), termini=[(residues[0], "N")],
                                        platform=REFERENCE)
    # a C terminus without its second oxygen
    structure = _pdb("ACE-GLY.pdb")
    bare = app.Modeller(structure.topology, structure.positions)
    bare.delete([a for a in bare.topology.atoms() if a.name == "OXT"])
    modeller = CpHModeller(bare.topology, bare.positions)
    with pytest.raises(ValueError, match=r"The C terminus of GLY 2 .*cannot titrate: it lacks the C terminus's "
                                         r"second oxygen \(OXT\)\. The force field titrates no terminus"):
        modeller.addTitratableHydrogens(ff, termini=[(list(modeller.topology.residues())[1], "C")], platform=REFERENCE)


def test_the_two_termini_of_a_one_residue_chain_do_not_both_titrate(ff):
    structure = _pdb("ACE-ALA.pdb")
    alone = app.Modeller(structure.topology, structure.positions)
    alone.delete([r for r in alone.topology.residues() if r.name == "ACE"])
    modeller = CpHModeller(alone.topology, alone.positions)
    residue = list(modeller.topology.residues())[0]
    with pytest.raises(ValueError, match=r"The residue ALA 2 .*\(index 0\) would carry two titration sites"):
        modeller.addTitratableHydrogens(ff, termini=[(residue, "N"), (residue, "C")], platform=REFERENCE)
    # ... and so does the selection by index, which the public method hands its own to
    with pytest.raises(ValueError, match=r"Residues \[0\] would carry two titration sites, both their termini"):
        CpHModeller(alone.topology, alone.positions)._addTitratableHydrogens(
            ff, [], [(0, "N"), (0, "C")], platform=REFERENCE)
    # all termini: the two are left out with a warning, which advises nothing: OpenMM has no
    # template for the residue, which is both ends of its chain, whichever terminus is selected
    for termini in (True, np.True_):
        with pytest.warns(UserWarning, match="No residue of this structure titrates: "), \
                pytest.warns(UserWarning, match=r"termini of \['ALA 2 .*\(index 0\)'\] are left out.*at most one "
                                                r"site\)\.$"):
            with pytest.raises(ValueError, match="No template found"):
                modeller.addTitratableHydrogens(ff, termini=termini, platform=REFERENCE)
    with pytest.raises(ValueError, match="No template found"):
        modeller.addTitratableHydrogens(ff, termini=[(residue, "N")], platform=REFERENCE)


def test_a_c_terminus_is_found_by_its_second_oxygen_and_named_by_its_template(ff):
    # oxygens named OT1/OT2 (CHARMM), with an acid proton on the second, in a topology built without
    # PDBFile, which would rename them
    structure = _with_acid_proton(_terminal_peptide("ALA", "C"))
    for atom in structure.topology.atoms():
        if atom.residue.name == "ALA":
            atom.name = {"O": "OT1", "OXT": "OT2", "HXT": "HT2"}.get(atom.name, atom.name)
    modeller = _prepared(ff, structure, residues=[], termini=True)
    names = {a.name for a in list(modeller.topology.residues())[1].atoms()}
    assert "HT2" not in names and {"O", "OXT"} | C_DUMMIES <= names
    assert [s.residueName for s in modeller.getTitrationSites()] == ["CALA4"]


# ---------------------------------------------------------------------------
# Once, and nothing changed by a call that fails
# ---------------------------------------------------------------------------

def test_a_second_call_is_refused_and_a_failed_one_may_be_made_again(ff):
    structure = _six()
    names = [r.name for r in structure.topology.residues()]
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(RuntimeError, match="no titration sites yet: call addTitratableHydrogens"):
        modeller.getTitrationSites()
    topology, positions = modeller.topology, modeller.positions
    before = _described(topology), _numbers(positions)

    # a failure late in the call: after the renaming, the clearing and Modeller.addHydrogens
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

    # the same call again succeeds, and then no other is taken
    modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert len(modeller.getTitrationSites()) == 6
    assert _described(topology) == before[0], "the caller's topology is not the one that was changed"
    prepared = _described(modeller.topology), _numbers(modeller.positions)
    for call in (lambda: modeller.addTitratableHydrogens(ff, platform=REFERENCE),
                 lambda: modeller.addTitratableHydrogens(ff, residues=[], platform=REFERENCE),
                 lambda: modeller._addTitratableHydrogens(ff, [1])):
        with pytest.raises(RuntimeError, match="already been called on this modeller"):
            call()
    assert (_described(modeller.topology), _numbers(modeller.positions))[0] == prepared[0]
    assert np.array_equal(_numbers(modeller.positions), prepared[1])
    assert len(modeller.getTitrationSites()) == 6


def test_a_selection_that_is_refused_leaves_the_names_of_the_callers_topology(ff):
    structure = _six()
    modeller = CpHModeller(structure.topology, structure.positions)
    carbon = next(a for a in list(modeller.topology.residues())[4].atoms() if a.name == "CD")
    plain = app.Modeller(modeller.topology, modeller.positions)
    plain.delete([carbon])
    modeller = CpHModeller(plain.topology, plain.positions)
    names = [r.name for r in plain.topology.residues()]
    with pytest.raises(ValueError, match=r"GLU 2 .*\(index 4\) lacks heavy atoms that its protonation states name: "
                                         r"\['CD'\]"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert [r.name for r in modeller.topology.residues()] == names == [r.name for r in plain.topology.residues()]
    assert modeller.topology is plain.topology


def test_the_positions_and_the_topology_have_to_fit(ff):
    structure = _capped("ASP")
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.positions = modeller.positions[:-1]
    with pytest.raises(ValueError, match="23 positions for a topology of 24 atoms"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)


# ---------------------------------------------------------------------------
# No atom that was there moves
# ---------------------------------------------------------------------------

def _in_single_precision(monkeypatch):
    """Make Modeller.addHydrogens hand its positions back as a GPU platform does: rounded to single."""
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


def test_no_atom_that_was_there_moves_by_a_bit(ff, monkeypatch):
    _in_single_precision(monkeypatch)
    structure = _side_by_side(_capped("ASP"), _capped("HIS"), _pdb("ACE-GLY.pdb"))
    given = _positions_by_name(structure.topology, structure.positions)
    assert any(np.float32(v) != v for xyz in given.values() for v in xyz)     # single precision would show
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.addTitratableHydrogens(ff, termini=True, platform=REFERENCE)
    after = _positions_by_name(modeller.topology, modeller.positions)
    assert len(after) > len(given)
    assert {key: after[key] for key in given} == given
    # the atoms that were added are the titratable protons, and they are where the force field puts them
    added = sorted(name for _, name in set(after) - set(given))
    assert added == sorted(["HD11", "HD12", "HD21", "HD22", "HD1", "HO1", "HO2", "HXT1", "HXT2"])


def test_the_relaxation_writes_back_the_added_atoms_only(ff, monkeypatch):
    # A platform in single precision hands every atom back rounded, the fixed ones too (the CPU
    # platform does not: it keeps the positions in double precision). Here the minimizer leaves the
    # context in that state, whatever the platform.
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
    assert any(np.float32(v) != v for xyz in given.values() for v in xyz)     # single precision would show
    modeller = CpHModeller(plain.topology, plain.positions)
    modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    after = _positions_by_name(modeller.topology, modeller.positions)
    assert {key: after[key] for key in given} == given
    added = {key: after[key] for key in set(after) - set(given)}
    assert sorted(name for _, name in added) == ["HG", "HH"]
    assert all(np.float32(v) == v for xyz in added.values() for v in xyz)     # these two are the relaxation's


@pytest.mark.parametrize("exchanged", [False, True], ids=["names that lie on the template", "names that do not"])
def test_the_atoms_that_were_added_are_told_by_their_place_and_not_by_their_names(ff, monkeypatch, exchanged):
    # an N terminus that arrives with one of its three protons: OpenMM adds two. Where the names
    # of the residue lie on its template, the proton keeps the one it came with. Where they do not
    # (HA and HB1 have changed places), every atom takes the name that the match gives it, and a
    # proton that was added may take the name of the one that was there: by its name it would pass
    # for that one, and would not be relaxed. Which of the three takes which name is the matcher's
    # to choose, so the proton comes under two names, and under one of them at least it loses its.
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
        # the names are the template's, each on the atom that the template has it on
        bonded = {frozenset((a.name, b.name)) for a, b in modeller.topology.bonds() if a.residue is first is b.residue}
        assert bonded == {frozenset(pair) for pair in (
            ("N", "H1"), ("N", "H2"), ("N", "H3"), ("N", "CA"), ("CA", "HA"), ("CA", "CB"), ("CA", "C"),
            ("CB", "HB1"), ("CB", "HB2"), ("CB", "HB3"), ("C", "O"))}
        assert [s.residueName for s in modeller.getTitrationSites()] == ["NALA"]
    assert kept_its_name == [True, True] if not exchanged else not all(kept_its_name)


def test_a_dummy_that_arrives_in_the_wrong_basin_is_turned_and_nothing_else_moves(amber10):
    given = amber_input("AS4")
    x = [mm.Vec3(*p) for p in _numbers(given.positions)]
    atoms = {a.name: a.index for a in given.topology.atoms() if a.residue.name == "AS4"}
    x[atoms["HD11"]], x[atoms["HD12"]] = x[atoms["HD12"]], x[atoms["HD11"]]      # the labels trade places
    modeller = CpHModeller(given.topology, x * u.nanometer)
    modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    after = _numbers(modeller.positions)
    moved = sorted(a.name for a in modeller.topology.atoms() if tuple(after[a.index]) != tuple(x[a.index]))
    assert moved == ["HD11", "HD12"]
    def angle(name):
        return _dihedral_deg(*(after[atoms[n]] for n in ("CB", "CG", "OD1", name)))
    assert abs(angle("HD12")) < 90.0 < abs(angle("HD11"))
    # the stages can be left out through the private call: without the turn the labels stay as they came
    modeller = CpHModeller(given.topology, x * u.nanometer)
    modeller._addTitratableHydrogens(amber10, [1], fixOrientation=False, addHydrogens=False)
    assert np.array_equal(_numbers(modeller.positions), np.array(x))
    assert [s.residueName for s in modeller.getTitrationSites()] == ["AS4"]


def test_two_dummies_of_one_oxygen_in_one_basin_are_parted_by_a_turn(amber10):
    # Modeller.addHydrogens can place both dummies of an oxygen in the same basin. Trading their
    # places cannot part them: the one in the wrong basin is turned about the C-O bond, which keeps
    # its bond length and its angle.
    given = amber_input("AS4")
    x = [mm.Vec3(*p) for p in _numbers(given.positions)]
    atoms = {a.name: a.index for a in given.topology.atoms() if a.residue.name == "AS4"}
    x[atoms["HD11"]] = _rotate_about_axis(x[atoms["HD11"]], x[atoms["CG"]], x[atoms["OD1"]], 180.0)

    def angle(positions, name):
        return _dihedral_deg(*(positions[atoms[n]] for n in ("CB", "CG", "OD1", name)))

    def bond(positions, name):
        return float(np.linalg.norm(np.array(positions[atoms["OD1"]]) - np.array(positions[atoms[name]])))

    assert abs(angle(x, "HD11")) < 90.0 and abs(angle(x, "HD12")) < 90.0          # both cis
    modeller = CpHModeller(given.topology, x * u.nanometer)
    modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    after = _numbers(modeller.positions)
    assert sorted(a.name for a in modeller.topology.atoms() if tuple(after[a.index]) != tuple(x[a.index])) == ["HD11"]
    assert abs(angle(after, "HD12")) < 90.0 < abs(angle(after, "HD11"))
    assert bond(after, "HD11") == pytest.approx(bond(x, "HD11"), abs=1e-9)


def test_positions_in_another_unit_are_read_in_it(amber10):
    given = amber_input("AS4", strip=TITRATABLE_PROTONS["AS4"])
    random.seed(3)
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    random.seed(3)
    other = CpHModeller(given.topology, given.positions.in_units_of(u.angstrom))
    other.addTitratableHydrogens(amber10, platform=REFERENCE)
    assert other.positions.unit == u.nanometer
    assert np.allclose(_numbers(other.positions), _numbers(modeller.positions), rtol=0.0, atol=1e-9)
    # and an array of numbers is in nanometers, as Modeller reads it
    random.seed(3)
    bare = CpHModeller(given.topology, _numbers(given.positions))
    bare.addTitratableHydrogens(amber10, platform=REFERENCE)
    assert np.array_equal(_numbers(bare.positions), _numbers(modeller.positions))


def test_the_platform_goes_to_both_contexts(amber10, monkeypatch):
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
# Residues that arrive protonated, incomplete or with other names
# ---------------------------------------------------------------------------

def test_an_aspartate_that_arrives_protonated_gets_its_dummies_in_place_of_the_acid_proton(ff):
    # as Modeller.addHydrogens itself protonates an aspartate at a low pH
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


def test_a_selected_residue_gets_all_its_protons_whatever_it_arrives_with(ff):
    # a neutral lysine with OpenMM's two protons (HZ1, HZ2), a thiolate, a neutral histidine of
    # either tautomer and one with no ring proton at all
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
def test_a_histidine_is_built_up_to_hip_whatever_hydrogens_it_arrives_with(amber10, keep):
    # A histidine without any hydrogen (from a crystal structure), with one ring proton (a neutral
    # tautomer) or with both: Modeller.addHydrogens would choose a neutral tautomer at pH 7, so the
    # modeller asks for the form with both ring protons, which is the one that titrates.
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
def test_the_atoms_that_a_residue_lacks_are_those_of_the_name_it_titrates_under(amber10, standard, constph):
    # a carboxylate without its dummies, still under its plain name: what it lacks is read from the
    # states of the name it titrates under, and a residue that does not titrate lacks nothing
    given = amber_input(constph, strip=TITRATABLE_PROTONS[constph], rename_to=standard, as_pdb=True)
    cap, residue, _ = given.topology.residues()
    assert _missingStateAtoms(amber10, residue) == sorted(TITRATABLE_PROTONS[constph])
    assert _missingStateAtoms(amber10, cap) == []
    modeller = CpHModeller(given.topology, given.positions)
    modeller.addTitratableHydrogens(amber10, platform=REFERENCE)
    assert [_missingStateAtoms(amber10, r) for r in modeller.topology.residues()] == [[], [], []]
    # one heavy atom fewer: it is named with the rest
    modeller.delete([a for a in modeller.topology.atoms() if a.name == "CB"])
    assert _missingStateAtoms(amber10, list(modeller.topology.residues())[1]) == ["CB"]


def test_the_variants_that_are_forced_are_variants_of_openmm():
    app.Modeller._loadStandardHydrogenDefinitions()
    assert _FORCED_VARIANTS == {"HIP": "HIP", "LYS": "LYS", "CYS": "CYS"}
    for residue, variant in (("HIS", "HIP"), ("LYS", "LYS"), ("CYS", "CYS")):
        assert variant in app.Modeller._residueHydrogens[residue].variants
    # tyrosine has none, and AS4 and GL4 have the definitions that this module loads
    assert not app.Modeller._residueHydrogens["TYR"].variants
    for name, geometry in CARBOXYL_GEOMETRY.items():
        defined = {h.name for h in app.Modeller._residueHydrogens[name].hydrogens}
        assert {h for _, pair in geometry["oxygens"] for h in pair} <= defined


def test_a_hydrogen_that_the_states_do_not_name_is_refused_before_openmm_drops_it(ff):
    # under a forced variant OpenMM takes off a hydrogen of another name and puts none in its place
    for name, old, new in (("LYS", "HZ1", "HZ4"), ("TYR", "HH", "HO"), ("ASP", "HB2", "HB1")):
        given = _capped(name)
        structure = app.Modeller(given.topology, given.positions)
        next(a for a in structure.topology.atoms() if a.name == old).name = new
        modeller = CpHModeller(structure.topology, structure.positions)
        with pytest.raises(ValueError, match=rf"{name} 2 .*holds hydrogens that its protonation states do not name: "
                                             rf"\['{new}'\]"):
            modeller.addTitratableHydrogens(ff, platform=REFERENCE)
        # not selected, the residue is OpenMM's business
        modeller.addTitratableHydrogens(ff, residues=[], platform=REFERENCE)


def test_a_selected_residue_without_bonds_or_with_a_name_twice_is_refused(ff):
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
    with pytest.raises(ValueError, match=r"LYS 2 .*\(index 1\) has no bond between two of its atoms"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)

    structure = app.Modeller(_capped("TYR").topology, _capped("TYR").positions)
    next(a for a in structure.topology.atoms() if a.name == "HB3").name = "HB2"
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(ValueError, match=r"holds the atom names \['HB2'\] more than once"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)


def test_a_structure_the_force_field_cannot_type_is_prepared_through_the_private_call(amber10):
    # the stages that build a System of the whole structure can be left out: a ligand without a
    # template beside a residue that has all its hydrogens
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
    # and without its hydrogens the residue is refused with what it lacks
    bare = amber_input("AS4", strip=TITRATABLE_PROTONS["AS4"])
    modeller = CpHModeller(bare.topology, bare.positions)
    with pytest.raises(ValueError, match=r"lacks atoms that its protonation states name: \['HD11', 'HD12', 'HD21', "
                                         r"'HD22'\]. Its hydrogens were not added"):
        modeller._addTitratableHydrogens(amber10, [1], addHydrogens=False)
    # and one that lacks a heavy atom is refused with that, on this path too: no hydrogen that
    # could be added would have filled the gap
    short = amber_input("AS4", strip=("OD2",))
    with pytest.raises(ValueError, match=r"lacks heavy atoms that its protonation states name: \['OD2'\]"):
        CpHModeller(short.topology, short.positions)._addTitratableHydrogens(amber10, [1], addHydrogens=False)
    for indices, message in (([7], "out of range"), ([1, 1], "Duplicate residue indices"), ([0], "Cannot titrate the "
                             "residues"), ([True], "out of range"), ([1.0], "out of range"), ([-1], "out of range")):
        with pytest.raises(ValueError, match=message):
            modeller._addTitratableHydrogens(amber10, indices)
    # by index, what does not titrate is refused, where the public call leaves it out of a name
    ff19sb = CpHForceField(FF19SB_CONSTPH)
    with pytest.raises(ValueError, match="side chains of chain-terminal residues"):
        CpHModeller(*_structure(_terminal_peptide("LYS", "N")))._addTitratableHydrogens(ff19sb, [0])
    with pytest.raises(ValueError, match=r"Cannot titrate the cysteines \[\(1, 'CYS'\)\]"):
        CpHModeller(*_structure(_disulfide_pair()))._addTitratableHydrogens(ff19sb, [1])
    with pytest.raises(ValueError, match=r"no protonation states for \['AS4'\]"):
        CpHModeller(*_structure(_capped("ASP")))._addTitratableHydrogens(CpHForceField("amber14-all.xml"), [1])
    with pytest.raises(ValueError, match="Duplicate termini"):
        CpHModeller(*_structure(_pdb("ALA-NME.pdb")))._addTitratableHydrogens(
            CpHForceField(FF19SB_CONSTPH), [], [(0, "N"), (0, "N")])
    # a terminus that is none of the chain's, and a C terminus without its second oxygen
    with pytest.raises(ValueError, match=r"^Cannot titrate the termini \[\(0, 'C'\)\]: not chain termini the force "
                                         r"field titrates\. Titratable termini, as \(residue index, terminus\): "
                                         r"\[\(0, 'N'\)\]\.$"):
        CpHModeller(*_structure(_pdb("ALA-NME.pdb")))._addTitratableHydrogens(ff19sb, [], [(0, "C")])
    bare = _terminal_peptide("ALA", "C")
    bare.delete([a for a in bare.topology.atoms() if a.name == "OXT"])
    with pytest.raises(ValueError, match=r"^Cannot titrate the termini \[\(1, 'C'\)\]: not chain termini the force "
                                         r"field titrates \(\[\(1, 'C'\)\] lack the C terminus's second oxygen, "
                                         r"OXT\)\. Titratable termini, as \(residue index, terminus\): \[\]\.$"):
        CpHModeller(*_structure(bare))._addTitratableHydrogens(ff19sb, [], [(1, "C")])


def _structure(source):
    return source.topology, source.positions


# ---------------------------------------------------------------------------
# The sites, through what is done to the structure afterwards
# ---------------------------------------------------------------------------

def _who(modeller, sites):
    """The sites as they are told apart: the residue's name and id, the site's name, its atoms' names."""
    residues = list(modeller.topology.residues())
    return [(residues[s.residueIndex].name, residues[s.residueIndex].id, s.residueName,
             tuple(a.name for a in s.protonationStates[0].atoms)) for s in sites]


def test_the_sites_follow_the_structure_through_the_methods_of_the_modeller():
    forcefield = CpHForceField(FF19SB_CONSTPH, "amber19/opc.xml")
    structure = _side_by_side(_pdb("ALA-NME.pdb"), _pdb("ACE-GLY.pdb"), _capped("ASP"), _capped("HIS"), spacing=1.0)
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.addTitratableHydrogens(forcefield, termini=True, platform=REFERENCE)
    sites = modeller.getTitrationSites()
    who = _who(modeller, sites)
    assert [w[2] for w in who] == ["NALA", "CGLY4", "AS4", "HIP"]
    again = modeller.getTitrationSites()
    assert again == sites and all(a is not b for a, b in zip(again, sites))     # built anew at each call

    def unchanged():
        now = modeller.getTitrationSites()
        return _fit(modeller, now) and _who(modeller, now) == who

    # solvent and ions: the solute stays first, so even the indices stay
    modeller.addSolvent(forcefield, model="opc", padding=0.5 * u.nanometer, ionicStrength=0.3 * u.molar)
    waters = [r for r in modeller.topology.residues() if r.name == "HOH"]
    assert len(waters) > 100 and all(len(list(r.atoms())) == 4 for r in waters)     # OPC, with its site
    assert unchanged() and modeller.getTitrationSites() == sites
    # a molecule put in, hydrogens and extra particles asked for again, the water converted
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
    # atoms before the sites are taken out: the indices move, the sites follow
    first = modeller.getTitrationSites()[0].protonationStates[0].atoms[0].index
    nme = next(r for r in modeller.topology.residues() if r.name == "NME")
    modeller.delete([a for a in nme.atoms() if a.name == "H1"])
    moved = modeller.getTitrationSites()
    assert unchanged() and moved[0].protonationStates[0].atoms[0].index == first
    assert moved[1].protonationStates[0].atoms[0].index == sites[1].protonationStates[0].atoms[0].index - 1
    # the water goes (through delete, with a generator), and a prepared residue with it
    histidine = next(r for r in modeller.topology.residues() if r.name == "HIP")
    modeller.deleteWater()
    assert not [r for r in modeller.topology.residues() if r.name == "HOH"] and unchanged()
    modeller.delete([histidine_atom for histidine_atom in next(
        r for r in modeller.topology.residues() if r.name == "HIP").atoms()])
    del histidine
    left = modeller.getTitrationSites()
    assert _fit(modeller, left) and _who(modeller, left) == who[:3]
    # a residue that lost an atom of its states has a site that cannot be built
    aspartate = next(r for r in modeller.topology.residues() if r.name == "AS4")
    modeller.delete([a for a in aspartate.atoms() if a.name == "HD21"])
    with pytest.raises(ValueError, match=r"AS4 2 .*lacks the atom 'HD21'"):
        modeller.getTitrationSites()
    # through all of it the modeller went on knowing what it prepared: a second call is a second call
    with pytest.raises(RuntimeError, match="has already been called on this modeller"):
        modeller.addTitratableHydrogens(forcefield, platform=REFERENCE)


def test_equal_residue_numbers_are_told_apart_by_their_order():
    # three copies of one capped aspartate: every chain id and residue number is there three times
    forcefield = CpHForceField(FF19SB_CONSTPH)
    structure = _side_by_side(_capped("ASP"), _capped("ASP"), _capped("ASP"))
    modeller = CpHModeller(structure.topology, structure.positions)
    middle = list(modeller.topology.residues())[4]
    assert len({(r.chain.id, r.id, r.insertionCode) for r in modeller.topology.residues()}) == 3
    modeller.addTitratableHydrogens(forcefield, residues=[middle, list(modeller.topology.residues())[7]],
                                    platform=REFERENCE)
    assert [s.residueIndex for s in modeller.getTitrationSites()] == [4, 7]
    assert [r.name for r in modeller.topology.residues()][1::3] == ["ASP", "AS4", "AS4"]
    # the first copy goes: the two sites are the first and the second of their number now
    modeller.delete(list(modeller.topology.chains())[0:1])
    sites = modeller.getTitrationSites()
    assert [s.residueIndex for s in sites] == [1, 4] and _fit(modeller, sites)
    # the middle one of the three goes: the site left is the last one's
    modeller.delete([list(modeller.topology.residues())[1]])
    sites = modeller.getTitrationSites()
    assert [s.residueIndex for s in sites] == [3] and _fit(modeller, sites)
    assert [r.name for r in modeller.topology.residues()] == ["ACE", "NME", "ACE", "AS4", "NME"]
    modeller.delete([a for a in modeller.topology.atoms()])
    assert modeller.getTitrationSites() == []


def test_a_topology_put_in_by_hand_makes_the_modeller_forget_its_sites(ff):
    modeller = _prepared(ff, _capped("ASP"))
    assert len(modeller.getTitrationSites()) == 1
    modeller.positions = modeller.positions                              # positions may be assigned
    modeller.topology = modeller.topology                                # and the topology it has
    assert len(modeller.getTitrationSites()) == 1
    # another topology cannot be followed, however much it looks the same
    other = app.Modeller(modeller.topology, modeller.positions)
    other.add(modeller.topology, modeller.positions)
    modeller.topology, modeller.positions = other.topology, other.positions
    with pytest.raises(RuntimeError, match="a topology was assigned to modeller.topology after "
                                           r"addTitratableHydrogens\(\). Prepare the structure in a new one"):
        modeller.getTitrationSites()
    with pytest.raises(RuntimeError, match="no longer knows what it made titratable"):
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    modeller.deleteWater()                                               # its methods still work
    # as the message says: a new modeller takes the structure as it is, and nothing is added
    count = modeller.topology.getNumAtoms()
    fresh = CpHModeller(modeller.topology, modeller.positions)
    fresh.addTitratableHydrogens(ff, platform=REFERENCE)
    assert fresh.topology.getNumAtoms() == count
    assert [(s.residueIndex, s.residueName) for s in fresh.getTitrationSites()] == [(1, "AS4"), (4, "AS4")]
    assert np.array_equal(_numbers(fresh.positions), _numbers(modeller.positions))

    # before the call there is nothing to forget: a structure put in by hand is the one prepared
    modeller = CpHModeller(app.Topology(), [] * u.nanometer)
    given = _capped("GLU")
    modeller.topology, modeller.positions = given.topology, given.positions
    modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert [s.residueName for s in modeller.getTitrationSites()] == ["GL4"]
    # ... and gets the bonds the constructor would have given it, in the modeller and not in the
    # caller's topology, which the constructor never saw
    leap = app.PDBFile(os.path.join(AMBER_DIR, "ACE-AS4-NME_leap.pdb"))
    unbonded = _described(leap.topology)
    modeller = CpHModeller(app.Topology(), [] * u.nanometer)
    modeller.topology, modeller.positions = leap.topology, leap.positions
    modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert [s.residueName for s in modeller.getTitrationSites()] == ["AS4"]
    assert modeller.topology.getNumAtoms() == leap.topology.getNumAtoms()
    assert modeller.topology.getNumBonds() == amber_input("AS4").topology.getNumBonds()
    assert _described(leap.topology) == unbonded


def test_a_residue_changed_in_place_is_reported_and_not_taken_for_another(ff):
    # (a molecule in front, so that what is deleted below is beside no prepared residue)
    modeller = _prepared(ff, _side_by_side(_pdb("ALA-NME.pdb"), _capped("ASP"), _capped("TYR")))
    aspartate, tyrosine = (list(modeller.topology.residues())[i] for i in (3, 6))
    # renamed behind the modeller's back: the site is not handed out under another name
    aspartate.name = "ASP"
    with pytest.raises(RuntimeError, match=r"AS4 2 .*that was made titratable is now ASP 2 .*\(index 3\)"):
        modeller.getTitrationSites()
    # delete() goes on following it all the same, and with its name back the sites are there
    modeller.delete(list(modeller.topology.residues())[:2])
    list(modeller.topology.residues())[1].name = "AS4"
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(1, "AS4"), (4, "TYR")]
    # renumbered behind its back, and its chain relabelled, a residue is the residue it was
    tyrosine = list(modeller.topology.residues())[4]
    tyrosine.id, tyrosine.insertionCode, tyrosine.chain.id = "77", "B", "Q"
    sites = modeller.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in sites] == [(1, "AS4"), (4, "TYR")] and _fit(modeller, sites)
    # ... and the methods of the modeller go on following it, under the number it has now
    count = modeller.topology.getNumAtoms()
    modeller.delete([a for a in next(modeller.topology.residues()).atoms() if a.name == "H1"])
    assert modeller.topology.getNumAtoms() == count - 1
    modeller.addHydrogens(ff, platform=REFERENCE)
    assert modeller.topology.getNumAtoms() == count
    sites = modeller.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in sites] == [(1, "AS4"), (4, "TYR")] and _fit(modeller, sites)
    assert [(r.id, r.insertionCode, r.chain.id) for r in modeller.topology.residues()][4] == ("77", "B", "Q")
    # taken out of its place behind its back, it is not looked for, and delete() can follow it no further
    modeller.topology._chains.reverse()
    with pytest.raises(RuntimeError, match="AS4 2 .*that was made titratable is no longer in the topology at its "
                                           "place: the topology was changed in a way the modeller did not follow"):
        modeller.getTitrationSites()
    modeller.delete([])
    with pytest.raises(RuntimeError, match=r"no longer in the topology at its place when delete\(\) was called. "
                                           r"Prepare the structure in a new one"):
        modeller.getTitrationSites()


def _two_lysines(ff, select):
    """Two capped lysines with the same chain id and residue numbers, one of them made titratable."""
    structure = _side_by_side(_capped("LYS"), _capped("LYS"))
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller.addTitratableHydrogens(ff, residues=[list(modeller.topology.residues())[select]], platform=REFERENCE)
    assert [s.residueIndex for s in modeller.getTitrationSites()] == [select]
    return modeller


@pytest.mark.parametrize("change", ["id", "chain", "code", "every number"])
@pytest.mark.parametrize("select", [1, 4])
def test_of_two_residues_with_one_number_the_prepared_one_stays_the_prepared_one(ff, select, change):
    # a number, a chain's label or an insertion code changed in place leaves a residue the residue it is:
    # where the prepared one takes the other's number, or the other its, the site stays where it was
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
    # the other molecule goes, hydrogens are asked for again, a molecule is put in: the same residue
    modeller.delete([list(modeller.topology.chains())[0 if select == 4 else 1]])
    modeller.addHydrogens(ff, platform=REFERENCE)
    modeller.add(_capped("LYS").topology, _capped("LYS").positions)
    sites = modeller.getTitrationSites()
    assert [s.residueIndex for s in sites] == [1] and _fit(modeller, sites)
    assert [a.name for a in list(modeller.topology.residues())[1].atoms()] == \
        [a.name for a in residues[select].atoms()]


def test_a_prepared_residue_that_was_given_atoms_is_refused(ff):
    # the cap in front of a prepared lysine goes: the lysine is the residue it was, and no System takes it
    modeller = _prepared(ff, _side_by_side(_capped("LYS"), _capped("TYR")))
    modeller.delete([next(modeller.topology.residues())])
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(0, "LYS"), (3, "TYR")]
    with pytest.raises(ValueError, match="No template found for residue 0"):
        ff.createSystem(modeller.topology)
    # with the hydrogens of a chain end it is the N-terminal lysine for a System, and its site is not
    modeller.addHydrogens(ff, platform=REFERENCE)
    assert ff.createSystem(modeller.topology).getNumParticles() == modeller.topology.getNumAtoms()
    with pytest.raises(ValueError, match=r"The residue LYS 2 \(index 0\) holds atoms that it did not have when it "
                                         r"was made titratable: \['H2', 'H3'\]\. The protonation states of its "
                                         r"site, those of the residue template 'LYS', do not name them, and a System "
                                         r"may take another template for the residue, or none \(.*\)\. Prepare the "
                                         r"structure again, in a new one: CpHModeller\(modeller\.topology, "
                                         r"modeller\.positions\)\.$"):
        modeller.getTitrationSites()
    with pytest.raises(ValueError, match="holds atoms that it did not have"):    # at every call
        modeller.getTitrationSites()
    # as the message says: in a new modeller the residue is a chain end, whose terminus may titrate
    fresh = CpHModeller(modeller.topology, modeller.positions)
    with pytest.warns(UserWarning, match=r"side chains of \['LYS 2 \(index 0\)'\] are left out"):
        fresh.addTitratableHydrogens(ff, termini=True, platform=REFERENCE)
    sites = fresh.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in sites] == [(0, "NLYS"), (3, "TYR")] and _fit(fresh, sites)
    assert fresh.topology.getNumAtoms() == modeller.topology.getNumAtoms()

    # a terminus on a histidine with one ring proton, which is then given the other: NHIP for a System
    peptide = _terminal_peptide("HIS", "N")
    modeller = CpHModeller(peptide.topology, peptide.positions)
    modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)
    assert [s.residueName for s in modeller.getTitrationSites()] == ["NHIE"]
    modeller.addHydrogens(ff, pH=6.0, platform=REFERENCE)
    with pytest.raises(ValueError, match=r"HIS 1 .*holds atoms that it did not have when it was made titratable: "
                                         r"\['HD1'\]\. .*those of the residue template 'NHIE', do not name them"):
        modeller.getTitrationSites()

    # an atom put into a prepared residue by hand
    modeller = _prepared(ff, _capped("TYR"), residues=[])
    assert modeller.getTitrationSites() == []
    modeller = _prepared(ff, _pdb("ACE-GLY.pdb"), termini=True)
    last = list(modeller.topology.residues())[-1]
    assert [s.residueName for s in modeller.getTitrationSites()] == ["CGLY4"]
    modeller.topology.addAtom("HX", app.element.hydrogen, last)
    with pytest.raises(ValueError, match=r"GLY 2 .*holds atoms that it did not have .*\['HX'\]\. .*those of the "
                                         r"residue template 'CGLY4', do not name them"):
        modeller.getTitrationSites()
    # ... be it no hydrogen (a second oxygen on the C of a residue inside its chain makes a chain end
    # of it for a System), or under a name that the residue holds already: a System matches a
    # template by the atoms and their bonds, whatever they are called
    for name, element, given in (("OXT", app.element.oxygen, "TYR"), ("HA", app.element.hydrogen, "TYR"),
                                 ("OH", app.element.oxygen, "TYR")):
        modeller = _prepared(ff, _capped("TYR"), residues=[given])
        nme = list(modeller.topology.residues())[2]
        modeller.delete([nme])                                               # the residue is the last of its chain
        residue = list(modeller.topology.residues())[1]
        assert [s.residueName for s in modeller.getTitrationSites()] == ["TYR"]
        modeller.topology.addAtom(name, element, residue)
        with pytest.raises(ValueError, match=rf"TYR 2 .*holds atoms that it did not have when it was made "
                                             rf"titratable: \['{name}'\]\. "):
            modeller.getTitrationSites()


@pytest.mark.parametrize("name, constph, plain, terminal", [
    ("ASP", "AS4", "ASP", "NASP"), ("GLU", "GL4", "GLU", "NGLU"), ("HIS", "HIP", "HIS", "NHIP")])
def test_a_chain_end_named_for_constant_ph_is_prepared_under_its_plain_name(ff, amber10, name, constph, plain,
                                                                             terminal):
    # what is left when the cap in front of a prepared residue is cut off: a chain end under the name
    # it titrated by, with its dummies. No template of a chain end has them, and OpenMM adds no hydrogens
    # to a residue named HIP.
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
        # one warning, which names the residue as the structure does (and one more of a histidine's charge)
        assert len(caught) == (2 if name == "HIS" else 1), [str(w.message) for w in caught]
        assert (f"The residues ['{constph} 2 (index 0)'] are at chain ends, and the side chain of a chain-terminal "
                f"residue does not titrate (Protonica has no protonation states for it): they are prepared as "
                f"{plain}" + (", without the dummy protons of their carboxyl groups." if dummies else ".")
                ) == str(caught[0].message)
        first = next(modeller.topology.residues())
        names = {a.name for a in first.atoms()}
        assert first.name == plain and not names & dummies and {"H2", "H3"} <= names
        if name == "HIS":
            assert {"HD1", "HE2"} <= names                                   # the ring protons it had
        sites = modeller.getTitrationSites()
        assert [(s.residueIndex, s.residueName) for s in sites] == expected and _fit(modeller, sites)
        assert forcefield.createSystem(modeller.topology).getNumParticles() == modeller.topology.getNumAtoms()
        assert _described(left.topology) == given                            # the structure given is as it was
    # given as an object it is refused as any chain end, under the name the caller knows, and with no warning
    modeller = CpHModeller(left.topology, left.positions)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=rf"The residue {constph} 2 \(index 0\) is at a chain end"):
            modeller.addTitratableHydrogens(amber10, residues=[next(modeller.topology.residues())],
                                            platform=REFERENCE)
        # ... and through the private call it is prepared the same way, with the same warning
        with pytest.raises(UserWarning, match=rf"The residues \['{constph} 2 \(index 0\)'\] are at chain ends"):
            modeller._addTitratableHydrogens(amber10, [3])
    with pytest.warns(UserWarning, match="are at chain ends"):
        modeller._addTitratableHydrogens(amber10, [3])
    assert [(r.name, s.residueName) for r, s in zip(modeller.topology.residues(), modeller.getTitrationSites())] == \
        [(plain, "TYR")]


def test_a_chain_end_that_keeps_its_name_is_warned_of_as_before(ff):
    # two chain ends, one named for constant pH and one not: each is named once
    left = _prepared(ff, _side_by_side(_capped("ASP"), _capped("LYS")))
    left.delete([r for r in left.topology.residues() if r.name == "ACE"])
    modeller = CpHModeller(left.topology, left.positions)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    said = [str(w.message) for w in caught]
    assert len(said) == 2
    assert said[0].startswith("The residues ['AS4 2 (index 0)'] are at chain ends")
    assert said[1] == ("The side chains of ['LYS 2 (index 2)'] are left out: they are at chain ends, and Protonica "
                       "has no protonation states for the side chain of a chain-terminal residue. Their termini "
                       "may titrate (termini=).")
    assert modeller.getTitrationSites() == []


def test_a_topology_that_a_method_of_the_modeller_builds_is_followed_residue_by_residue(ff, monkeypatch):
    # what the modeller asks of the topology that one of its methods assigns: each prepared residue at
    # its place, under its number, as many-th of that number as it was, and under its name
    def after(change):
        def method(self, *arguments, **keywords):
            other = app.Modeller(self.topology, self.positions)
            other.add(_capped("TYR").topology, _capped("TYR").positions)     # a new topology, as every method builds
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
            with pytest.raises(RuntimeError, match="no longer knows what it made titratable: a residue that was "
                                                   "made titratable was not found again at its place in the "
                                                   "topology that one of the modeller's methods built"):
                modeller.getTitrationSites()

    # delete() says which residues it keeps, and they have to be the ones that are there afterwards
    plain = app.Modeller.delete

    def deleting(indices):
        return lambda self, toDelete: plain(self, [list(self.topology.residues())[i] for i in indices])

    def number(residue):
        residue.id = "22"

    def name(residue):
        residue.name = "LYN"

    for select, other, asked, done, kept in (
            (4, None, [0, 1, 2], [0, 1, 2], [1]),            # what was asked: the residue is followed
            (4, None, [3, 4, 5], [3, 4, 5], []),             # ... or deleted, with its site
            (1, None, [5], [0], None),                       # as many residues, others: another in its place
            (1, None, [3, 4, 5], [5], None),                 # more residues than expected, the first ones right
            (1, number, [3, 4, 5], [0, 1, 2], None),         # in its place a lysine with another number
            (1, name, [3, 4, 5], [0, 1, 2], None)):          # in its place a residue of its number, of another name
        modeller = _two_lysines(ff, select)
        if other is not None:
            other(list(modeller.topology.residues())[4])
        with monkeypatch.context() as patch:
            patch.setattr(app.Modeller, "delete", deleting(done))
            modeller.delete([list(modeller.topology.residues())[i] for i in asked])
        if kept is None:
            with pytest.raises(RuntimeError, match="no longer knows what it made titratable: Modeller.delete\\(\\) "
                                                   "kept other residues than this modeller expected"):
                modeller.getTitrationSites()
        else:
            assert [s.residueIndex for s in modeller.getTitrationSites()] == kept
    # after delete() the modeller follows the other methods as before it
    modeller = _two_lysines(ff, 4)
    modeller.delete(list(modeller.topology.residues())[:3])
    modeller.add(_capped("TYR").topology, _capped("TYR").positions)
    assert [s.residueIndex for s in modeller.getTitrationSites()] == [1]
    # a method of Modeller called past the modeller's own assigns a topology as anyone does
    modeller = _two_lysines(ff, 4)
    app.Modeller.delete(modeller, [])
    with pytest.raises(RuntimeError, match="a topology was assigned to modeller.topology after"):
        modeller.getTitrationSites()


def test_a_copy_of_a_modeller_has_the_sites_of_its_own_structure(ff):
    import copy
    import pickle
    modeller = _prepared(ff, _side_by_side(_capped("TYR"), _capped("ASP")))
    sites = modeller.getTitrationSites()
    for kind, other in (("deep", copy.deepcopy(modeller)), ("pickled", pickle.loads(pickle.dumps(modeller))),
                        ("shallow", copy.copy(modeller))):
        assert other.getTitrationSites() == sites and _fit(other, other.getTitrationSites())
        assert (other.topology is modeller.topology) == (kind == "shallow")
        if kind == "deep":
            # (OpenMM's deep copy of a topology keeps the bonds between the atoms of the original, so no
            # method of Modeller works on it: add() fails, and delete() drops every bond)
            continue
        other.add(_capped("LYS").topology, _capped("LYS").positions)
        other.delete([a for a in next(other.topology.residues()).atoms() if a.name == "H1"])
        moved = other.getTitrationSites()
        assert [(s.residueIndex, s.residueName) for s in moved] == [(1, "TYR"), (4, "AS4")] and _fit(other, moved)
        assert moved[0].protonationStates[0].atoms[0].index == sites[0].protonationStates[0].atoms[0].index - 1
        assert modeller.getTitrationSites() == sites and _fit(modeller, sites)    # the original is as it was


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


def test_a_residue_that_two_templates_match_is_given_its_template(tmp_path, monkeypatch):
    (tmp_path / "irons.xml").write_text(IRONS)
    forcefield = CpHForceField(FF19SB_CONSTPH, str(tmp_path / "irons.xml"))

    def structure(acid=False, second="ALA-NME.pdb"):
        """ACE-ASP-NME without the aspartate's hydrogens (but for its acid proton, with ``acid``), ALA-NME
        or another peptide, and an iron ion that is FE2 or FE3."""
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
    # with the template named, hydrogens are added and relaxed: both Systems of the call are given it
    relaxed = []
    relax = modeller_module._relaxHydrogens
    monkeypatch.setattr(modeller_module, "_relaxHydrogens", lambda topology, *arguments, **keywords: (
        relaxed.append({residue.name: name for residue, name in keywords["residueTemplates"].items()}),
        relax(topology, *arguments, **keywords))[-1])
    # ... also in a call that makes a new topology before it comes to them: one that takes an acid
    # proton off first, and one that gives a C terminus its dummies before the relaxation
    for termini, given, sites in ((False, {}, ["AS4"]), (True, {}, ["AS4", "NALA"]),
                                  (False, {"acid": True}, ["AS4"]),
                                  (True, {"second": "ACE-ALA.pdb"}, ["AS4", "CALA4"])):
        modeller = structure(**given)
        iron = list(modeller.topology.residues())[5]
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                   # "relaxation was skipped", for one
            modeller.addTitratableHydrogens(forcefield, termini=termini, platform=REFERENCE,
                                            residueTemplates={iron: "FE3"})
        assert [s.residueName for s in modeller.getTitrationSites()] == sites
        assert relaxed.pop() == {"FE": "FE3"} and not relaxed
        # the residues of the dictionary were those of the topology before the call
        assert iron is not list(modeller.topology.residues())[5]
        system = forcefield.createSystem(modeller.topology, residueTemplates={list(modeller.topology.residues())[5]: "FE3"})
        nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        assert nonbonded.getParticleParameters(system.getNumParticles() - 1)[0].value_in_unit(u.elementary_charge) == 3.0

    # what is refused, and why
    modeller = structure()
    residues = list(modeller.topology.residues())
    foreign = list(structure().topology.residues())[5]
    for given, error, message in (
            ([residues[5]], TypeError, "residueTemplates= takes a dictionary of residues of modeller.topology and "
                                       "the names of their residue templates; got list"),
            ({5: "FE3"}, TypeError, r"got 5: 'FE3' \(to pick a residue by its index, pass "
                                    r"list\(modeller.topology.residues\(\)\)\[index\]\)"),
            ({"FE": "FE3"}, TypeError, r"got 'FE': 'FE3'\.$"),
            ({residues[5]: 3}, TypeError, r"got <Residue 5 \(FE\) of chain 2>: 3\.$"),
            ({foreign: "FE3"}, ValueError, r"names the residue FE 1 of chain X \(index 5\), which is not a residue "
                                           "of this modeller's topology"),
            ({residues[5]: "FE9"}, ValueError, r"gives the residue FE 1 of chain X \(index 5\) the residue template "
                                               "'FE9', which the force field does not have"),
            ({residues[5]: "FE3", residues[1]: "AS4"}, ValueError,
             r"gives the residue template 'AS4' for the residue ASP 2 \(index 1\), which is made titratable: the "
             "modeller chooses the template of such a residue")):
        with pytest.raises(error, match=message):
            modeller.addTitratableHydrogens(forcefield, platform=REFERENCE, residueTemplates=given)
    # a terminus is a selected residue as a side chain is
    with pytest.raises(ValueError, match=r"'NALA' for the residue ALA 1 of chain A \(index 3\), which is made titratable"):
        modeller.addTitratableHydrogens(forcefield, residues=[], termini=True, platform=REFERENCE,
                                        residueTemplates={residues[5]: "FE3", residues[3]: "NALA"})
    # ... and a residue that is not selected in this call may be given the template it has anyway
    modeller.addTitratableHydrogens(forcefield, residues=[], platform=REFERENCE,
                                    residueTemplates={residues[5]: "FE2", residues[1]: "ASP"})
    assert modeller.getTitrationSites() == []


@pytest.mark.filterwarnings("ignore:The side chains of the histidines")        # (some keep both protons below)
def test_the_variants_of_the_residues_that_are_not_selected_are_taken(ff):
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

    # a histidine and a lysine that do not titrate, in the forms asked for; without, in those of pH 7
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
    # a selected residue gets all its protons: the variant that says so is taken, another is refused
    modeller = prepared([None, "HIP", None, None, "LYS", None, None, None, None], residues=["HIS", "LYS"])
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(1, "HIP"), (4, "LYS")]
    for variants, selection, error, message in (
            ([None, "HIE"] + [None] * 7, {}, ValueError,
             r"variants= gives the variant 'HIE' for the residue HIS 2 \(index 1\), whose side chain is made "
             r"titratable: such a residue is given all the protons that its protonation states name \(the variant "
             r"'HIP'\)\. Give None for it\."),
            ([None] * 7 + ["ASH", None], {}, ValueError,
             r"'ASH' for the residue ASP 2 \(index 7\), whose side chain is made titratable: such a residue is "
             r"given all the protons that its protonation states name\. Give None for it\."),
            ([None] * 8, {}, ValueError, "variants= holds 8 entries for a topology of 9 residues: it takes one "
                                         "for each residue, None where Modeller.addHydrogens is to choose"),
            ([None] * 10, {}, ValueError, "variants= holds 10 entries for a topology of 9 residues"),
            ("HID", {}, TypeError, "variants= takes a list with one entry for each residue of modeller.topology, "
                                   "the name of a variant or None; got str"),
            ({1: "HID"}, {}, TypeError, "got dict"),
            (9, {}, TypeError, "got int"),
            ([None, 3] + [None] * 7, {"residues": []}, TypeError,
             r"variants= takes the name of a variant or None for each residue; got 3 for the residue HIS 2 "
             r"\(index 1\)"),
            ([None, "HIX"] + [None] * 7, {"residues": []}, ValueError, "Illegal variant for HIS residue: HIX")):
        with pytest.raises(error, match=message):
            prepared(variants, **selection)

    # a variant for a residue under a name that Modeller.addHydrogens has no hydrogen definitions for
    # (the name of a form itself: a structure that was prepared before, a file of tleap's) would be
    # passed over without a word, and the residue would stay in the form it has
    before = _prepared(ff, _side_by_side(_capped("HIS"), _capped("HIS")))
    assert [r.name for r in before.topology.residues()] == ["ACE", "HIP", "NME"] * 2
    # (two residues of one name are refused under "that name")
    with pytest.raises(ValueError, match=r"for the residue HIP 2 \(index 1\) \('HID'\); the residue HIP 2 "
                                         r"\(index 4\) \('HIE'\), and Modeller\.addHydrogens has no hydrogen "
                                         r"definitions under that name: it neither"):
        CpHModeller(before.topology, before.positions).addTitratableHydrogens(
            ff, residues=[], platform=REFERENCE, variants=[None, "HID", None, None, "HIE", None])
    list(before.topology.residues())[4].name = "HIE"
    for variants, message in (
            ([None, "HID", None, None, None, None],
             r"variants= gives a variant for the residue HIP 2 \(index 1\) \('HID'\), and Modeller\.addHydrogens "
             r"has no hydrogen definitions under that name: it neither adds a hydrogen to such a residue nor takes "
             r"one off, so the residue would stay as it is\. A variant belongs to the residue it is a form of "
             r"\(\"HID\", \"HIE\" and \"HIP\" to one named HIS, .*\): give the residue that name first, or give "
             r"None for it and it is kept as it is\.$"),
            ([None, "HIP", None, None, "HIP", None],
             r"for the residue HIP 2 \(index 1\) \('HIP'\); the residue HIE 2 \(index 4\) \('HIP'\), and "
             r"Modeller\.addHydrogens has no hydrogen definitions under those names")):
        again = CpHModeller(before.topology, before.positions)
        given = _described(again.topology)
        with pytest.raises(ValueError, match=message):
            again.addTitratableHydrogens(ff, residues=[], platform=REFERENCE, variants=variants)
        assert _described(again.topology) == given
    with pytest.warns(UserWarning, match=r"\['HIP 2 \(index 1\)', 'HIE 2 \(index 4\)'\] do not titrate and come with"):
        again.addTitratableHydrogens(ff, residues=[], platform=REFERENCE, variants=[None] * 6)     # kept as they are
    assert [r.name for r in again.topology.residues()] == ["ACE", "HIP", "NME", "ACE", "HIE", "NME"]

    # a call that is refused for its variants has warned of nothing that it would have left out
    peptide = _terminal_peptide("LYS", "N")
    for refused in ({"variants": [None]}, {"residueTemplates": {next(peptide.topology.residues()): "NLYS"},
                                           "termini": True}):
        modeller = CpHModeller(peptide.topology, peptide.positions)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="variants= holds 1 entries|which is made titratable"):
                modeller.addTitratableHydrogens(ff, platform=REFERENCE, **refused)
    with pytest.warns(UserWarning, match="are left out"):
        CpHModeller(peptide.topology, peptide.positions).addTitratableHydrogens(ff, platform=REFERENCE)

    # the form of a residue whose terminus titrates is chosen so, and is the template of its site
    for variant, template, ring in (("HID", "NHID", ["HD1"]), ("HIE", "NHIE", ["HE2"]), ("HIP", "NHIP", ["HD1", "HE2"])):
        peptide = _terminal_peptide("HIS", "N")
        peptide.delete([a for a in peptide.topology.atoms() if a.name in ("HD1", "HE2")])
        modeller = CpHModeller(peptide.topology, peptide.positions)
        modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE, variants=[variant, None])
        sites = modeller.getTitrationSites()
        assert [s.residueName for s in sites] == [template] and _fit(modeller, sites)
        assert protons(modeller, 0, ("HD1", "HE2")) == ring
    # ... of a residue named HIS: under the name of a form there is nothing to choose (the same
    # peptide prepared as HIE and named so, as a file of tleap's names it), and a variant is refused
    # as it is for a residue of which nothing is selected
    peptide = _terminal_peptide("HIS", "N")
    peptide.delete([a for a in peptide.topology.atoms() if a.name in ("HD1", "HE2")])
    first = CpHModeller(peptide.topology, peptide.positions)
    first.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE, variants=["HIE", None])
    next(first.topology.residues()).name = "HIE"
    given = _described(first.topology)
    again = CpHModeller(first.topology, first.positions)
    with pytest.raises(ValueError, match=r"variants= gives a variant for the residue HIE 1 .*\(index 0\) "
                                         r"\('HID'\), and Modeller\.addHydrogens has no hydrogen definitions "
                                         r"under that name"):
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


def test_the_atoms_of_a_changed_residue_are_followed_by_their_names():
    from protonica.modeller import _origins
    # the same atoms: followed one by one, names twice or not
    assert _origins(_one_residue(["C1", "H1", "H1"]), _one_residue(["C1", "H1", "H1"])) == [0, 1, 2]
    # hydrogens added after their parents, and one taken off: by name
    assert _origins(_one_residue(["C1", "HX", "C2", "H2"]), _one_residue(["C1", "H1", "C2", "H3", "H2"])) == \
        [0, None, 2, None, 3]
    assert _origins(_one_residue(["C1", "HX"]), _one_residue(["C1", "H1"])) == [0, None]
    # a name twice, before or after, cannot be followed
    with pytest.raises(ValueError, match=r"holds the atom names \['H1'\] more than once"):
        _origins(_one_residue(["C1", "H1", "H1"]), _one_residue(["C1", "H1", "H1", "H2"]))
    with pytest.raises(ValueError, match=r"was given hydrogens under names it already holds \(\['H1'\]\)\. "
                                         r"Either the topology does not bond .*, or a hydrogen of the residue has "
                                         r"one of these names on another atom"):
        _origins(_one_residue(["C1", "H1"]), _one_residue(["C1", "H1", "H1"]))
    with pytest.raises(ValueError):                                      # not the same residues at all
        _origins(_one_residue(["C1"]), app.Topology())


# ---------------------------------------------------------------------------
# Modeller's own methods
# ---------------------------------------------------------------------------

def test_the_water_models_without_a_box_of_their_own_take_another_ones(monkeypatch):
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


def test_the_methods_of_modeller_keep_their_names_and_descriptions():
    import inspect
    for name in ("add", "delete", "deleteWater", "addSolvent", "addHydrogens", "addExtraParticles", "addMembrane"):
        own, inherited = getattr(CpHModeller, name), getattr(app.Modeller, name)
        assert own is not inherited and own.__name__ == name
        assert list(inspect.signature(own).parameters)[:2] == list(inspect.signature(inherited).parameters)[:2]
    assert inspect.signature(CpHModeller.addSolvent) == inspect.signature(app.Modeller.addSolvent)
    assert "opc" in CpHModeller.addSolvent.__doc__ and app.Modeller.addSolvent.__doc__.strip()[:40] in \
        CpHModeller.addSolvent.__doc__


def test_the_names_that_titrate_are_those_the_force_fields_have_states_for(ff, amber10):
    for forcefield in (ff, amber10):
        assert set(TITRATABLE_NAME_MAP.values()) <= set(forcefield.protonationStates)
    assert set(TITRATABLE_NAME_MAP.values()) == {"AS4", "GL4", "HIP", "CYS", "TYR", "LYS"}


def test_the_name_map_takes_every_name_of_a_file_to_the_one_it_titrates_under():
    # the names of a plain PDB file, of tleap, of CHARMM and of the tools that assign protonation
    # states (PROPKA, H++, pdb2pqr), each to the residue template that holds the states
    assert TITRATABLE_NAME_MAP == {
        "ASP": "AS4", "AS4": "AS4", "ASH": "AS4",
        "GLU": "GL4", "GL4": "GL4", "GLH": "GL4",
        "HIS": "HIP", "HID": "HIP", "HIE": "HIP", "HIP": "HIP", "HSD": "HIP", "HSE": "HIP", "HSP": "HIP",
        "CYS": "CYS", "CYM": "CYS",
        "LYS": "LYS", "LYN": "LYS",
        "TYR": "TYR",
    }
    # the half of a disulfide bond never titrates
    assert "CYX" not in TITRATABLE_NAME_MAP


# ---------------------------------------------------------------------------
# Where a warning points
# ---------------------------------------------------------------------------

def test_a_warning_of_the_modeller_points_at_the_line_that_called_it(ff, tmp_path):
    # (run from a file outside the package: the tests themselves are inside it, and its lines are skipped)
    structure = _side_by_side(_terminal_peptide("LYS", "N"), _capped("LYS"))
    modeller = CpHModeller(structure.topology, structure.positions)
    script = str(tmp_path / "prepare.py")
    line = 7
    with pytest.warns(UserWarning, match="left out") as caught:
        exec(compile("\n" * (line - 1) + "modeller.addTitratableHydrogens(ff, platform=platform)\n", script, "exec"),
             {"modeller": modeller, "ff": ff, "platform": REFERENCE})
    assert [(w.filename, w.lineno) for w in caught] == [(script, line)]


# ---------------------------------------------------------------------------
# What the reviews of the class found (24 December 2026)
# ---------------------------------------------------------------------------

def test_a_call_that_finds_nothing_to_titrate_says_why(ff, amber10):
    def said(forcefield, structure, **selection):
        modeller = CpHModeller(structure.topology, structure.positions)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            modeller.addTitratableHydrogens(forcefield, platform=REFERENCE, **selection)
        return len(modeller.getTitrationSites()), [str(w.message) for w in caught]

    nothing = "No residue of this structure titrates: "
    # An OpenMM force field, without the file that has the states.
    plain = CpHForceField("amber14-all.xml")
    assert said(plain, _capped("ASP")) == (0, [
        nothing + "the force field has no protonation states. Load a file that has them among the others, as in "
                  "CpHForceField('amber10-constph.xml', 'tip3p.xml')."])
    # A structure without a residue that titrates, and one without the residues that are named.
    alanines = _pdb("H-AAAAA-NH2.pdb")
    names = "ASP, CYS, GLU, HIS, LYS, TYR"
    assert said(amber10, alanines) == (0, [nothing + f"it has none of those that the force field titrates ({names})."])
    assert said(amber10, _capped("ASP"), residues=["HIS", "GLU"]) == (0, [
        nothing + "it has none of those that residues= names (GLU, HIS)."])
    # termini=True says so whether or not a side chain titrates; what is not asked for is not missed.
    for forcefield, structure, reason in (
            (amber10, _capped("ASP"), "no protonation states for termini (ff19SB-constph.xml has them, "
                                      "amber10-constph.xml has not)."),
            (ff, _capped("ASP"), "protonation states for none of the chain ends of this structure (a C terminus needs "
                                 "its second oxygen, OXT).")):
        assert said(forcefield, structure, termini=True) == (
            1, ["termini=True selects no terminus: the force field has " + reason])
    assert said(amber10, alanines, termini=True)[1][0].startswith(nothing)
    assert said(amber10, _capped("ASP"), residues=[]) == said(amber10, alanines, residues=[]) == (0, [])
    assert said(ff, alanines, termini=True) == (1, [])                 # its N terminus titrates
    assert said(amber10, _capped("ASP"), residues=["ASP", "HIS"]) == (1, [])


def test_two_residues_bonded_across_a_gap_are_warned_of(ff):
    def apart(by, box=None):
        """A capped aspartate whose NME is ``by`` nm further along x than the file has it (or further
        by the three numbers of ``by``)."""
        given = _capped("ASP")
        by = mm.Vec3(*by) if isinstance(by, tuple) else mm.Vec3(by, 0.0, 0.0)
        x = [p + by if atom.residue.name == "NME" else p
             for atom, p in zip(given.topology.atoms(), given.positions.value_in_unit(u.nanometer))]
        if box is not None:
            given.topology.setPeriodicBoxVectors(box)
        return CpHModeller(given.topology, x * u.nanometer)

    modeller = apart(1.0)
    with pytest.warns(UserWarning, match=r"bonded, C to N, over a distance that no bond spans: ASP 2 .*\(index 1\) "
                                         r"and NME 3 .*\(index 2\), 1\.\d\d nm\. Residues are missing") as caught:
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert len(caught) == 1
    assert [s.residueName for s in modeller.getTitrationSites()] == ["AS4"]     # inside its chain, by its bonds
    # a chain written across the edge of its box has no gap: the distance is that to the nearest image
    for box in ((mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3)),
                (mm.Vec3(3, 0, 0), mm.Vec3(1, 3, 0), mm.Vec3(1, 1, 3))):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            apart(3.0, box).addTitratableHydrogens(ff, platform=REFERENCE)
    with pytest.warns(UserWarning, match="over a distance that no bond spans"):
        apart(1.5, (mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))).addTitratableHydrogens(ff, platform=REFERENCE)
    # ... which in a box that is not rectangular is found by taking off c, then b, then a: one image
    # along b and c is none along a, though it is two thirds of a along x
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        apart((2.0, 4.0, 3.0), (mm.Vec3(3, 0, 0), mm.Vec3(1, 3, 0), mm.Vec3(1, 1, 3))).addTitratableHydrogens(
            ff, platform=REFERENCE)
    # the unit cube that a file without a cell carries (CRYST1 1.000 1.000 1.000, which PDBFile reads
    # as a box of 0.1 nm) is no box of the structure: every atom has an image within a bond of
    # every other in it. No image is taken in a box with a side of less than two bonds, be it one side
    # (the gap lies along the short side, where an image would close it)
    for sides, by in (((0.1, 0.1, 0.1), (0.0, 0.6, 0.0)), ((0.3, 0.3, 0.3), (0.0, 0.6, 0.0)),
                      ((0.3, 3.0, 3.0), (0.6, 0.0, 0.0)), ((3.0, 0.3, 3.0), (0.0, 0.6, 0.0)),
                      ((3.0, 3.0, 0.3), (0.0, 0.0, 0.6))):
        box = (mm.Vec3(sides[0], 0, 0), mm.Vec3(0, sides[1], 0), mm.Vec3(0, 0, sides[2]))
        with pytest.warns(UserWarning, match=r"over a distance that no bond spans: .*, 0\.[4-7]\d nm\. "):
            apart(by, box).addTitratableHydrogens(ff, platform=REFERENCE)
    # a peptide that lies whole in its box has no gap: a bond that points down an axis is as short
    # as one that points up it
    whole = _pdb("H-AAAAA-NH2.pdb")
    whole.topology.setPeriodicBoxVectors((mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CpHModeller(whole.topology, whole.positions).addTitratableHydrogens(ff, residues=[], platform=REFERENCE)
    # a selection that is refused has warned of nothing
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="no residue that titrates"):
            apart(1.0).addTitratableHydrogens(ff, residues=["ALA"], platform=REFERENCE)


def test_a_copy_of_a_structure_keeps_all_that_a_topology_holds():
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

    # a hydrogen put in: after its parent, bonded to it, and under a number that no atom holds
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
    # without a number among the ids, the count of the atoms is where the new ones start
    for atom in topology.atoms():
        atom.id = "id" + atom.id
    copy, _, _ = _rebuilt(topology, positions, {0: [("HO", "O1", np.array([9.0, 9.0, 9.0]))]})
    assert [a.id for a in copy.atoms()] == ["id10", "id11", "5", "id12", "idtail"]


def _forces(forcefield, topology, positions, indices):
    """The size of the force on each of the atoms, in kJ/mol/nm, with water built flexible."""
    system = forcefield.createSystem(topology, rigidWater=False)
    context = mm.Context(system, mm.VerletIntegrator(0.001), REFERENCE)
    context.setPositions(positions)
    forces = context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    return [float(np.linalg.norm(forces[i])) for i in indices]


def _energy(forcefield, topology, positions):
    """The potential energy in kJ/mol, with water built flexible."""
    context = mm.Context(forcefield.createSystem(topology, rigidWater=False), mm.VerletIntegrator(0.001), REFERENCE)
    context.setPositions(positions)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)


@pytest.mark.parametrize("water", ["with its hydrogens", "oxygens alone"])
def test_the_added_hydrogens_are_relaxed_beside_water(water, monkeypatch):
    # a lysine that lacks two hydrogens, and three waters around it. With rigid water in the System
    # of the relaxation, nothing moved beside a complete water, and the hydrogens given to a bare
    # oxygen stopped the relaxation (a constraint cannot hold an atom that is fixed).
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

    # What the relaxation did is read off where it is called: how far it moved each atom, and the
    # energy before and after. (No limit is set on the forces that are left: where the minimizer
    # stops among the soft turns of a water differs from one build of OpenMM to the next.)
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
        warnings.simplefilter("error")                                   # "Hydrogen relaxation was skipped"
        modeller.addTitratableHydrogens(forcefield, platform=REFERENCE)
    added = [a.index for a in modeller.topology.atoms() if (a.residue.index, a.name) not in there]
    assert len(added) == (2 if water == "with its hydrogens" else 8) == len(moves)
    assert max(moves) > 0.0, "the minimizer moved nothing"
    before, after = energies
    assert after < before, "the relaxation did not lower the energy"
    assert [s.residueName for s in modeller.getTitrationSites()] == ["LYS"]


def test_the_relaxation_goes_on_until_the_hydrogens_are_at_rest(ff):
    # every hydrogen of a capped lysine a little off its place: twenty iterations of the minimizer
    # leave forces of tens of kJ/mol/nm on them, and the relaxation is to end near none
    given = _capped("LYS")
    hydrogens = [a.index for a in given.topology.atoms() if a.element.symbol == "H"]
    x = _numbers(given.positions)
    rng = np.random.default_rng(3)
    for index in hydrogens:
        x[index] += 0.01 * rng.normal(size=3)
    positions = [mm.Vec3(*row) for row in x]
    assert max(_forces(ff, given.topology, positions * u.nanometer, hydrogens)) > 1000.0
    _relaxHydrogens(given.topology, positions, ff, hydrogens, platform=REFERENCE)
    assert max(_forces(ff, given.topology, positions * u.nanometer, hydrogens)) < 3.0     # 0.2 here; 20 after twenty
    heavy = [a.index for a in given.topology.atoms() if a.element.symbol != "H"]
    assert all(tuple(positions[i]) == tuple(x[i]) for i in heavy)


def test_the_relaxation_does_not_stop_where_the_minimizer_gives_up(ff):
    # The thiol proton of a cysteine that points at the amide proton of the cap next to it: next to no force acts on it there,
    # and it is not at rest. From some of these starts one minimization gives up and leaves a force of more than
    # 1000 kJ/mol/nm on the proton. (Which starts those are is a matter of the last digits.)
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
    """Have each minimization of the relaxation do the next of ``doings``, the last one again and again: ``"works"``, ``"gives up"``
    (and leaves the coordinates as they are), ``"uses up its iterations"``, ``"fails"``, or a number (gives up, with every
    free atom moved by that many nm along x). The list of those that were made is returned."""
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
    (("uses up its iterations",), 1, False),                  # a large structure: what it reached is taken, as it is
    (("gives up", "uses up its iterations"), 2, False),
    ((0.01, -0.02, -0.02), 5, True),                          # better once, then worse
    ((0.01, -0.02, "fails"), 3, True),
])
def test_a_minimization_that_gives_up_is_followed_by_another(ff, monkeypatch, doings, made, strained):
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
    if isinstance(doings[0], float):                                                   # the best of them is kept
        assert positions[proton][0] == pytest.approx(x[proton][0] - 0.01, abs=1e-6)
    assert told == (None if not strained else
                    f"The hydrogens that were added are still strained after {made} minimizations: the force on HG of CYS 2 "
                    f"(index 1) is {force:.4g} kJ/mol/nm. If another atom is too close to it, correct the structure; otherwise "
                    f"minimize the energy of the simulation before it runs (minimizeEnergy()).")


def test_a_first_minimization_that_fails_is_the_callers_to_tell(ff, monkeypatch):
    given = _capped("CYS")
    _minimizer(monkeypatch, "fails")
    with pytest.raises(mm.OpenMMException, match="NaN"):
        _relaxHydrogens(given.topology, _numbers(given.positions).tolist(), ff, [5], platform=REFERENCE)


def test_a_hydrogen_that_stays_strained_is_told_of_once_and_as_what_it_is(ff, monkeypatch):
    bare = app.Modeller(*_structure(_capped("CYS")))
    bare.delete([a for a in bare.topology.atoms() if a.name == "HG"])
    calls = _minimizer(monkeypatch, 0.02, "gives up")
    with pytest.warns(UserWarning, match="still strained after 5 minimizations: the force on HG of CYS 2 ") as told:
        CpHModeller(bare.topology, bare.positions).addTitratableHydrogens(ff, platform=REFERENCE)
    assert len(told) == 1 and len(calls) == 5
    with warnings.catch_warnings():                          # as an error it is not taken for a relaxation that failed
        warnings.simplefilter("error")
        del calls[:]
        with pytest.raises(UserWarning, match="^The hydrogens that were added are still strained"):
            CpHModeller(bare.topology, bare.positions).addTitratableHydrogens(ff, platform=REFERENCE)


def test_the_dummies_are_turned_before_the_added_atoms_are_relaxed(amber10, monkeypatch):
    # The relaxation comes last, so that what is handed back is what it left: a dummy that was
    # turned after it would be in a place the relaxation never saw.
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


def test_the_dummies_of_a_c_terminus_that_arrive_in_the_wrong_basin_are_turned(ff):
    # a structure that Protonica wrote, with the two dummies of one oxygen in each other's place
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


def test_a_selected_terminus_that_lacks_a_heavy_atom_is_refused_before_openmm_fails_on_it(ff):
    given = _pdb("ALA-NME.pdb")
    structure = app.Modeller(given.topology, given.positions)
    structure.delete([a for a in structure.topology.atoms() if a.residue.name == "ALA" and a.name in ("CB", "HB1", "HB2", "HB3")])
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.raises(ValueError, match=r"ALA 1 .*\(index 0\) lacks heavy atoms that its protonation states name: "
                                         r"\['CB'\]"):
        modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)


def test_what_was_called_once_is_said_before_the_selection_is_read(ff):
    modeller = _prepared(ff, _capped("ASP"))
    for selection in ({"residues": "ASP"}, {"residues": ["ALA"]}, {"termini": "N"}):
        with pytest.raises(RuntimeError, match="already been called on this modeller"):
            modeller.addTitratableHydrogens(ff, platform=REFERENCE, **selection)
    with pytest.raises(TypeError, match="CpHForceField"):                # but what is no force field comes first
        modeller.addTitratableHydrogens(None)


def _swapped(modeller):
    """The structure of a modeller of two molecules of equal size, the second one first: as many
    atoms, the same residue numbers, another order."""
    first, second = (app.Modeller(modeller.topology, modeller.positions) for _ in range(2))
    count = modeller.topology.getNumResidues() // 2
    first.delete(list(first.topology.residues())[count:])
    second.delete(list(second.topology.residues())[:count])
    second.add(first.topology, first.positions)
    assert second.topology.getNumAtoms() == modeller.topology.getNumAtoms()
    return second


def test_a_topology_of_the_same_size_put_in_by_hand_is_not_taken_for_the_modellers_own(ff, monkeypatch):
    def two_lysines():
        structure = _side_by_side(_capped("LYS"), _capped("LYS"))
        modeller = CpHModeller(structure.topology, structure.positions)
        modeller.addTitratableHydrogens(ff, residues=[list(modeller.topology.residues())[1]], platform=REFERENCE)
        assert [s.residueIndex for s in modeller.getTitrationSites()] == [1]
        return modeller

    # the two lysines in each other's place: by number and order the second would pass for the first
    modeller = two_lysines()
    other = _swapped(modeller)
    modeller.topology, modeller.positions = other.topology, other.positions
    with pytest.raises(RuntimeError, match="a topology was assigned to modeller.topology"):
        modeller.getTitrationSites()

    # ... and after one of the modeller's own methods has failed, too: it is no longer inside it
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


def test_a_modeller_that_prepared_nothing_forgets_as_any_other(ff):
    modeller = _prepared(ff, _capped("ASP"), residues=[])
    assert modeller.getTitrationSites() == []
    other = _capped("ASP")
    modeller.topology, modeller.positions = other.topology, other.positions
    with pytest.raises(RuntimeError, match="no longer knows what it made titratable: a topology was assigned"):
        modeller.getTitrationSites()
    with pytest.raises(RuntimeError, match="with the same selection"):
        modeller.getTitrationSites()


def test_a_residue_that_is_not_selected_keeps_its_hydrogens_and_gets_those_of_ph_7(ff):
    # the forms that the inherited addHydrogens gave beforehand: one with no fewer protons than
    # the residue has at pH 7 is kept, one with fewer gets them back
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
    """The charge that the System of a structure gives the residue of that index."""
    system = forcefield.createSystem(topology)                             # (which its forces live as long as)
    force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    return sum(force.getParticleParameters(a.index)[0].value_in_unit(u.elementary_charge)
               for a in list(topology.residues())[index].atoms())


def _messages(call):
    """What ``call()`` warned of."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught]


@pytest.mark.parametrize("name, constph, acid", [("ASP", "AS4", "ASH"), ("GLU", "GL4", "GLH")])
def test_an_acid_that_was_made_titratable_before_and_is_not_selected_is_the_plain_residue(ff, amber10, name, constph,
                                                                                           acid):
    # With its name and its dummies it would be the deprotonated residue at every pH, and say so to nobody.
    dummies = {h for _, pair in CARBOXYL_GEOMETRY[constph]["oxygens"] for h in pair}
    for forcefield, pH, variant, expected in ((ff, 7.0, None, name), (ff, 3.0, None, acid), (ff, 7.0, acid, acid),
                                              (amber10, 7.0, None, name), (amber10, 3.0, name, name)):
        before = _prepared(forcefield, _side_by_side(_capped(name), _capped("TYR")))
        assert [r.name for r in before.topology.residues()][1] == constph
        file = io.StringIO()
        app.PDBFile.writeFile(before.topology, before.positions, file)
        file.seek(0)
        for given in (before, app.PDBFile(file)):                   # as the modeller holds it, and read back
            modeller = CpHModeller(given.topology, given.positions)
            said = _messages(lambda: modeller.addTitratableHydrogens(
                forcefield, residues=["TYR"], pH=pH, variants=[None, variant] + [None] * 4, platform=REFERENCE))
            residue = list(modeller.topology.residues())[1]
            assert len(said) == 1 and said[0].startswith(f"The residues ['{constph} 2 ")
            assert said[0].endswith(f"] have the name that they titrate under, but are not selected: they are "
                                    f"prepared as {name}, without their dummy protons and with the hydrogens of the pH.")
            assert residue.name == name and not dummies & ({a.name for a in residue.atoms()} - {"HD2", "HE2"})
            assert forcefield.getMatchingTemplates(modeller.topology)[1].name == expected
            charge = -1.0 if expected == name else 0.0
            assert _charge_of(forcefield, modeller.topology, 1) == pytest.approx(charge, abs=1e-4)
            assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(4, "TYR")]
    # selected, it stays what it is, without a word
    modeller = CpHModeller(before.topology, before.positions)
    assert _messages(lambda: modeller.addTitratableHydrogens(amber10, residues=[name], platform=REFERENCE)) == []
    assert [(s.residueIndex, s.residueName) for s in modeller.getTitrationSites()] == [(1, constph)]


def test_a_histidine_that_keeps_both_ring_protons_is_warned_of(ff):
    before = _prepared(ff, _side_by_side(_capped("HIS"), _capped("TYR")))
    note = ("The side chains of the histidines ['{} 2 (index 1)'] do not titrate and come with both ring protons, "
            "which they keep: each has the charge +1, at pH {} as well. For a neutral one give \"HID\" or \"HIE\" in "
            "variants=, which takes it for a residue that is named HIS (residue.name = \"HIS\").")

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
    # what is as it should be is passed over: at a pH that protonates it, selected, given its form, or neutral
    assert prepared("HIS", pH=6.5) == ([], pytest.approx(1.0, abs=1e-4))
    assert prepared("HIP", residues=["HIS", "TYR"])[0] == []
    for variant in ("HID", "HIE"):
        assert prepared("HIS", variant=variant) == ([], pytest.approx(0.0, abs=1e-4))
    assert prepared("HIS", without=("HE2",)) == ([], pytest.approx(0.0, abs=1e-4))


@pytest.mark.parametrize("name, acid, proton, constph", [("ASP", "ASH", "HD2", "AS4"), ("GLU", "GLH", "HE2", "GL4")])
def test_an_acid_named_for_its_proton_titrates_as_any_other(ff, name, acid, proton, constph):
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
    # not selected it is what it is called
    modeller = CpHModeller(structure.topology, structure.positions)
    assert _messages(lambda: modeller.addTitratableHydrogens(ff, residues=[], platform=REFERENCE)) == []
    assert proton in {a.name for a in _residue_named(modeller.topology, acid).atoms()}
    assert _charge_of(ff, modeller.topology, 1) == pytest.approx(0.0, abs=1e-4)


def test_an_acid_that_does_not_titrate_is_refused_where_its_proton_would_have_no_charge(amber10):
    structure = _side_by_side(_capped("ASP"), _capped("GLU"), _capped("TYR"))
    modeller = CpHModeller(structure.topology, structure.positions)
    held = modeller.topology
    with pytest.raises(ValueError, match=r"do not titrate: ASP 2, GLU 2\. This force field's residue templates of them "
                                         r"\(ASH and GLH\) give that proton no charge"):
        modeller.addTitratableHydrogens(amber10, residues=["TYR"], pH=3.0, platform=REFERENCE)
    assert modeller.topology is held                         # and nothing has happened to the structure
    # as the message says: deprotonated ones, or let them titrate
    variants = [None, "ASP", None, None, "GLU"] + [None] * 4
    modeller.addTitratableHydrogens(amber10, residues=["TYR"], pH=3.0, variants=variants, platform=REFERENCE)
    assert [_charge_of(amber10, modeller.topology, k) for k in (1, 4)] == [pytest.approx(-1.0, abs=1e-4)] * 2
    modeller = _prepared(amber10, structure, pH=3.0)
    assert [(s.residueName, s.getStateNames()[s.currentState]) for s in modeller.getTitrationSites()] == \
        [("AS4", "ASH"), ("GL4", "GLH"), ("TYR", "TYR")]


def test_an_acid_that_comes_with_its_proton_loses_it_as_the_refusal_says(amber10):
    # A proton that is there is kept at every pH, so a higher one is no advice for it.
    given = _side_by_side(_capped("ASP"), _capped("GLU"), _capped("TYR"))
    structure = app.Modeller(given.topology, given.positions)
    structure.addHydrogens(pH=2.0, platform=REFERENCE)
    variants = [None, "ASP", None, None, "GLU"] + [None] * 4
    refused = lambda: pytest.raises(ValueError, match=r"\"ASP\" and \"GLU\" in its variants= take the proton off a residue "
                                                      r"of that name \(rename an ASH or a GLH first\), and a residue that "
                                                      r"came without the proton gets none at a pH above 4\.4")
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
    # The habit from OpenMM, to add the hydrogens first, is in the way here, and there is no need for it.
    modeller = CpHModeller(given.topology, given.positions)
    with pytest.raises(ValueError, match="which adds the other hydrogens as well, so do not call addHydrogens before it"):
        modeller.addHydrogens(amber10, pH=2.0, platform=REFERENCE)
    modeller.addTitratableHydrogens(amber10, pH=2.0, platform=REFERENCE)
    assert len(modeller.getTitrationSites()) == 3


def _reversed(structure):
    """``structure`` with the atoms of each residue in the opposite order."""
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


def test_the_atoms_of_a_terminus_keep_the_names_they_came_with(ff):
    # The atoms of a terminus take the names of its residue template, and where atoms are equivalent
    # (HB2 and HB3, O and OXT) the template lies on the residue in more than one way. The atoms are
    # not named by whichever of them the force field found: one that has a name of the template's
    # keeps it, so that no two atoms exchange their names.
    def renamed(structure):
        modeller = CpHModeller(structure.topology, structure.positions)
        came = {tuple(x): (a.residue.index, a.name) for a, x in zip(modeller.topology.atoms(), _numbers(modeller.positions))}
        modeller.addTitratableHydrogens(ff, residues=[], termini=True, platform=REFERENCE)
        went = {tuple(x): (a.residue.index, a.name) for a, x in zip(modeller.topology.atoms(), _numbers(modeller.positions))}
        return sorted((was, went[x]) for x, was in came.items() if went[x] != was), modeller

    # a C-terminal lysine with its atoms in the opposite order: O and OXT, and each pair of hydrogens
    changed, modeller = renamed(_reversed(_terminal_peptide("LYS", "C")))
    sites = modeller.getTitrationSites()
    assert changed == [] and [s.residueName for s in sites] == ["CLYS4"] and _fit(modeller, sites)
    # an N-terminal aspartate that came with HB2 and without HB3: the proton that is added goes in
    # front of the one that was there, and is HB3
    peptide = _terminal_peptide("ASP", "N")
    peptide.delete([a for a in peptide.topology.atoms() if a.residue.index == 0 and a.name == "HB3"])
    changed, modeller = renamed(peptide)
    names = [a.name for a in next(modeller.topology.residues()).atoms()]
    assert changed == [] and {"HB2", "HB3", "H1", "H2", "H3"} <= set(names) and len(names) == len(set(names))
    assert [s.residueName for s in modeller.getTitrationSites()] == ["NASP"]
    # the names that are not the template's are changed, and no other: the amine protons as
    # Modeller.addHydrogens names them (H, H2, H3)
    peptide = _terminal_peptide("ASP", "N")
    peptide.addHydrogens(platform=REFERENCE)
    assert {"H", "H2", "H3"} <= {a.name for a in next(peptide.topology.residues()).atoms()}
    changed, modeller = renamed(peptide)
    assert changed == [((0, "H"), (0, "H1"))]
    # names of the template's that stand on other atoms than the template has them are not kept: the
    # residue is named as the force field lays its template on it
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


def test_a_name_of_the_template_is_kept_where_it_stands_on_the_templates_atom(tmp_path):
    # ... which takes the atom's element and its bond to another residue beside the bonds inside:
    # a name on an atom of another element, or on the atom that is not the one bonded outward, is
    # no way to lay the template on the residue, and the atoms are named as the force field matched
    # them.
    (tmp_path / "toy.xml").write_text(TOY_TEMPLATES)
    forcefield = app.ForceField(str(tmp_path / "toy.xml"))
    elements = {"C": app.element.carbon, "H": app.element.hydrogen, "F": app.element.fluorine}

    def names(residue, atoms, bonds, outward=None):
        """The names given to a residue of ``atoms`` ((name, element), ...) with ``bonds`` between
        them by index, the atom ``outward`` bonded to a second residue of one carbon."""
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

    # the names of the template on its atoms, in another order than the template has them: kept
    assert names("HCF", (("F1", "F"), ("C1", "C"), ("H1", "H")), ((1, 0), (1, 2))) == ["F1", "C1", "H1"]
    # a name that is not the template's takes the one that is left
    assert names("HCF", (("F1", "F"), ("C1", "C"), ("HX", "H")), ((1, 0), (1, 2))) == ["F1", "C1", "H1"]
    # the names of the hydrogen and the fluorine exchanged: the bonds between the names are the
    # template's, the elements are not
    assert names("HCF", (("H1", "F"), ("C1", "C"), ("F1", "H")), ((1, 0), (1, 2))) == ["F1", "C1", "H1"]
    # two carbons, the one named C2 bonded outward where the template has C1
    assert names("CC", (("C1", "C"), ("C2", "C")), ((0, 1),), outward=0) == ["C1", "C2"]
    assert names("CC", (("C1", "C"), ("C2", "C")), ((0, 1),), outward=1) == ["C2", "C1"]
    # a name twice is nobody's: both atoms are named anew
    assert names("CC", (("C1", "C"), ("C1", "C")), ((0, 1),), outward=1) == ["C2", "C1"]

    # Two carbons again: two hydrogens on the first, a hydrogen and two fluorines on the second,
    # the second carbon's hydrogen standing between the first one's. Which of two atoms that are
    # alike the force field lays on which name is its own affair, so it is asked first, with names
    # that are none of the template's.
    bonds = ((0, 1), (0, 2), (1, 3), (0, 4), (1, 5), (1, 6))

    def ethane(*others):
        return names("ETF", (("C1", "C"), ("C2", "C")) + tuple(zip(others, "HHHFF")), bonds)
    match = ethane("X1", "X2", "X3", "X4", "X5")
    assert match[:2] == ["C1", "C2"] and match[3] == "H3"
    assert {match[2], match[4]} == {"H1", "H2"} and {match[5], match[6]} == {"F1", "F2"}
    # A hydrogen of the first carbon under the name that the match has for the other one keeps it.
    # Of the atoms without a name of the template's, the one that the match has a free name for
    # takes that one (the second carbon's hydrogen, H3) before the others take what is left: in
    # the order of the atoms it would get the first carbon's, which is no way to lay the template.
    assert ethane(match[4], "X2", "X3", "X4", "X5") == ["C1", "C2", match[4], "H3", match[2], match[5], match[6]]
    # A name twice is nobody's, and the atoms that hold it are named anew; the others keep theirs
    # (the fluorines, named the other way round than the match has them).
    assert ethane("H1", "H3", "H1", match[6], match[5]) == ["C1", "C2", match[2], "H3", match[4], match[6], match[5]]

    # Three hydrogens that are alike, of which the last came with the name that the match has for the first: the second
    # takes the name of the match, which is free, and the first the one that is left.
    def methyl(*others):
        return names("MTL", (("C1", "C"),) + tuple(zip(others, "HHH")), ((0, 1), (0, 2), (0, 3)), outward=0)
    match = methyl("X1", "X2", "X3")
    assert methyl("X1", "X2", match[1]) == ["C1", match[3], match[2], match[1]]

    # Two atoms without a name of the template's, a fluorine in front of a hydrogen, where the
    # names that are left for them come in the other order: each takes the name of its own element,
    # and the atoms that came with a name of the template's keep it. (In the order of the names the
    # fluorine would get a hydrogen's, which is no way to lay the template, and the match would
    # name two atoms anew that had their names.)
    mixed_bonds = ((0, 1), (1, 2), (0, 3), (1, 4), (0, 5), (1, 6))      # C1, C2, F, H, H, H, F

    def mixed(*others):
        return names("ETF", (("C1", "C"), ("C2", "C")) + tuple(zip(others, "FHHHF")), mixed_bonds)
    match = mixed("X1", "X2", "X3", "X4", "X5")
    assert match[:2] == ["C1", "C2"] and match[4] == "H3"
    assert {match[3], match[5]} == {"H1", "H2"} and {match[2], match[6]} == {"F1", "F2"}
    assert mixed("FX", match[5], "H3", "HX", match[2]) == ["C1", "C2", match[6], match[5], "H3", match[3], match[2]]

    # Two hydrogens without a name, the second carbon's in front of the first one's, and the two
    # names that are left in the other order: each takes the name that the template has on its own
    # carbon, and the two hydrogens that came with names keep them. (Each carbon has two, named by
    # the match the other way round than they came.)
    pairs = ((0, 1), (1, 2), (0, 3), (0, 4), (1, 5))                    # C1, C2, H of C2, H, H of C1, H of C2

    def two_carbons(*others):
        return names("ETH", (("C1", "C"), ("C2", "C")) + tuple(zip(others, "HHHH")), pairs, outward=0)
    match = two_carbons("X1", "X2", "X3", "X4")
    assert match[:2] == ["C1", "C2"]
    assert {match[3], match[4]} == {"H1", "H2"} and {match[2], match[5]} == {"H3", "H4"}
    # the first carbon's named hydrogen stands in front of the second one's, so its other name is
    # the first that is left
    assert two_carbons("HX", "HY", match[3], match[2]) == ["C1", "C2", match[5], match[4], match[3], match[2]]

    # One carbon with two hydrogens and two fluorines: a fluorine and then a hydrogen without a name
    # of the template's, whose names by the match are held by the two atoms that came with names.
    # Both names that are left stand on the one carbon, the hydrogen's first: each atom takes the
    # name of its own element, where its neighbors alone would give the fluorine the hydrogen's.
    def one_carbon(*others):
        return names("DFM", (("C1", "C"),) + tuple(zip(others, "FHHF")), ((0, 1), (0, 2), (0, 3), (0, 4)))
    match = one_carbon("X1", "X2", "X3", "X4")
    assert match[0] == "C1" and {match[1], match[4]} == {"F1", "F2"} and {match[2], match[3]} == {"H1", "H2"}
    assert one_carbon("FX", "HX", match[2], match[1]) == ["C1", match[4], match[3], match[2], match[1]]


@pytest.mark.parametrize("name, constph", [("ASP", "AS4"), ("GLU", "GL4"), ("HIS", "HIP")])
def test_the_last_residue_of_a_chain_named_for_constant_ph_takes_its_plain_name_as_the_first_does(ff, name, constph):
    # the C-terminal residue of a file of tleap's, under the name its side chain would titrate by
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


def test_a_relaxation_that_cannot_be_run_is_skipped_with_a_warning(ff, monkeypatch):
    # The hydrogens are placed by then. A minimization that fails costs their relaxation, and not
    # the preparation: the structure is the one Modeller.addHydrogens left, and a warning says so.
    def fails(*arguments, **keywords):
        raise mm.OpenMMException("no context on this platform")

    monkeypatch.setattr(modeller_module, "_relaxHydrogens", fails)
    bare = app.Modeller(*_structure(_capped("LYS")))
    bare.delete([a for a in bare.topology.atoms() if a.name.startswith("HZ")])
    modeller = CpHModeller(bare.topology, bare.positions)
    with pytest.warns(UserWarning, match=r"Hydrogen relaxation was skipped \(OpenMMException: no context on this "
                                         r"platform\); using Modeller's placement unchanged\.") as caught:
        modeller.addTitratableHydrogens(ff, platform=REFERENCE)
    assert len(caught) == 1
    sites = modeller.getTitrationSites()
    assert [s.residueName for s in sites] == ["LYS"] and _fit(modeller, sites)
    # ... and nothing is said where nothing was added: there is nothing to relax
    monkeypatch.setattr(modeller_module, "_relaxHydrogens", fails)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CpHModeller(modeller.topology, modeller.positions).addTitratableHydrogens(ff, platform=REFERENCE)


def test_water_that_came_with_the_structure_needs_the_sites_of_its_water_model():
    # A crystal water is an oxygen. Under a water model with a virtual site, Modeller.addHydrogens
    # stops at it, in OpenMM's words; the description says what to do, and both ways work.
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


def test_a_simulation_refuses_the_sites_of_the_structure_as_it_was(amber10):
    # the sites are taken, and then a molecule before the prepared residue is taken out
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

    simulation(early)                                                    # the structure they were taken of
    modeller.delete(list(modeller.topology.chains())[:1])
    with pytest.raises(ValueError, match=r"The titration site AS4 is of the residue with index 4, and the topology "
                                         r"has 3 residues\. .*take the sites after the last change to the structure "
                                         r"\(modeller\.getTitrationSites\(\)\)"):
        simulation(early)
    now = modeller.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in now] == [(1, "AS4")]
    assert simulation(now).topology is modeller.topology
    # hydrogens that come in before the residue move its atoms and leave its index
    bare = app.Modeller(*_structure(_capped("TYR")))
    bare.delete([a for a in bare.topology.atoms() if a.name == "HH"])
    structure = _side_by_side(bare, amber_input("AS4"))
    modeller = CpHModeller(structure.topology, structure.positions)
    modeller._addTitratableHydrogens(amber10, [4], addHydrogens=False)
    early = modeller.getTitrationSites()
    modeller.addHydrogens(amber10, platform=REFERENCE)
    with pytest.raises(ValueError, match=r"The titration site AS4 of the residue with index 4 does not fit the "
                                         r"topology: its atom '\w+' has the index \d+, and that residue of the "
                                         r"topology \(AS4 2\) holds that atom at index \d+\. "):
        simulation(early)
    assert simulation(modeller.getTitrationSites()).topology is modeller.topology
    # a residue that only looks like the site's: the same tyrosine at the end of its chain, which
    # after the first molecule is gone has the atoms of the site's at their indices, and one more.
    # A System takes the C-terminal template for it, and the second oxygen would keep that
    # template's charge beside the charges of a tyrosine inside a chain
    structure = _side_by_side(_capped("TYR"), _terminal_peptide("TYR", "C"))
    modeller = CpHModeller(structure.topology, structure.positions)
    with pytest.warns(UserWarning, match="are left out"):
        modeller.addTitratableHydrogens(amber10, residues=["TYR"], platform=REFERENCE)
    early = modeller.getTitrationSites()
    assert [(s.residueIndex, s.residueName) for s in early] == [(1, "TYR")]
    simulation(early)
    modeller.delete(list(modeller.topology.chains())[:1])
    assert modeller.getTitrationSites() == []
    with pytest.raises(ValueError, match=r"The titration site TYR of the residue with index 1 does not fit the "
                                         r"topology: that residue of the topology \(TYR 2\) holds the atoms "
                                         r"\['OXT'\], which the states of the site do not name"):
        simulation(early)

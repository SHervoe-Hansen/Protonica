"""
Test protonation states that change more than their charges.

This covers the atom types and bonded terms of each state in protonica.titration_data and their
derivation by CpHForceField from the <Protons> blocks of a force field. It also covers
protonica.stateterms, which switches the terms that differ between states with the lambda globals
and makes the other terms of the System agree with the states.

Amber ff19SB is the worked example. The file ff19SB-constph.xml is OpenMM's ff19SB with Protonica's
protonation states added, in the same way as amber10-constph.xml contains them. It covers histidine,
lysine, cysteine, tyrosine and the four-placement carboxylates AS4 and GL4. ff19SB has no
deprotonated tyrosine, so the file adds a fitted tyrosinate on the ff19SB tyrosine types, and only
the charges switch. The template types of AS4 and GL4 match neither of their forms. The states carry
constant-pH charges, where the main chain and CB are frozen at one charge set per residue type.

The tests check the following:

- ff19SB-constph.xml is OpenMM's ff19SB, element for element, apart from the protonation states and
  the two terms of the four-placement carboxylates. It builds the same System for every standard
  residue.
- In every state of a residue, the main chain and CB carry the same constant-pH charges. These
  include every atom with a scaled 1-4 partner in a neighboring residue. Every form has the net
  charge of its template. The titratable templates keep the charges of ff19SB, and Protonica rebases
  the atoms of a titrated residue from these.
- The shipped force field has no state-dependent terms, and its systems are not changed.
- The ff19SB states are derived from the templates: types, dummies, net charges and the terms that
  differ. The carboxylate placements are the acid template with its proton on each oxygen.
- Every vertex of a site reproduces the plain ff19SB energy of the template of that state, with the
  constant-pH charges of the state, at the same coordinates. The bonded terms of the dummy protons
  are added to it. They are read independently from the plain template of a state in which each
  dummy is real. For the carboxylates, the terms of the four-placement representation are added as
  the shipped force field builds them. This is checked in vacuum and in water under PME with
  constrained hydrogens, under every constraint mode that a residue accepts, and for two neighboring
  titratable residues in every combination.
- The reconcile step changes only what the typing of the template got wrong, which is the proton
  torsions of the carboxylates. It changes nothing for residues whose template is one of their
  forms. Each of its branches restores a System in which state-independent terms were set wrongly,
  dropped or added.
- The CMAP blend reproduces the CMAPTorsionForce of OpenMM.
- The energy is continuous along a switch and the forces are its gradient. The work of an
  instantaneous switch is the energy jump, and a symmetric switch is an involution.
- The bookkeeping stays consistent through accepted moves, rejected moves and moves stopped by the
  pre-screen.
- The hybrid engine refuses such states before the System is changed. States that are not from a
  bundled force field, or for which no table is bundled, need their own reference energies.
- A force field whose states keep their atom types stays a charge-only definition. States in a
  separate file, loaded after OpenMM's ff19SB, are the same states as in ff19SB-constph.xml.
"""
import dataclasses
import itertools
import math
import os
import random
import weakref

import numpy as np
import pytest
import openmm as mm
from openmm import app
from openmm import unit as u

from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.modeller import CpHModeller
from protonica.moves import Proposal, MoveSet
from protonica.ncmc import leapfrogReversedVelocities, NCMCEngine
from protonica.offsets import ProtonationLambdas
from protonica.nonbondedexceptions import bindNonbondedExceptions
from protonica.referenceenergies import ReferenceEnergies
from protonica.stateterms import attachStateDependentTerms
from protonica.tests._one_water import addOneWater, underALatticeSum
from protonica.tests._site_changes import changeStates
from protonica.titration_data import TitrationSite, hasStateDependentTerms, stateDependentTerms

REFERENCE = mm.Platform.getPlatformByName("Reference")
FF19SB = "amber19/protein.ff19SB.xml"
FF19SB_CONSTPH = os.path.join(str(DATA_DIR), "ff19SB-constph.xml")
CONSTPH_XML = os.path.join(str(DATA_DIR), "amber10-constph.xml")
KINDS = ["HIP", "LYS", "CYS", "TYR", "AS4", "GL4"]
#: residue kinds whose states change atom types, so their bonded terms are derived for each state
DERIVED_KINDS = [k for k in KINDS if k != "TYR"]
PDB_OF = {"HIP": "HIS", "LYS": "LYS", "CYS": "CYS", "TYR": "TYR", "AS4": "ASP", "GL4": "GLU"}
#: Residues for which every state is one residue template. Each entry lists (template, protons) for
#: each state and then the dummies. TYM is the ff19SB tyrosine without HH and with the deprotonated
#: charges, and it is registered by _ff19sb_plain.
TEMPLATES = {"HIP": [("HIP", 2), ("HID", 1), ("HIE", 1)], "LYS": [("LYS", 3), ("LYN", 2)], "CYS": [("CYS", 1), ("CYM", 0)],
             "TYR": [("TYR", 1), ("TYM", 0)]}
DUMMIES = {"HIP": [(), ("HE2",), ("HD1",)], "LYS": [(), ("HZ1",)], "CYS": [(), ("HG",)], "TYR": [(), ("HH",)]}
#: The four-placement carboxylates. Each entry has the carboxylate and acid templates, the hydroxyl
#: oxygen and proton of the acid, and the placements (oxygen, proton) of states 1-4 in the shipped
#: order.
CARBOXYLATES = {
    "AS4": ("ASP", "ASH", "OD2", "HD2", [("OD2", "HD21"), ("OD2", "HD22"), ("OD1", "HD11"), ("OD1", "HD12")]),
    "GL4": ("GLU", "GLH", "OE2", "HE2", [("OE2", "HE21"), ("OE2", "HE22"), ("OE1", "HE11"), ("OE1", "HE12")]),
}
PROTON_COUNTS = {"HIP": [2, 1, 1], "LYS": [3, 2], "CYS": [1, 0], "TYR": [1, 0], "AS4": [0, 1, 1, 1, 1],
                 "GL4": [0, 1, 1, 1, 1]}
#: The main chain. Together with CB it contains every atom that has a scaled 1-4 partner in a
#: neighboring residue.
MAIN_CHAIN = ("N", "H", "CA", "HA", "C", "O")
#: net charge of every form
NET_CHARGE = {"HIP": 1, "HID": 0, "HIE": 0, "LYS": 1, "LYN": 0, "CYS": 0, "CYM": -1, "TYR": 0, "TYM": -1,
              "ASP": -1, "ASH": 0, "GLU": -1, "GLH": 0}
#: Number of bonds, angles and torsions that switch with the state, and whether the CMAP differs.
#: These are properties of ff19SB.
EXPECTED_COUNTS = {"HIP": (5, 2, 14, False), "LYS": (0, 0, 0, False), "CYS": (0, 0, 2, True),
                   "AS4": (2, 3, 10, True), "GL4": (2, 3, 9, True)}
SYSTEM_KWARGS = dict(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False, removeCMMotion=False)
CARBOXYL_PAIRS = {"AS4": [("HD11", "OD1", "HD12"), ("HD21", "OD2", "HD22")],
                  "GL4": [("HE11", "OE1", "HE12"), ("HE21", "OE2", "HE22")]}


#: The constant-pH tyrosinate of Amber, without HH. It is the deprotonated tyrosine of the shipped
#: force field.
_AMBER_TYROSINATE = {a.name: a.nonbondedParams.charge for a in CpHForceField(CONSTPH_XML).getResidueStates("TYR")[1].atoms
                     if a.name != "HH"}


def _native_switching_overlay(path):
    """
    Write the states of ff19SB-constph.xml to ``path``, with the ff19SB charges of every form.

    The charges include the main chain. The tyrosinate gets the constant-pH charges of Amber. The
    file is meant to be loaded after OpenMM's ff19SB. It gives a force field whose backbone charges
    switch with the state. Two neighboring titratable residues then share scaled 1-4 pairs whose
    charge product depends on both states, and the cross-site Coulomb force computes these pairs.
    ff19SB-constph.xml freezes all of these charges.
    """
    import xml.etree.ElementTree as ET
    native = app.ForceField(FF19SB)
    constph = ET.parse(FF19SB_CONSTPH).getroot()
    overlay = ET.Element("ForceField")
    residues = ET.SubElement(overlay, "Residues")
    for residue in constph.find("Residues"):
        protons = residue.find("Protons")
        if protons is None or residue.get("name") not in KINDS:
            continue                                      # the termini are not needed here
        kind = residue.get("name")
        for s, state in enumerate(protons.findall("State")):
            template, dummies, renames = _plain_form(kind, s)
            own = (_AMBER_TYROSINATE if template == "TYM" else
                   {a.name: float(a.parameters["charge"]) for a in native._templates[template].atoms})
            for atom in state.findall("Atom"):
                name = atom.get("name")
                atom.set("charge", "0.0" if name in dummies else repr(own[renames.get(name, name)]))
        state0 = {a.get("name"): a.get("charge") for a in protons.find("State").findall("Atom")}
        for atom in residue.findall("Atom"):
            atom.set("charge", state0[atom.get("name")])
        if kind not in CARBOXYLATES:
            residue.set("override", "1")
        residues.append(residue)
    angles = ET.SubElement(overlay, "HarmonicAngleForce")
    angles.extend(a for a in constph.find("HarmonicAngleForce")
                  if (a.get("class1"), a.get("class2"), a.get("class3")) == ("protein-HO", "protein-OH", "protein-HO"))
    overlay.append(constph.findall("PeriodicTorsionForce")[1])
    ET.ElementTree(overlay).write(path)


def _constant_ph_charges():
    """
    Return the charges that ff19SB-constph.xml gives each form.

    They are keyed by the name of the plain template and by the atom names of that template. Every
    state of every kind is a plain template, and TYM is the deprotonated tyrosine. The four
    carboxylate placements all use the acid template, so their charges must agree.
    """
    constph = CpHForceField(FF19SB_CONSTPH)
    charges = {}
    for kind in KINDS:
        for s, state in enumerate(constph.getResidueStates(kind)):
            template, dummies, renames = _plain_form(kind, s)
            these = {renames.get(a.name, a.name): a.nonbondedParams.charge for a in state.atoms if a.name not in dummies}
            assert charges.setdefault(template, these) == these, template
    return charges


def _ff19sb_plain(*extra_files, native=False):
    """
    Return plain ff19SB (and ``extra_files``) with constant-pH charges on the titratable forms.

    The charges are those of ff19SB-constph.xml. TYM, the deprotonated tyrosine that
    ff19SB-constph.xml defines, is built here as an ordinary residue template. It is the ff19SB
    tyrosine without HH, with its types and bonds. Every vertex of a site is then the plain template
    of its state, with the same types and charges. With ``native``, the templates keep the charges
    of ff19SB and TYM carries the constant-pH tyrosinate of Amber. These are the forms of the
    native-switching states of :func:`_native_switching_overlay`.
    """
    forcefield = app.ForceField(FF19SB, *extra_files)
    charges = {"TYM": _AMBER_TYROSINATE} if native else _constant_ph_charges()
    tyrosine = forcefield._templates["TYR"]
    kept = [a for a in tyrosine.atoms if a.name != "HH"]
    index = {a.name: i for i, a in enumerate(kept)}
    template = app.ForceField._TemplateData("TYM")
    for atom in kept:
        template.addAtom(app.ForceField._TemplateAtomData(atom.name, atom.type, atom.element,
                                                          {"charge": charges["TYM"][atom.name]}))
    for i, j in tyrosine.bonds:
        a, b = tyrosine.atoms[i].name, tyrosine.atoms[j].name
        if "HH" not in (a, b):
            template.addBond(index[a], index[b])
    for i in tyrosine.externalBonds:
        template.addExternalBond(index[tyrosine.atoms[i].name])
    forcefield.registerResidueTemplate(template)
    for name, these in charges.items():
        if name != "TYM":
            atoms = forcefield._templates[name].atoms
            assert sorted(a.name for a in atoms) == sorted(these), name
            for atom in atoms:
                atom.parameters["charge"] = these[atom.name]
    return forcefield


@pytest.fixture(scope="module")
def ff():
    return CpHForceField(FF19SB_CONSTPH)


@pytest.fixture(scope="module")
def plain():
    return _ff19sb_plain()


@pytest.fixture(scope="module")
def schemes(tmp_path_factory, ff, plain):
    """Return the constant-pH force field and its plain forms for each charge scheme.

    The frozen scheme is the one that ff19SB-constph.xml ships. In the native-switching scheme, the
    backbone charges change with the state."""
    path = tmp_path_factory.mktemp("native") / "ff19SB_native_states.xml"
    _native_switching_overlay(path)
    return {"frozen": (ff, plain), "native": (CpHForceField(FF19SB, str(path)), _ff19sb_plain(native=True))}


def _gref(kind):
    return ReferenceEnergies({kind: 0.0})


def _plain_form(kind, state):
    """
    Return the plain ff19SB residue that a site of ``kind`` corresponds to in ``state``.

    This is its template, the protons that are dummies in that state, and the atom renames that
    change the names in the topology to those of the template. The acid template has its proton on
    OD2/OE2, so a placement on the other oxygen swaps the roles of the two oxygens.
    """
    if kind in TEMPLATES:
        return TEMPLATES[kind][state][0], set(DUMMIES[kind][state]), {}
    base, acid, acid_oxygen, acid_proton, placements = CARBOXYLATES[kind]
    protons = [h for _, h in placements]
    if state == 0:
        return base, set(protons), {}
    oxygen, proton = placements[state - 1]
    renames = {proton: acid_proton}
    if oxygen != acid_oxygen:
        renames.update({oxygen: acid_oxygen, acid_oxygen: oxygen})
    return acid, set(protons) - {proton}, renames


def _build(ff, kind, source=None, indices=(1,), addHydrogens=True, **kwargs):
    """Build a shipped PDB, or a given structure, with the modeller.

    Return the topology, positions, system and the sites in the order of ``indices``."""
    if source is None:
        source = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", f"ACE-{PDB_OF[kind]}-NME.pdb"))
    modeller = CpHModeller(source.topology, source.positions)
    modeller._addTitratableHydrogens(ff, list(indices), addHydrogens=addHydrogens,
                                     fixOrientation=kind in CARBOXYLATES, relax=False)
    # the modeller returns the sites in the order of the residues
    sites = sorted(modeller.getTitrationSites(), key=lambda site: list(indices).index(site.residueIndex))
    topology, positions = modeller.topology, modeller.positions
    system = ff.createSystem(topology, **(kwargs or SYSTEM_KWARGS))
    return topology, positions, system, sites


def _energy(system, positions, groups=None):
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    ctx.setPositions(positions)
    kwargs = {} if groups is None else {"groups": groups}
    e = ctx.getState(getEnergy=True, **kwargs).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    del ctx
    return e


def _bound_context(system, topology, sites):
    """Return the Context as CpHSimulation builds it: terms attached, exceptions bound, offsets
    registered."""
    replaced = attachStateDependentTerms(system, topology, sites)
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    bindNonbondedExceptions(nb, topology, sites, moved=replaced.movedExceptions())
    lambdas = ProtonationLambdas(sites)
    lambdas.register(nb)
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    lambdas.setStateVector(ctx, [s.currentState for s in sites])
    return ctx, lambdas, replaced


def _plain_system(plain, topology, positions, forms, **kwargs):
    """
    Return the plain ff19SB system in which each residue of ``forms`` is the given template.

    ``forms`` is ``{residue index: (template, dummies, renames)}``. The dummies are deleted, the
    residue is renamed, and atoms are renamed where the names of the template differ.
    """
    modeller = app.Modeller(topology, positions)
    residues = list(modeller.topology.residues())
    modeller.delete([a for i, (_, dummies, _) in forms.items() for a in residues[i].atoms() if a.name in dummies])
    residues = list(modeller.topology.residues())
    for i, (template, _, renames) in forms.items():
        residues[i].name = template
        for atom in residues[i].atoms():
            atom.name = renames.get(atom.name, atom.name)
    system = plain.createSystem(modeller.topology, **(kwargs or SYSTEM_KWARGS))
    return system, modeller.positions, modeller.topology


def _real_state(kind, proton):
    """Return the first state of ``kind`` in which ``proton`` is real."""
    return next(s for s in range(len(PROTON_COUNTS[kind])) if proton not in _plain_form(kind, s)[1])


#: Cached for each topology. An entry is dropped with its topology, so a later topology at the same
#: address never sees it.
_DUMMY_TERMS = weakref.WeakKeyDictionary()


def _dummy_terms(plain, topology, positions, kinds, residueIndex, proton, **kwargs):
    """
    Return the bonded terms of ``proton`` in the plain ff19SB residue of a state in which it is
    real.

    The first such state is used. The terms are (kind, atom indices of ``topology``, parameters). A
    dummy must carry these terms in every state. They are read from the force field and not from the
    derivation under test. ``kinds`` maps every titratable residue of the topology to its kind. The
    other titratable residues are put in their state 0.
    """
    cache = _DUMMY_TERMS.setdefault(topology, {})
    key = (residueIndex, proton, repr(sorted(kwargs.items())))
    if key in cache and cache[key][0] is plain:
        return cache[key][1]
    forms = {i: _plain_form(kind, 0) for i, kind in kinds.items()}
    forms[residueIndex] = _plain_form(kinds[residueIndex], _real_state(kinds[residueIndex], proton))
    system, _, plain_topology = _plain_system(plain, topology, positions, forms, **kwargs)
    index_of = {(r.index, a.name): a.index for r in topology.residues() for a in r.atoms()}
    to_topology = {}
    for residue in plain_topology.residues():
        inverse = {new: old for old, new in forms[residue.index][2].items()} if residue.index in forms else {}
        for atom in residue.atoms():
            to_topology[atom.index] = index_of[(residue.index, inverse.get(atom.name, atom.name))]
    target = next(a.index for a in list(plain_topology.residues())[residueIndex].atoms()
                  if a.name == forms[residueIndex][2].get(proton, proton))
    def plain_numbers(params):
        return tuple(v._value if isinstance(v, u.Quantity) else v for v in params)

    terms = []
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for b in range(force.getNumBonds()):
                p1, p2, *params = force.getBondParameters(b)
                if target in (p1, p2):
                    terms.append(("bond", (to_topology[p1], to_topology[p2]), plain_numbers(params)))
        elif isinstance(force, mm.HarmonicAngleForce):
            for a in range(force.getNumAngles()):
                p1, p2, p3, *params = force.getAngleParameters(a)
                if target in (p1, p2, p3):
                    terms.append(("angle", tuple(to_topology[p] for p in (p1, p2, p3)), plain_numbers(params)))
        elif isinstance(force, mm.PeriodicTorsionForce):
            for t in range(force.getNumTorsions()):
                p1, p2, p3, p4, *params = force.getTorsionParameters(t)
                if target in (p1, p2, p3, p4):
                    terms.append(("torsion", tuple(to_topology[p] for p in (p1, p2, p3, p4)), plain_numbers(params)))
    cache[key] = (plain, terms)
    return terms


_REPRESENTATION = weakref.WeakKeyDictionary()


def _representation_terms(topology, residueIndex):
    """
    Return the terms of the four-placement representation of a carboxylate.

    These terms couple two of its titratable protons. They are the H-O-H angle and the improper on
    each oxygen. They are returned as the shipped amber10-constph force field builds them for the
    chain that contains the residue, with the atom indices of the topology. ff19SB-constph.xml must
    reproduce them. No state carries these terms, because one of the two protons is a dummy in every
    state.
    """
    cache = _REPRESENTATION.setdefault(topology, {})
    if residueIndex in cache:
        return cache[residueIndex]
    residue = list(topology.residues())[residueIndex]
    chain = app.Topology()
    new_chain = chain.addChain()
    new_atom = {}
    for r in residue.chain.residues():
        new_residue = chain.addResidue(r.name, new_chain)
        for atom in r.atoms():
            new_atom[atom.index] = chain.addAtom(atom.name, atom.element, new_residue)
    for a, b in topology.bonds():
        if a.index in new_atom and b.index in new_atom:
            chain.addBond(new_atom[a.index], new_atom[b.index])
    old_index = {atom.index: old for old, atom in new_atom.items()}
    protons = {a.index for a in residue.atoms() for pair in CARBOXYL_PAIRS[residue.name] if a.name in pair[::2]}
    system = app.ForceField(CONSTPH_XML).createSystem(chain, **SYSTEM_KWARGS)
    terms = []
    for force in system.getForces():
        if isinstance(force, mm.HarmonicAngleForce):
            for a in range(force.getNumAngles()):
                p1, p2, p3, theta, k = force.getAngleParameters(a)
                atoms = tuple(old_index[p] for p in (p1, p2, p3))
                if len(set(atoms) & protons) >= 2:
                    terms.append(("angle", atoms, (theta._value, k._value)))
        elif isinstance(force, mm.PeriodicTorsionForce):
            for t in range(force.getNumTorsions()):
                p1, p2, p3, p4, n, phase, k = force.getTorsionParameters(t)
                atoms = tuple(old_index[p] for p in (p1, p2, p3, p4))
                if len(set(atoms) & protons) >= 2:
                    terms.append(("torsion", atoms, (n, phase._value, k._value)))
    cache[residueIndex] = terms
    return terms


def _dummy_energy(plain, topology, positions, states, **kwargs):
    """
    Return the energy that the dummy protons add to a vertex.

    This is the sum of the bonded terms of each dummy, taken from the plain template of a state in
    which it is real (:func:`_dummy_terms`). For a carboxylate, the terms of the four-placement
    representation are added as the shipped force field builds them (:func:`_representation_terms`).
    ``states`` lists (residue index, kind, state) for every titratable residue.
    """
    kinds = {residueIndex: kind for residueIndex, kind, _ in states}
    sub = mm.System()
    for _ in range(topology.getNumAtoms()):
        sub.addParticle(1.0)
    bonds, angles, torsions = mm.HarmonicBondForce(), mm.HarmonicAngleForce(), mm.PeriodicTorsionForce()
    for force in (bonds, angles, torsions):
        sub.addForce(force)
    seen = set()
    for residueIndex, kind, state in states:
        for proton in sorted(_plain_form(kind, state)[1]):
            for term in _dummy_terms(plain, topology, positions, kinds, residueIndex, proton, **kwargs):
                if term in seen:
                    continue
                seen.add(term)
                kind_, atoms, params = term
                {"bond": bonds.addBond, "angle": angles.addAngle, "torsion": torsions.addTorsion}[kind_](*atoms, *params)
        if kind in CARBOXYL_PAIRS:
            for kind_, atoms, params in _representation_terms(topology, residueIndex):
                if kind_ == "angle":
                    angles.addAngle(*atoms, *params)
                elif kind_ == "torsion":
                    torsions.addTorsion(*atoms, *params)
    return _energy(sub, positions)


def _displaced(positions, seed=11, scale=0.01):
    """Return the positions with Gaussian noise (nm) added to every atom, as a Quantity."""
    x = np.array(u.Quantity(positions).value_in_unit(u.nanometer))
    return (x + np.random.RandomState(seed).normal(scale=scale, size=x.shape)) * u.nanometer


def _vertex_matches(ctx, lambdas, system, plain, topology, positions, states, tolerance=1e-6, **kwargs):
    """
    Assert that the bound context equals the plain templates plus what the dummies add.

    ``[(residue index, kind, state)]`` gives the states in site order. See :func:`_dummy_energy` for
    the contribution of the dummies. The comparison is made at the given positions and at a
    displaced copy of them. The modeller puts hydrogens at ideal positions, where some torsions of a
    dummy are at their minimum. There, a wrong force constant would not show. The context is left at
    ``positions``.
    """
    forms = {}
    for siteIndex, (residueIndex, kind, state) in enumerate(states):
        lambdas.setState(ctx, siteIndex, state)
        forms[residueIndex] = _plain_form(kind, state)
    for x in (positions, _displaced(positions)):
        ctx.setPositions(x)
        e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        plain_system, plain_positions, _ = _plain_system(plain, topology, x, forms, **kwargs)
        e_plain = _energy(plain_system, plain_positions)
        e_dummy = _dummy_energy(plain, topology, x, states, **kwargs)
        assert e_alch == pytest.approx(e_plain + e_dummy, abs=tolerance), (states, e_alch, e_plain, e_dummy)
    ctx.setPositions(positions)


def _simulation(ff, kind, **kwargs):
    topology, positions, system, sites = _build(ff, kind)
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=_gref(kind), **kwargs)
    sim.context.setPositions(positions)
    return sim, sites, positions


def test_site_states_are_immutable(ff):
    """The states of the ff19SB cysteine in a simulation contain every kind of record and cannot be
    changed.

    The records are atoms, 1-4 exceptions, bonded terms and a CMAP map."""
    _sim, sites, _positions = _simulation(ff, "CYS")
    kinds, things = set(), list(sites[0].protonationStates)
    for thing in things:                                        # the list grows while the loop runs over it
        if not dataclasses.is_dataclass(thing):
            things += thing if isinstance(thing, tuple) else ()
            assert isinstance(thing, (tuple, str, int, float, type(None))), thing
            continue
        kinds.add(type(thing).__name__)
        hash(thing)
        for field in dataclasses.fields(thing):
            things.append(getattr(thing, field.name))
            with pytest.raises(dataclasses.FrozenInstanceError):
                setattr(thing, field.name, None)
    assert kinds == {"ProtonationState", "Atom", "NonBondedParams", "ExceptionParams", "BondTerm", "AngleTerm", "TorsionTerm", "CMAPTerm"}
    # The states of the site are bound to the simulation. The states of the force field, which every
    # cysteine starts with, must not be affected by this.
    bound, plain = sites[0].protonationStates[0], ff.getResidueStates("CYS")[0]
    assert bound.exceptions and bound.macrostate is not None and all(atom.index is not None for atom in bound.atoms)
    assert plain.exceptions == () and plain.macrostate is None and all(atom.index is None for atom in plain.atoms)
    assert bound.torsions is plain.torsions and bound.cmap is plain.cmap
    assert isinstance(ff.protonationStates["CYS"], tuple)


# ---------------------------------------------------------------------------
# The shipped force field is not changed
# ---------------------------------------------------------------------------

def test_shipped_force_field_has_charge_only_states_and_gets_no_custom_forces():
    constph = CpHForceField(CONSTPH_XML)
    for kind in ("HIP", "LYS", "AS4", "CYS", "TYR", "GL4"):
        states = constph.getResidueStates(kind)
        assert not constph.statesChangeAtomTypes(kind)
        assert all(not s.bonds and not s.angles and not s.torsions and s.cmap is None for s in states)
        assert not hasStateDependentTerms([TitrationSite(0, kind, states)])
    pdb = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", "ACE-ASP-NME.pdb"))
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller._addTitratableHydrogens(constph, [1], addHydrogens=True, fixOrientation=True, relax=False)
    sites = modeller.getTitrationSites()
    topology, positions = modeller.topology, modeller.positions
    system = constph.createSystem(topology, **SYSTEM_KWARGS)
    n_forces = system.getNumForces()
    replaced = attachStateDependentTerms(system, topology, sites)
    assert replaced.isEmpty() and system.getNumForces() == n_forces
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                  moveSet=MoveSet(pairProbability=0.0), referenceEnergies=_gref("AS4"))
    assert system.getNumForces() == n_forces


# ---------------------------------------------------------------------------
# States derived from the ff19SB templates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", DERIVED_KINDS)
def test_ff19sb_states_are_derived_from_the_templates(ff, plain, kind):
    states = ff.getResidueStates(kind)
    assert ff.statesChangeAtomTypes(kind)
    assert [s.protonCount for s in states] == PROTON_COUNTS[kind]
    for s, state in enumerate(states):
        template, dummies, renames = _plain_form(kind, s)
        plain_template = plain._templates[template]
        plain_atoms = {a.name: a for a in plain_template.atoms}
        net = sum(a.nonbondedParams.charge for a in state.atoms)
        assert net == pytest.approx(NET_CHARGE[template], abs=1e-6)
        assert {renames.get(a.name, a.name) for a in state.atoms if a.name not in dummies} == set(plain_atoms)
        for atom in state.atoms:
            if atom.name in dummies:
                assert atom.nonbondedParams.charge == 0.0 and atom.nonbondedParams.epsilon == 0.0
                assert atom.name not in plain_atoms
            else:
                plain_atom = plain_atoms[renames.get(atom.name, atom.name)]
                assert atom.atomType == plain_atom.type
                assert atom.nonbondedParams.charge == pytest.approx(float(plain_atom.parameters["charge"]))
        assert state.bonds and state.angles and state.torsions and state.cmap is not None and state.cmap.size == 24
    keys = stateDependentTerms(TitrationSite(0, kind, states))
    n_bonds, n_angles, n_torsions, cmap_differs = EXPECTED_COUNTS[kind]
    assert (len(keys["bonds"]), len(keys["angles"]), len(keys["torsions"]), bool(keys["cmap"])) == \
        (n_bonds, n_angles, n_torsions, cmap_differs)
    # The terms of a dummy are those of a state in which it is real. They must be the same in every
    # state.
    protons = {n for s in range(len(states)) for n in _plain_form(kind, s)[1]}
    for name in protons:
        own = [sorted((tuple(t.atoms), t.length, t.k) for t in s.bonds if name in t.atoms) for s in states]
        assert own[0] and all(o == own[0] for o in own[1:]), (kind, name)
        angles = [sorted((tuple(t.atoms), t.angle, t.k) for t in s.angles if name in t.atoms) for s in states]
        assert angles[0] and all(o == angles[0] for o in angles[1:]), (kind, name)


@pytest.mark.parametrize("kind", ["AS4", "GL4"])
def test_carboxylate_states_put_acid_proton_on_each_oxygen(ff, plain, kind):
    base, acid, acid_oxygen, acid_proton, placements = CARBOXYLATES[kind]
    states = ff.getResidueStates(kind)
    assert len(states) == 5 and states[0].protonCount == 0
    acid_atoms = {a.name: a for a in plain._templates[acid].atoms}
    carbonyl = next(n for n in {o for o, _ in placements} if n != acid_oxygen)
    for s, (oxygen, proton) in enumerate(placements, start=1):
        charge = {a.name: a.nonbondedParams.charge for a in states[s].atoms}
        types = {a.name: a.atomType for a in states[s].atoms}
        other = next(o for o, _ in placements if o != oxygen)
        # the protonated oxygen is the hydroxyl oxygen of the acid, and the other is its carbonyl
        # oxygen
        assert types[oxygen] == acid_atoms[acid_oxygen].type == "protein-OH"
        assert types[other] == acid_atoms[carbonyl].type == "protein-O"
        assert charge[oxygen] == pytest.approx(float(acid_atoms[acid_oxygen].parameters["charge"]))
        assert charge[other] == pytest.approx(float(acid_atoms[carbonyl].parameters["charge"]))
        assert charge[proton] == pytest.approx(float(acid_atoms[acid_proton].parameters["charge"]))
        assert all(charge[h] == 0.0 for _, h in placements if h != proton)
        assert sum(charge.values()) == pytest.approx(0.0, abs=1e-6)
    # The placements come in the same order as the states of the shipped force field. The reference
    # tables and the orientation conventions of the modeller assume this order.
    def real_protons(states_):
        return [[a.name for a in st.atoms if a.name in {h for _, h in placements}
                 and a.nonbondedParams.charge != 0.0] for st in states_]
    shipped = CpHForceField(CONSTPH_XML).getResidueStates(kind)
    assert real_protons(states) == real_protons(shipped) == [[]] + [[h] for _, h in placements]
    # No state carries a term between two placements, because they are never real together. The
    # angle between the two dummies belongs to the representation and is defined in the force field,
    # not in the states.
    protons = {h for _, h in placements}
    for state in states:
        for kind_ in ("bonds", "angles", "torsions"):
            assert not [t for t in getattr(state, kind_) if len(set(t.atoms) & protons) >= 2]
    # The System built from the template must have these terms as the shipped force field does.
    # These are the H-O-H angle and the improper on each oxygen, with the same atoms in the same
    # order and the same constants.
    topology, positions, system, sites = _build(ff, kind)
    attachStateDependentTerms(system, topology, sites)
    index_of = {a.name: a.index for a in list(topology.residues())[1].atoms()}
    proton_indices = {index_of[h] for h in protons}
    found = []
    for force in system.getForces():
        if isinstance(force, mm.HarmonicAngleForce):
            for a in range(force.getNumAngles()):
                p1, p2, p3, theta, k = force.getAngleParameters(a)
                if len({p1, p2, p3} & proton_indices) >= 2:
                    found.append(("angle", (p1, p2, p3), (theta._value, k._value)))
        elif isinstance(force, mm.PeriodicTorsionForce):
            for t in range(force.getNumTorsions()):
                p1, p2, p3, p4, n, phase, k = force.getTorsionParameters(t)
                if len({p1, p2, p3, p4} & proton_indices) >= 2:
                    found.append(("torsion", (p1, p2, p3, p4), (n, phase._value, k._value)))
    expected = _representation_terms(topology, 1)
    assert len(expected) == 4 and sorted(found) == sorted(expected)


def test_tyrosine_deprotonates_on_the_ff19sb_tyrosine_types(ff):
    # ff19SB has no deprotonated tyrosine. ff19SB-constph.xml keeps every ff19SB tyrosine type, so
    # only the charges switch, and it gives the tyrosinate fitted charges beyond CB.
    states = ff.getResidueStates("TYR")
    template = {a.name: a for a in app.ForceField(FF19SB)._templates["TYR"].atoms}
    assert [s.protonCount for s in states] == [1, 0]
    for state in states:
        assert [a.name for a in state.atoms] == list(template)
        assert all(a.atomType == template[a.name].type for a in state.atoms)
    assert sum(a.nonbondedParams.charge for a in states[1].atoms) == pytest.approx(-1.0, abs=1e-9)
    hh = next(a for a in states[1].atoms if a.name == "HH")
    assert hh.nonbondedParams.charge == 0.0 and hh.nonbondedParams.epsilon == 0.0
    lj = [{a.name: (a.nonbondedParams.sigma, a.nonbondedParams.epsilon) for a in s.atoms if a.name != "HH"}
          for s in states]
    assert lj[0] == lj[1]
    assert not ff.statesChangeAtomTypes("TYR") and all(not s.bonds and s.cmap is None for s in states)
    assert not hasStateDependentTerms([TitrationSite(0, "TYR", states)])
    assert {s.source for s in states} == {"ff19SB-constph.xml"}       # the file is bundled, so only its name is recorded and not a path


@pytest.mark.parametrize("kind", KINDS)
def test_main_chain_and_cb_charges_are_state_independent(ff, kind):
    # The main chain and CB carry one charge in every state. No scaled 1-4 pair across the residue
    # boundary therefore changes with the protonation state. Every state also has the net charge of
    # its form, to the micro-electron.
    micro = lambda q: int(round(q * 1_000_000))
    states = ff.getResidueStates(kind)
    shared = [{a.name: micro(a.nonbondedParams.charge) for a in s.atoms if a.name in MAIN_CHAIN + ("CB",)}
              for s in states]
    assert len(shared[0]) == 7 and all(x == shared[0] for x in shared[1:])
    for s, state in enumerate(states):
        assert sum(micro(a.nonbondedParams.charge) for a in state.atoms) == \
            NET_CHARGE[_plain_form(kind, s)[0]] * 1_000_000, s
    # The template keeps the charges of ff19SB, because a residue that is not titrated is a normal
    # ff19SB residue. ff19SB lacks AS4 and GL4, so their templates carry the charges of state 0.
    template = ff._templates[kind]
    if kind in CARBOXYLATES:
        own = {a.name: a.nonbondedParams.charge for a in states[0].atoms}
    else:
        own = {a.name: float(a.parameters["charge"]) for a in app.ForceField(FF19SB)._templates[kind].atoms}
    assert all(float(a.parameters["charge"]) == own[a.name] for a in template.atoms)


def test_ff19sb_states_need_own_reference_energies(ff):
    # The bundled reference energies for TIP3P water were calibrated with the amber10 force field.
    # No TIP3P table is bundled for ff19SB, and the one of amber10 must not be used in its place.
    topology, positions, system, sites = _build(ff, "TYR")
    addOneWater(topology, system, positions)                   # so that the error is not about missing water
    assert not hasStateDependentTerms(sites)
    n_forces = system.getNumForces()
    with pytest.raises(ValueError, match=r"none is bundled for the force field ff19sb, the water tip3p and the model charge_accumulation of its "
                                         r"engine \(its name would be ff19sb_tip3p/charge_accumulation\.json\)\. The bundled tables are "
                                         r"amber10_tip3p/charge_accumulation\.json"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                      moveSet=MoveSet(pairProbability=0.0))
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    assert nb.getNumGlobalParameters() == 0 and system.getNumForces() == n_forces     # the simulation is refused before anything is changed
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                  moveSet=MoveSet(pairProbability=0.0), referenceEnergies=_gref("TYR"))
    # the tyrosine of the shipped force field finds the shipped reference energies
    found = _shipped_tyrosine_simulation(CONSTPH_XML).getReferenceEnergies()
    assert found == ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json")


def _shipped_tyrosine_simulation(xmlFile, **kwargs):
    """Return a simulation of the tyrosine in the shipped PDB, read from ``xmlFile``, with one TIP3P
    water.

    A simulation that gets no reference table determines its water model from the water."""
    constph = CpHForceField(xmlFile)
    pdb = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", "ACE-TYR-NME.pdb"))
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller._addTitratableHydrogens(constph, [1], addHydrogens=True, fixOrientation=False, relax=False)
    sites = modeller.getTitrationSites()
    topology = modeller.topology
    system = constph.createSystem(topology, **SYSTEM_KWARGS)
    addOneWater(topology, system, modeller.positions)
    return CpHSimulation(topology, underALatticeSum(system), createCpHMDIntegrator(), sites, platform=REFERENCE,
                         moveSet=MoveSet(pairProbability=0.0), **kwargs)


def test_shipped_force_field_is_recognized_by_content(tmp_path):
    # An identical copy under another name is recognized as the shipped force field. A modified copy
    # under the shipped name is not, and it needs its own reference energies.
    import shutil
    renamed = tmp_path / "renamed" / "my-constph.xml"
    renamed.parent.mkdir()
    shutil.copy(CONSTPH_XML, renamed)
    assert {s.source for s in CpHForceField(str(renamed)).getResidueStates("TYR")} == {"amber10-constph.xml"}
    _shipped_tyrosine_simulation(str(renamed))
    modified = tmp_path / "modified" / "amber10-constph.xml"
    modified.parent.mkdir()
    text = open(CONSTPH_XML).read()
    marker = '<Atom name="OH" type="OH" charge="-0.814"/>'
    assert text.count(marker) == 1
    modified.write_text(text.replace(marker, '<Atom name="OH" type="OH" charge="-0.914"/>'))
    assert {s.source for s in CpHForceField(str(modified)).getResidueStates("TYR")} == {str(modified)}
    with pytest.raises(ValueError, match=r"the force field of its titration sites \(states read from.*modified.*amber10-constph\.xml, which is "
                                         r"not a bundled constant-pH force field\)"):
        _shipped_tyrosine_simulation(str(modified))


def test_bundled_force_fields_are_recognized_by_content(tmp_path):
    # The same holds for every bundled force field. Its states record the name of the file, wherever
    # a copy is stored and whatever the copy is called. A file with different content records its
    # own path, so it cannot use a table of a bundled force field.
    import shutil
    from protonica.titration_data import bundledForceFieldLabel
    for name, label in (("amber10-constph.xml", "amber10"), ("ff19SB-constph.xml", "ff19sb")):
        bundled = os.path.join(str(DATA_DIR), name)
        copy = tmp_path / label / "mine.xml"
        copy.parent.mkdir()
        shutil.copy(bundled, copy)
        for path in (bundled, str(copy)):
            sources = {s.source for s in CpHForceField(path).getResidueStates("TYR")}
            assert sources == {name} and bundledForceFieldLabel(name) == label
        other = tmp_path / label / name
        other.write_text(open(bundled).read().replace("</ForceField>", "<!-- changed -->\n</ForceField>"))
        sources = {s.source for s in CpHForceField(str(other)).getResidueStates("TYR")}
        assert sources == {str(other)} and bundledForceFieldLabel(str(other)) is None


@pytest.mark.parametrize("source", [
    None, "", "-constph.xml", "/data/amber10-constph.xml", "data/amber10-constph.xml",
    "C:\\data\\amber10-constph.xml", "<open file amber10-constph.xml>", "<open file>",
    "amber10-constph.xml (Lennard-Jones parameters of /data/other.xml)", "amber10.xml",
    "my force field-constph.xml", "my_own_force_field.xml", "amber10-constph.xml.bak", 7,
])
def test_only_bundled_file_names_have_label(source):
    from protonica.titration_data import bundledForceFieldLabel
    assert bundledForceFieldLabel(source) is None


@pytest.mark.parametrize("labels, used", [
    ({}, True),
    ({"forcefield": "amber10"}, False),            # a copy of the shipped table under the name of another force field
    ({"forcefield": "ff19SB"}, False),             # the label is the name of the file in lower case
    ({"water_model": "opc"}, False),
    ({"model": "hybrid_obc1"}, False),
    ({"forcefield": None}, False),                 # a table that does not say what it is for
])
def test_bundled_table_metadata_must_match_name(ff, tmp_path, monkeypatch,
                                                                                labels, used):
    # A table for ff19SB is placed among the bundled ones. It is found from the states of
    # ff19SB-constph.xml, the water and the engine. The folder only serves to find it. A table whose
    # own labels do not match its name is not used.
    import json
    import protonica.referenceenergies as referenceenergies
    path = tmp_path / "reference_energies" / "ff19sb_tip3p" / "charge_accumulation.json"
    path.parent.mkdir(parents=True)
    metadata = {"forcefield": "ff19sb", "water_model": "tip3p", "model": "charge_accumulation",
                "units": "kJ/mol", **labels}
    path.write_text(json.dumps({"metadata": {k: v for k, v in metadata.items() if v is not None},
                                "residues": {"TYR": {"default": 1.5}}}))
    monkeypatch.setattr(referenceenergies, "_bundledDirectory", lambda: str(tmp_path / "reference_energies"))
    topology, positions, system, sites = _build(ff, "TYR")
    addOneWater(topology, underALatticeSum(system), positions)
    untouched = mm.XmlSerializer.serialize(system)

    def build():
        return CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                             moveSet=MoveSet(pairProbability=0.0))
    if used:
        table = build().getReferenceEnergies()
        assert table.forcefield == "ff19sb" and table.getReferenceEnergy("TYR") == 1.5
    else:
        with pytest.raises(ValueError, match=r"the bundled table ff19sb_tip3p/charge_accumulation\.json does not match its name\. According to "
                                             r"the metadata, the table is for.*so it is not used"):
            build()
        assert mm.XmlSerializer.serialize(system) == untouched


def test_states_without_source_find_no_table(ff):
    # States built by hand have no source, so no table matches them, whatever they switch.
    for kind in ("HIP", "TYR"):
        topology, positions, system, sites = _build(ff, kind)
        addOneWater(topology, system, positions)
        changeStates(sites[0], source=None)
        with pytest.raises(ValueError, match=rf"states without a record of the file they were read from \({kind}\)"):
            CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                          moveSet=MoveSet(pairProbability=0.0))


@pytest.mark.parametrize("name, keys, termini", [("ACE-HIS-NME", ["HIP"], False), ("ACE-ASP-NME", ["AS4"], False),
                                                 ("H-PAAAA-NH2", ["NTERM_PRO"], True), ("Ac-AAAAG-OH", ["CTERM_GLY"], True)])
def test_ff19sb_in_opc_water_finds_its_released_reference_energies(name, keys, termini):
    # The system is built as in the force field guide.
    import json
    source = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", f"{name}.pdb"))
    forcefield = CpHForceField("ff19SB-constph.xml", "amber19/opc.xml")
    modeller = CpHModeller(source.topology, source.positions)
    modeller.addTitratableHydrogens(forcefield, termini=termini)
    modeller.addSolvent(forcefield, model="opc", padding=0.8 * u.nanometer, neutralize=False)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.8 * u.nanometer,
                                     constraints=app.HBonds)
    sim = CpHSimulation(modeller.topology, system, createCpHMDIntegrator(), modeller.getTitrationSites(),
                        platform=REFERENCE)
    assert [site.referenceKey for site in sim.titrationSites] == keys
    table = sim.getReferenceEnergies()
    assert (table.forcefield, table.waterModel, table.model) == ("ff19sb", "opc", "charge_accumulation")
    path = os.path.join(str(DATA_DIR), "reference_energies", "ff19sb_opc", "charge_accumulation.json")
    with open(path, encoding="utf-8") as fh:
        released = json.load(fh)["residues"]
    assert table.asDict()["residues"] == released


def test_states_whose_types_do_not_change_stay_charge_only(tmp_path):
    # The same file with the template types of each residue used in every state. This is a
    # charge-only definition.
    import xml.etree.ElementTree as ET
    tree = ET.parse(FF19SB_CONSTPH)
    for residue in tree.getroot().iter("Residue"):
        protons = residue.find("Protons")
        if protons is None:
            continue
        types = {a.get("name"): a.get("type") for a in residue.findall("Atom")}
        for state in protons.findall("State"):
            for atom in state.findall("Atom"):
                atom.set("type", types[atom.get("name")])
    path = tmp_path / "charge_only.xml"
    tree.write(path)
    ff2 = CpHForceField(str(path))
    for kind in KINDS:
        assert not ff2.statesChangeAtomTypes(kind)
        states = ff2.getResidueStates(kind)
        assert all(not s.bonds and s.cmap is None for s in states)
        assert [s.protonCount for s in states] == PROTON_COUNTS[kind]


def _openmm_ff19sb_path():
    return os.path.join(os.path.dirname(app.__file__), "data", "amber19", "protein.ff19SB.xml")


def _terminal_kinds():
    """Return the titratable termini of ff19SB-constph.xml.

    These are the N-terminal templates of OpenMM and the four-placement C termini."""
    plain = app.ForceField(FF19SB)
    n_terminal = [t for t in plain._templates if t.startswith("N") and len(t) == 4 and t[1:] in plain._templates]
    c_terminal = [t + "4" for t in plain._templates if t.startswith("C") and len(t) == 4 and t[1:] in plain._templates
                  and t not in ("CCYX", "CHYP")]
    return n_terminal, c_terminal


def test_constph_file_is_openmm_ff19sb_plus_states():
    # Removing what Protonica adds must leave the file of OpenMM. The additions are the <Protons>
    # blocks, the AS4 and GL4 residues and the four-placement C termini. They also include the
    # HO-OH-HO angle and the PeriodicTorsionForce that contains the OH-C-HO-HO improper.
    import xml.etree.ElementTree as ET

    def canonical(element):
        return (element.tag, tuple(sorted(element.attrib.items())), (element.text or "").strip(),
                tuple(canonical(c) for c in element if c.tag is not ET.Comment))
    constph = ET.parse(FF19SB_CONSTPH).getroot()
    residues = constph.find("Residues")
    n_terminal, c_terminal = _terminal_kinds()
    assert len(n_terminal) == 23 and len(c_terminal) == 22
    assert sorted(r.get("name") for r in residues if r.find("Protons") is not None) == \
        sorted(KINDS + n_terminal + c_terminal)
    for residue in list(residues):
        if residue.get("name") in CARBOXYLATES or residue.get("name") in c_terminal:
            residues.remove(residue)
        for protons in residue.findall("Protons"):
            residue.remove(protons)
    angles = constph.find("HarmonicAngleForce")
    added = [a for a in angles if (a.get("class1"), a.get("class2"), a.get("class3")) ==
             ("protein-HO", "protein-OH", "protein-HO")]
    assert len(added) == 1
    angles.remove(added[0])
    torsions = constph.findall("PeriodicTorsionForce")
    assert len(torsions) == 2 and torsions[1].get("ordering") is None
    assert [(t.tag, t.get("class1"), t.get("class2"), t.get("class3"), t.get("class4")) for t in torsions[1]] == \
        [("Improper", "protein-OH", "protein-C", "protein-HO", "protein-HO")]
    constph.remove(torsions[1])
    assert canonical(constph) == canonical(ET.parse(_openmm_ff19sb_path()).getroot())


def test_states_can_be_in_separate_file(tmp_path):
    # This route works for any force field. The residues with <Protons> and the terms of the
    # representation are put in their own file, which is loaded after OpenMM's ff19SB. These
    # residues override the OpenMM templates of the same name. The states and the built Systems are
    # the same as with the single file.
    import dataclasses
    import xml.etree.ElementTree as ET
    constph = ET.parse(FF19SB_CONSTPH).getroot()
    overlay = ET.Element("ForceField")
    residues = ET.SubElement(overlay, "Residues")
    c_terminal = _terminal_kinds()[1]
    for residue in constph.find("Residues"):
        if residue.find("Protons") is not None:
            if residue.get("name") not in CARBOXYLATES and residue.get("name") not in c_terminal:
                residue.set("override", "1")
            residues.append(residue)
    angles = ET.SubElement(overlay, "HarmonicAngleForce")
    angles.extend(a for a in constph.find("HarmonicAngleForce")
                  if (a.get("class1"), a.get("class2"), a.get("class3")) == ("protein-HO", "protein-OH", "protein-HO"))
    overlay.append(constph.findall("PeriodicTorsionForce")[1])
    path = tmp_path / "ff19SB_states.xml"
    ET.ElementTree(overlay).write(path)
    separate, single = CpHForceField(FF19SB, str(path)), CpHForceField(FF19SB_CONSTPH)
    for kind in KINDS + [k for kinds in _terminal_kinds() for k in kinds]:
        a = [dataclasses.replace(s, source=None) for s in separate.getResidueStates(kind)]
        b = [dataclasses.replace(s, source=None) for s in single.getResidueStates(kind)]
        assert a == b, kind
        assert separate.getResidueFamily(kind) == single.getResidueFamily(kind), kind
    for kind in KINDS:
        topology = _build(single, kind)[0]
        assert mm.XmlSerializer.serialize(separate.createSystem(topology, **SYSTEM_KWARGS)) == \
            mm.XmlSerializer.serialize(single.createSystem(topology, **SYSTEM_KWARGS)), kind


def test_constph_file_matches_openmm_for_standard_residues():
    # Every residue template that ff19SB has for the twenty amino acids and their protonation forms
    # is placed in one chain. The two files must build the same System, term for term.
    names = ["ALA", "ARG", "ASN", "ASP", "ASH", "CYS", "CYM", "GLN", "GLU", "GLH", "GLY", "HID", "HIE", "HIP", "ILE",
             "LEU", "LYS", "LYN", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
    openmm_ff19sb = app.ForceField(FF19SB)
    topology = app.Topology()
    chain = topology.addChain("A")
    previous = None
    for name in ["ACE", *names, "NME"]:
        template = openmm_ff19sb._templates[name]
        residue = topology.addResidue(name, chain)
        atoms = [topology.addAtom(a.name, openmm_ff19sb._atomTypes[a.type].element, residue) for a in template.atoms]
        for i, j in template.bonds:
            topology.addBond(atoms[i], atoms[j])
        by_name = {a.name: a for a in atoms}
        if previous is not None:
            topology.addBond(previous["C"], by_name["N"])
        previous = by_name
    expected = mm.XmlSerializer.serialize(openmm_ff19sb.createSystem(topology, **SYSTEM_KWARGS))
    assert mm.XmlSerializer.serialize(app.ForceField(FF19SB_CONSTPH).createSystem(topology, **SYSTEM_KWARGS)) == expected


# ---------------------------------------------------------------------------
# The alchemical system reproduces each template at its vertex
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_vertices_match_plain_ff19sb_templates(ff, plain, kind):
    topology, positions, system, sites = _build(ff, kind)
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    assert bool(replaced.forces[0]) == (kind not in ("LYS", "TYR"))
    for s in range(len(sites[0].protonationStates)):
        _vertex_matches(ctx, lambdas, system, plain, topology, positions, [(1, kind, s)])


@pytest.mark.parametrize("kind", KINDS)
def test_reconcile_changes_only_carboxylate_proton_torsions(ff, kind):
    # The template of HIP, LYS and CYS is one of their forms, so the System already has every
    # state-independent term. The carboxylate template types both oxygens as hydroxyls. With these
    # types, the proton torsion H-O-C-O matches the generic X-C-OH-X term and lacks the n=1 term of
    # HO-OH-C-O.
    topology, positions, system, sites = _build(ff, kind)
    replaced = attachStateDependentTerms(system, topology, sites)
    if kind in TEMPLATES:
        assert replaced.reconciled[0] == []
        return
    _, _, _, _, placements = CARBOXYLATES[kind]
    carbon = {"AS4": "CG", "GL4": "CD"}[kind]
    expected = []
    for oxygen, proton in placements:
        other = next(o for o, _ in placements if o != oxygen)
        expected.append(("torsion", (proton, oxygen, carbon, other), "set"))
    assert sorted(replaced.reconciled[0]) == sorted(expected)
    torsion_force = next(f for f in system.getForces() if isinstance(f, mm.PeriodicTorsionForce))
    index_of = {a.name: a.index for a in list(topology.residues())[1].atoms()}
    for oxygen, proton in placements:
        other = next(o for o, _ in placements if o != oxygen)
        idx = {index_of[proton], index_of[oxygen], index_of[carbon], index_of[other]}
        terms = sorted((int(p[4]), p[5]._value, p[6]._value) for p in
                       (torsion_force.getTorsionParameters(t) for t in range(torsion_force.getNumTorsions()))
                       if set(p[:4]) == idx and p[6]._value != 0.0)
        assert terms == [(1, 0.0, pytest.approx(7.9496)), (2, pytest.approx(math.pi), pytest.approx(9.6232))]


@pytest.mark.parametrize("kind", ["CYS", "AS4"])
def test_cmap_blend_matches_openmm_cmap_torsion_force(ff, kind):
    topology, positions, system, sites = _build(ff, kind)
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    cmap_custom = next(f for f in replaced.forces[0] if isinstance(f, mm.CustomCompoundBondForce))
    cmap_custom.setForceGroup(9)
    ctx.reinitialize(preserveState=False)
    p1, p2, p3, p4, p5 = cmap_custom.getBondParameters(0)[0]
    states = sites[0].protonationStates
    rng = np.random.RandomState(3)
    base = np.array(positions.value_in_unit(u.nanometer))
    for s, state in enumerate(states):
        ref_system = mm.System()
        for _ in range(system.getNumParticles()):
            ref_system.addParticle(1.0)
        ref_force = mm.CMAPTorsionForce()
        ref_force.addMap(state.cmap.size, list(state.cmap.energies))
        ref_force.addTorsion(0, p1, p2, p3, p4, p2, p3, p4, p5)
        ref_system.addForce(ref_force)
        lambdas.setState(ctx, 0, s)
        for trial in range(10):
            x = base + rng.normal(scale=0.03 if trial else 0.0, size=base.shape)
            ctx.setPositions(x * u.nanometer)
            e_custom = ctx.getState(getEnergy=True, groups={9}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            assert e_custom == pytest.approx(_energy(ref_system, x * u.nanometer), abs=1e-6)
    # halfway through the switch, the blend equals the blended map, including the forces
    blended = [0.5 * (a + b) for a, b in zip(states[0].cmap.energies, states[1].cmap.energies)]
    ref_system = mm.System()
    for _ in range(system.getNumParticles()):
        ref_system.addParticle(1.0)
    ref_force = mm.CMAPTorsionForce()
    ref_force.addMap(states[0].cmap.size, blended)
    ref_force.addTorsion(0, p1, p2, p3, p4, p2, p3, p4, p5)
    ref_system.addForce(ref_force)
    for name, value in lambdas.interpolated(0, 0, 1, 0.5).items():
        ctx.setParameter(name, value)
    ref_ctx = mm.Context(ref_system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    for trial in range(5):
        x = base + rng.normal(scale=0.03, size=base.shape)
        ctx.setPositions(x * u.nanometer)
        ref_ctx.setPositions(x * u.nanometer)
        state_c = ctx.getState(getEnergy=True, getForces=True, groups={9})
        state_r = ref_ctx.getState(getEnergy=True, getForces=True)
        assert state_c.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) == pytest.approx(
            state_r.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), abs=1e-6)
        fc = state_c.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        fr = state_r.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        assert np.abs(fc - fr).max() < 1e-6


@pytest.mark.parametrize("kind, edges", [("HIP", ((0, 1), (1, 2))), ("AS4", ((0, 1), (1, 3)))])
def test_energy_is_continuous_and_forces_are_its_gradient(ff, kind, edges):
    topology, positions, system, sites = _build(ff, kind)
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    x = np.array(positions.value_in_unit(u.nanometer))
    ctx.setPositions(x * u.nanometer)
    for fromState, toState in edges:               # one edge is a protonation or deprotonation, the other changes the tautomer or placement
        energies = []
        for lam in np.linspace(0.0, 1.0, 11):
            for name, value in lambdas.interpolated(0, fromState, toState, lam).items():
                ctx.setParameter(name, value)
            energies.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        lambdas.setState(ctx, 0, fromState)
        e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        lambdas.setState(ctx, 0, toState)
        e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        assert energies[0] == e0 and energies[-1] == e1 and np.all(np.isfinite(energies))
        # The energy must not jump. Every step is a small part of the range of the energy along the
        # path, and the curvature is smooth. The range is used instead of the difference between the
        # end points. That difference is small for two nearly degenerate forms, but the energy is
        # quadratic in the charges and still rises and falls between them.
        span = max(energies) - min(energies)
        assert np.abs(np.diff(energies)).max() < 0.5 * span + 1.0
        assert np.abs(np.diff(energies, 2)).max() < 0.25 * span + 0.5
        for name, value in lambdas.interpolated(0, fromState, toState, 0.5).items():
            ctx.setParameter(name, value)
        forces = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        h = 1e-5
        for atom in list(topology.residues())[1].atoms():
            i = atom.index
            for d in range(3):
                xp, xm = x.copy(), x.copy()
                xp[i, d] += h
                xm[i, d] -= h
                ctx.setPositions(xp * u.nanometer)
                ep = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                ctx.setPositions(xm * u.nanometer)
                em = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                numeric = -(ep - em) / (2 * h)
                assert forces[i, d] == pytest.approx(numeric, abs=0.05 + 1e-4 * abs(numeric)), (atom.name, d)
        ctx.setPositions(x * u.nanometer)


def _chain_from_templates(forcefield, names):
    """Return a capped chain built from residue templates, minimized from random coordinates."""
    topology = app.Topology()
    chain = topology.addChain("A")
    previous = None
    for name in names:
        template = forcefield._templates[name]
        residue = topology.addResidue(name, chain)
        atoms = [topology.addAtom(a.name, forcefield._atomTypes[a.type].element, residue) for a in template.atoms]
        for i, j in template.bonds:
            topology.addBond(atoms[i], atoms[j])
        by_name = {a.name: a for a in atoms}
        if previous is not None:
            topology.addBond(previous["C"], by_name["N"])
        previous = by_name
    system = forcefield.createSystem(topology, **SYSTEM_KWARGS)
    rng = np.random.RandomState(0)
    n = topology.getNumAtoms()
    start = rng.uniform(-0.5, 0.5, size=(n, 3)) + np.arange(n)[:, None] * np.array([0.04, 0.0, 0.0])
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    ctx.setPositions(start * u.nanometer)
    mm.LocalEnergyMinimizer.minimize(ctx, 1.0, 5000)
    positions = ctx.getState(getPositions=True).getPositions(asNumpy=True)
    del ctx
    return topology, positions


def _cross_site_pairs(replaced):
    """Return the number of shared 1-4 pairs in the cross-site Coulomb force and check its forces."""
    n = len(replaced.crossSite.get((0, 1), []))
    assert len(replaced.crossSiteForces) == (1 if n else 0)
    return n


@pytest.mark.parametrize("scheme, pairs", [("frozen", 0), ("native", 10)])
def test_adjacent_lysines_match_all_state_combinations(schemes, scheme, pairs):
    # Two neighboring titratable residues. In the native scheme the backbone charges change with the
    # state, so the charge product of the shared 1-4 pairs depends on both states. The frozen
    # charges change none of these products.
    ff, plain = schemes[scheme]
    topology, positions = _chain_from_templates(plain, ["ACE", "LYS", "LYS", "NME"])
    topology, positions, system, sites = _build(ff, "LYS", source=app.Modeller(topology, positions),
                                                indices=(1, 2), addHydrogens=False)
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    assert _cross_site_pairs(replaced) == pairs
    for sa, sb in itertools.product(range(2), range(2)):
        _vertex_matches(ctx, lambdas, system, plain, topology, positions, [(1, "LYS", sa), (2, "LYS", sb)])


@pytest.mark.parametrize("without", [("CA",), None], ids=["one", "all"])
def test_zero_template_charge_does_not_change_energies(schemes, without):
    # The states have their own charges, so the charges in the template do not matter. A zero charge
    # in the template makes the charge product of a 1-4 pair zero, as for an exclusion. A pair
    # between two sites must not be mistaken for an exclusion.
    ff, plain = schemes["native"]
    topology, positions = _chain_from_templates(plain, ["ACE", "LYS", "LYS", "NME"])
    energies = []
    for zeroed in (False, True):
        built, x, system, sites = _build(ff, "LYS", source=app.Modeller(topology, positions), indices=(1, 2),
                                         addHydrogens=False)
        if zeroed:
            atoms = {a.index for a in built.atoms() if a.residue.name == "LYS" and (without is None or a.name in without)}
            nb = _force(system, mm.NonbondedForce)
            for i in atoms:
                nb.setParticleParameters(i, 0.0, *nb.getParticleParameters(i)[1:])
            for e in range(nb.getNumExceptions()):
                i, j, _, sigma, epsilon = nb.getExceptionParameters(e)
                if i in atoms or j in atoms:
                    nb.setExceptionParameters(e, i, j, 0.0, sigma, epsilon)
        ctx, lambdas, replaced = _bound_context(system, built, sites)
        assert _cross_site_pairs(replaced) == 10
        ctx.setPositions(x)
        energies.append([])
        for vector in itertools.product(range(2), range(2)):
            lambdas.setStateVector(ctx, vector)
            energies[-1].append(ctx.getState(getEnergy=True).getPotentialEnergy()._value)
    assert energies[1] == pytest.approx(energies[0], abs=1e-6)


def test_custom_force_keeps_force_group_of_source(schemes):
    # Otherwise the energy would be split wrongly between the force groups. An integrator that
    # leaves a group out, or evaluates it at another step, would then treat the terms of a site as
    # terms of another kind.
    ff, plain = schemes["native"]
    topology, positions = _chain_from_templates(plain, ["ACE", "ASP", "ASP", "NME"])
    topology, positions, system, sites = _build(ff, "AS4", source=app.Modeller(topology, positions), indices=(1, 2))
    groups = {}
    for group, force in enumerate(system.getForces(), 1):
        force.setForceGroup(group)
        groups[type(force).__name__] = group
    attachStateDependentTerms(system, topology, sites)
    origin = {"bonds": "HarmonicBondForce", "angles": "HarmonicAngleForce", "torsions": "PeriodicTorsionForce",
              "cmap": "CMAPTorsionForce", "coulomb14": "NonbondedForce"}
    found = [(force.getName().split("_")[2], force.getForceGroup()) for force in system.getForces()
             if force.getName().startswith("protonica_state_")]
    assert {kind for kind, _ in found} == set(origin)
    assert all(group == groups[origin[kind]] for kind, group in found)


@pytest.mark.parametrize("scheme, pairs", [("frozen", 0), ("native", 4)])
@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_adjacent_his_and_cys_match_all_combinations(schemes, scheme, pairs, order):
    # A three-state site next to a two-state site. With native charges, the N and H of the cysteine
    # keep their charges, so four of the shared pairs depend on both states.
    ff, plain = schemes[scheme]
    topology, positions = _chain_from_templates(plain, ["ACE", "HIP", "CYS", "NME"])
    topology, positions, system, sites = _build(ff, "HIP", source=app.Modeller(topology, positions),
                                                indices=order, addHydrogens=False)
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    assert _cross_site_pairs(replaced) == pairs
    for sh, sc in itertools.product(range(3), range(2)):
        states = [(1, "HIP", sh), (2, "CYS", sc)] if order == (1, 2) else [(2, "CYS", sc), (1, "HIP", sh)]
        _vertex_matches(ctx, lambdas, system, plain, topology, positions, states)


@pytest.mark.parametrize("scheme, pairs", [("frozen", 0), ("native", 10)])
@pytest.mark.parametrize("order", [("AS4", "GL4"), ("GL4", "AS4")])
def test_adjacent_carboxylates_match_all_combinations(schemes, scheme, pairs, order):
    # Two neighboring five-state carboxylates. Every placement of one is combined with every
    # placement of the other. With native charges, the shared backbone pairs depend on both states.
    ff, plain = schemes[scheme]
    topology, positions = _chain_from_templates(ff, ["ACE", *order, "NME"])
    topology, positions, system, sites = _build(ff, "AS4", source=app.Modeller(topology, positions),
                                                indices=(1, 2), addHydrogens=False)
    assert [s.residueName for s in sites] == list(order)
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    assert _cross_site_pairs(replaced) == pairs
    assert len(replaced.reconciled[0]) == 4 and len(replaced.reconciled[1]) == 4
    for sa, sb in itertools.product(range(5), range(5)):
        _vertex_matches(ctx, lambdas, system, plain, topology, positions, [(1, order[0], sa), (2, order[1], sb)])


@pytest.mark.parametrize("kind", ["HIP", "TYR", "AS4", "GL4"])
def test_solvated_pme_vertices_match_templates(plain, kind):
    ff_water = CpHForceField(FF19SB_CONSTPH, "amber14/tip3p.xml")
    plain_water = _ff19sb_plain("amber14/tip3p.xml")
    pdb = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", f"ACE-{PDB_OF[kind]}-NME.pdb"))
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller._addTitratableHydrogens(ff_water, [1], addHydrogens=True, fixOrientation=kind in CARBOXYLATES,
                                     relax=False)
    sites = modeller.getTitrationSites()                  # the sites of the solute, which stays first after solvation
    modeller.addSolvent(ff_water, model="tip3p", padding=0.7 * u.nanometer)
    kwargs = dict(nonbondedMethod=app.PME, nonbondedCutoff=0.8 * u.nanometer, constraints=app.HBonds, rigidWater=True)
    topology, positions = modeller.topology, modeller.positions
    system = ff_water.createSystem(topology, **kwargs)
    platform = REFERENCE                                  # double precision, so the vertices are compared to 1e-6
    replaced = attachStateDependentTerms(system, topology, sites)
    # With HBonds the bonds to the protons are constraints, and the reconcile step keeps them as
    # constraints.
    assert all(action[0] == "torsion" for action in replaced.reconciled[0])
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    bindNonbondedExceptions(nb, topology, sites, moved=replaced.movedExceptions())
    lambdas = ProtonationLambdas(sites)
    lambdas.register(nb)
    residue = list(topology.residues())[sites[0].residueIndex]
    index_of = {a.name: a.index for a in residue.atoms()}
    n_states = len(sites[0].protonationStates)
    initial = sites[0].currentState

    def alchemical_energies(use_dispersion, x=positions):
        nb.setUseDispersionCorrection(use_dispersion)
        ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), platform)
        ctx.setPositions(x)
        out = []
        for s in range(n_states):
            lambdas.setState(ctx, 0, s)
            out.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        del ctx
        return out

    def plain_energy(state, use_dispersion, x=positions):
        sys_, pos_, _ = _plain_system(plain_water, topology, x, {sites[0].residueIndex: _plain_form(kind, state)},
                                      **kwargs)
        next(f for f in sys_.getForces() if isinstance(f, mm.NonbondedForce)).setUseDispersionCorrection(use_dispersion)
        c = mm.Context(sys_, mm.VerletIntegrator(1.0 * u.femtosecond), platform)
        c.setPositions(pos_)
        e = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        del c
        return e

    # Every vertex gives the energy of its template. This is checked at the built geometry and at a
    # displaced one, where the terms of the dummies are away from their minima.
    for x in (positions, _displaced(positions)):
        e_x = alchemical_energies(False, x)
        for s in range(n_states):
            e_dummy = _dummy_energy(plain_water, topology, x, [(sites[0].residueIndex, kind, s)], **kwargs)
            assert e_x[s] == pytest.approx(plain_energy(s, False, x) + e_dummy, abs=1e-6), (kind, s)
    e_off = alchemical_energies(False)
    # OpenMM evaluates the long-range dispersion correction once, from the parameters of the initial
    # state, and keeps it during a switch. It is therefore a constant that does not depend on the
    # state. It differs from the correction of the plain template by the share of the dummies in the
    # particle-count prefactor, which is about 1e-3 kJ/mol here. It differs from the corrections of
    # the other states by much more.
    e_on = alchemical_energies(True)
    constants = [on - off for on, off in zip(e_on, e_off)]
    assert max(constants) - min(constants) < 1e-9
    corrections = {s: plain_energy(s, True) - plain_energy(s, False) for s in range(n_states)}
    assert constants[0] == pytest.approx(corrections[initial], abs=2e-3)
    assert all(abs(corrections[s] - corrections[initial]) < 0.1 for s in range(n_states))
    if hasStateDependentTerms(sites):
        # the forms differ in their Lennard-Jones parameters, so their corrections differ
        assert all(abs(constants[0] - corrections[s]) > 0.01 for s in range(n_states) if s != initial)
    else:
        # In a charge-only switch (tyrosine) the forms have the same correction, apart from the
        # effect of the dummy on the particle count.
        assert all(abs(constants[0] - corrections[s]) < 2e-3 for s in range(n_states))


# ---------------------------------------------------------------------------
# Switching and bookkeeping of CpHSimulation with the extra forces
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["HIP", "TYR", "AS4"])
def test_instantaneous_switch_work_is_the_energy_jump(ff, kind):
    sim, sites, positions = _simulation(ff, kind, engine=NCMCEngine(perturbationSteps=1, propagationSteps=0))
    ctx = sim.context
    n_states = len(sites[0].protonationStates)
    energies = []
    for s in range(n_states):
        sim._lambdas.setState(ctx, 0, s)
        energies.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    sim._lambdas.setState(ctx, 0, 0)
    for target in range(1, n_states):
        work, cached = sim.titration.move.run(Proposal(sites=[0], oldStates=[0], newStates=[target]))
        assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx(energies[target] - energies[0], abs=1e-6)
        sim.titration.move.reject(cached)
        sim._lambdas.setState(ctx, 0, 0)


@pytest.mark.parametrize("kind, target", [("CYS", 1), ("AS4", 3)])
def test_symmetric_switch_is_an_involution_with_a_cmap_change(ff, kind, target):
    sim, sites, positions = _simulation(ff, kind, engine=NCMCEngine(perturbationSteps=4, propagationSteps=4))
    ctx = sim.context
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    md = sim.compoundIntegrator.getIntegrator(0)
    nm_ps = u.nanometer / u.picosecond

    def velocities():
        return ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(nm_ps)

    def reverse():
        # reverse the momenta of the state of the structural (leapfrog) integrator and apply the
        # constraints
        ctx.setVelocities(leapfrogReversedVelocities(ctx, velocities(), md.getStepSize(),
                                                       groups=md.getIntegrationForceGroups()))
        ctx.applyVelocityConstraints(md.getConstraintTolerance())

    # A kept forward switch, a momentum reversal and a kept reverse switch must end at the reversed
    # start.
    x0, v0 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer), velocities()
    reverse()
    target_v = velocities()
    ctx.setVelocities(v0 * nm_ps)
    forward, back = (Proposal(sites=[0], oldStates=[0], newStates=[target]),
                     Proposal(sites=[0], oldStates=[target], newStates=[0]))
    w_f, cached = sim.titration.move.run(forward)
    sim.titration.move.accept(forward, cached)
    reverse()
    w_b, cached = sim.titration.move.run(back)
    sim.titration.move.accept(back, cached)
    x2 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    assert np.abs(x2 - x0).max() < 1e-9 and np.abs(velocities() - target_v).max() < 1e-7
    assert (w_f + w_b).value_in_unit(u.kilojoule_per_mole) == pytest.approx(0.0, abs=1e-6)


def _assert_consistent(sim):
    lambdas = sim._lambdas
    sites = sim.titration.titrationData.titrationSites
    vector = sim.protonation.getStateVector()
    assert vector == [s.currentState for s in sites]
    for siteIndex, state in enumerate(vector):
        for name, value in lambdas.vertex(siteIndex, state).items():
            assert sim.context.getParameter(name) == value
    e = sim.context.getState(getEnergy=True).getPotentialEnergy()
    lambdas.setStateVector(sim.context, vector)
    assert sim.context.getState(getEnergy=True).getPotentialEnergy() == e


@pytest.mark.parametrize("kind, prescreen", [("HIP", False), ("CYS", False), ("LYS", True), ("AS4", False),
                                             ("TYR", True)])
def test_bookkeeping_stays_consistent_through_the_moves(ff, kind, prescreen):
    from protonica.prescreen import InherentPKaPrescreen
    random.seed(20261218)                                   # seeds the placement of the hydrogens by Modeller
    sim, sites, positions = _simulation(ff, kind, seed=20261218,
                                        engine=NCMCEngine(perturbationSteps=1, propagationSteps=0),
                                        prescreen=InherentPKaPrescreen(leniencyKT=0.5) if prescreen else None)
    ctx = sim.context
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 2)
    _assert_consistent(sim)
    outcomes = set()
    for ph in (2.0, 7.0, 12.0):
        sim.pH = ph
        for _ in range(40):
            before = sim.protonation.getStateVector()
            attempts, accepted, switches = sim.titration.numAttempts, sim.titration.numAccepted, sim.titration.numSwitches
            sim.step(2)
            sim.titrate()
            after = sim.protonation.getStateVector()
            _assert_consistent(sim)
            if sim.titration.numAttempts > attempts:
                if sim.titration.numAccepted > accepted:
                    outcomes.add("accepted"); assert after != before
                elif sim.titration.numSwitches > switches:
                    outcomes.add("rejected"); assert after == before
                else:
                    outcomes.add("stopped"); assert after == before
            else:
                assert after == before
    assert sim.titration.numAttempts > 0
    assert ("stopped" if prescreen else "rejected") in outcomes, outcomes


def test_hybrid_engine_refuses_state_dependent_terms(ff):
    from protonica.hybrid import HybridGBEngine
    topology, positions, system, sites = _build(ff, "HIP")
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    n_forces = system.getNumForces()
    with pytest.raises(NotImplementedError, match="hybrid engine"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                      engine=HybridGBEngine(), referenceEnergies=_gref("HIP"))
    assert nb.getNumGlobalParameters() == 0 and system.getNumForces() == n_forces
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                  moveSet=MoveSet(pairProbability=0.0), referenceEnergies=_gref("HIP"))


@pytest.mark.parametrize("kind, hydrogens, n_macrostates", [
    ("HIP", ["HD1", "HE2"], 3),
    ("TYR", ["HH"], 2),
    ("AS4", ["HD11", "HD12", "HD21", "HD22"], 2),
    ("GL4", ["HE11", "HE12", "HE21", "HE22"], 2),
])
def test_modeller_site_names_match_pka_table(ff, kind, hydrogens, n_macrostates):
    topology, positions, system, sites = _build(ff, kind)
    assert sites[0].residueName == kind and list(topology.residues())[1].name == kind
    assert {a.name for a in list(topology.residues())[1].atoms()} >= set(hydrogens)
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=_gref(kind))
    site = sim.titration.titrationData.titrationSites[0]
    assert sorted(site.getTitratableHydrogens()) == hydrogens
    assert len({s.macrostate for s in site.protonationStates}) == n_macrostates


# ---------------------------------------------------------------------------
# Attaching twice, constraints and reference energies
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scheme, pairs", [("frozen", 0), ("native", 1)])
@pytest.mark.parametrize("order", [("HIP", "TYR"), ("TYR", "HIP")])
def test_adjacent_tyr_and_his_match_all_combinations(schemes, scheme, pairs, order):
    # A charge-only site next to a site that switches bonded terms. With native charges, the two
    # sites share one 1-4 pair in which both atoms change charge, the CB of the tyrosine with the C
    # or N of the histidine. This pair moves to the cross-site Coulomb force. Everything else of the
    # tyrosine stays in the offsets of the NonbondedForce.
    ff, plain = schemes[scheme]
    topology, positions = _chain_from_templates(plain, ["ACE", *order, "NME"])
    topology, positions, system, sites = _build(ff, "HIP", source=app.Modeller(topology, positions),
                                                indices=(1, 2), addHydrogens=False)
    assert [s.residueName for s in sites] == list(order)
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    assert _cross_site_pairs(replaced) == pairs
    tyrosine = order.index("TYR")
    assert replaced.forces[tyrosine] == [] and replaced.reconciled[tyrosine] == []
    for states in itertools.product(*(range(len(PROTON_COUNTS[k])) for k in order)):
        _vertex_matches(ctx, lambdas, system, plain, topology, positions,
                        [(1, order[0], states[0]), (2, order[1], states[1])])


def test_attaching_twice_is_refused(ff):
    topology, positions, system, sites = _build(ff, "HIP")
    attachStateDependentTerms(system, topology, sites)
    with pytest.raises(RuntimeError, match="already called"):
        attachStateDependentTerms(system, topology, sites)
    with pytest.raises(ValueError, match=r"belongs to another simulation.*Call createSystem\(\) again"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                      moveSet=MoveSet(pairProbability=0.0), referenceEnergies=_gref("HIP"))


#: The constraint modes that each residue refuses. A bond that changes with the state must stay
#: flexible. HAngles in OpenMM constrains every bond that AllBonds constrains, and also the H-X-H
#: and H-O-X angles.
CONSTRAINT_REFUSALS = {"HBonds": set(), "AllBonds": {"HIP", "AS4", "GL4"}, "HAngles": {"HIP", "AS4", "GL4"}}


@pytest.mark.parametrize("mode", ["HBonds", "AllBonds", "HAngles"])
@pytest.mark.parametrize("kind", KINDS)
def test_constraint_modes_are_reproduced_or_refused(ff, plain, kind, mode):
    # AllBonds and HAngles constrain the ring bonds of histidine and the C-O bonds of a carboxylate,
    # so these cases are refused. All other combinations reproduce the plain template at every
    # vertex and keep the constraints of the System. For lysine and cysteine with HAngles, the H-X-H
    # angles are held at the distance that the states imply.
    kwargs = dict(nonbondedMethod=app.NoCutoff, constraints=getattr(app, mode), rigidWater=False,
                  removeCMMotion=False)
    topology, positions, system, sites = _build(ff, kind, **kwargs)
    constraints = [system.getConstraintParameters(c) for c in range(system.getNumConstraints())]
    if kind in CONSTRAINT_REFUSALS[mode]:
        with pytest.raises(ValueError, match="constrain"):
            attachStateDependentTerms(system, topology, sites)
        return
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    assert [system.getConstraintParameters(c) for c in range(system.getNumConstraints())] == constraints
    assert all(action[0] == "torsion" for action in replaced.reconciled[0])
    ctx.setPositions(positions)
    for s in range(len(sites[0].protonationStates)):
        _vertex_matches(ctx, lambdas, system, plain, topology, positions, [(1, kind, s)], **kwargs)


def _force(system, force_type):
    return next(f for f in system.getForces() if isinstance(f, force_type))


def _without(system, force_type, drop):
    """Rebuild the force of type ``force_type`` without the entries whose atoms ``drop`` accepts."""
    index = next(i for i in range(system.getNumForces()) if isinstance(system.getForce(i), force_type))
    old = system.getForce(index)
    new = force_type()
    if force_type is mm.HarmonicBondForce:
        entries = [old.getBondParameters(i) for i in range(old.getNumBonds())]
        add, n = new.addBond, 2
    else:
        entries = [old.getAngleParameters(i) for i in range(old.getNumAngles())]
        add, n = new.addAngle, 3
    for entry in entries:
        if not drop(entry[:n]):
            add(*entry)
    system.removeForce(index)
    system.addForce(new)


def _constraint_between(system, a, b):
    return next(c for c in range(system.getNumConstraints())
                if set(system.getConstraintParameters(c)[:2]) == {a, b})


def _set_bond(system, at):
    force = _force(system, mm.HarmonicBondForce)
    e = next(i for i in range(force.getNumBonds()) if set(force.getBondParameters(i)[:2]) == {at["CB"], at["HB2"]})
    p1, p2, r0, k = force.getBondParameters(e)
    force.setBondParameters(e, p1, p2, r0 * 1.1, k * 0.5)


def _drop_bond(system, at):
    _without(system, mm.HarmonicBondForce, lambda atoms: set(atoms) == {at["CB"], at["HB2"]})


def _stretch_constraint(system, at, a="CB", b="HB2"):
    c = _constraint_between(system, at[a], at[b])
    p1, p2, d = system.getConstraintParameters(c)
    system.setConstraintParameters(c, p1, p2, d * 1.05)


def _drop_constraint(system, at):
    system.removeConstraint(_constraint_between(system, at["CB"], at["HB2"]))


def _set_angle(system, at):
    force = _force(system, mm.HarmonicAngleForce)
    e = next(i for i in range(force.getNumAngles())
             if force.getAngleParameters(i)[1] == at["CB"] and {*force.getAngleParameters(i)[:3:2]} == {at["HB2"], at["HB3"]})
    p1, p2, p3, theta, k = force.getAngleParameters(e)
    force.setAngleParameters(e, p1, p2, p3, theta * 1.1, k)


def _drop_angle(system, at):
    _without(system, mm.HarmonicAngleForce, lambda atoms: atoms[1] == at["CB"] and {atoms[0], atoms[2]} == {at["HB2"], at["HB3"]})


def _plant_angle(system, at):
    _force(system, mm.HarmonicAngleForce).addAngle(at["HA"], at["CA"], at["HB2"], 1.9, 300.0)


def _plant_torsion(system, at):
    _force(system, mm.PeriodicTorsionForce).addTorsion(at["HB2"], at["CB"], at["CG"], at["HB3"], 3, 0.0, 2.0)


def _duplicate_torsion(system, at):
    force = _force(system, mm.PeriodicTorsionForce)
    atoms = (at["HA"], at["CA"], at["CB"], at["HB2"])
    e = next(i for i in range(force.getNumTorsions()) if tuple(force.getTorsionParameters(i)[:4]) in (atoms, atoms[::-1]))
    force.addTorsion(*force.getTorsionParameters(e))


def _plant_bond(system, at):
    _force(system, mm.HarmonicBondForce).addBond(at["HB2"], at["HB3"], 0.18, 1000.0)


def _drop_angle_constraint(system, at):
    system.removeConstraint(_constraint_between(system, at["HB2"], at["HB3"]))


def _constrain_carboxyl_angle(system, at):
    # A 1-3 constraint across H-O-C, as HAngles would add it, while the C-O bond stays flexible.
    system.addConstraint(at["HD21"], at["CG"], 0.19)


def _constraints_by_pair(system):
    return {frozenset(system.getConstraintParameters(c)[:2]):
            system.getConstraintParameters(c)[2].value_in_unit(u.nanometer) for c in range(system.getNumConstraints())}


@pytest.mark.parametrize("perturb, mode, expected", [
    (_set_bond, None, ("bond", ("CB", "HB2"), "set")),
    (_drop_bond, None, ("bond", ("CB", "HB2"), "added")),
    (_stretch_constraint, "HBonds", ("bond", ("CB", "HB2"), "constraint set")),
    (_drop_constraint, "HBonds", ("bond", ("CB", "HB2"), "constraint added")),
    (_set_angle, None, ("angle", ("HB2", "CB", "HB3"), "set")),
    (_drop_angle, None, ("angle", ("HB2", "CB", "HB3"), "added")),
    (_plant_angle, None, ("angle", ("HA", "CA", "HB2"), "zeroed")),
    (_plant_torsion, None, ("torsion", ("HB2", "CB", "CG", "HB3"), "zeroed")),
    (_duplicate_torsion, None, ("torsion", ("HA", "CA", "CB", "HB2"), "set")),
    (lambda system, at: _stretch_constraint(system, at, "HB2", "HB3"), "HAngles",
     ("angle", ("HB2", "CB", "HB3"), "constraint set")),
    (_drop_angle_constraint, "HAngles", ("angle", ("HB2", "CB", "HB3"), "constraint added")),
    (_plant_bond, None, "no state has parameters for the bond"),
    (_constrain_carboxyl_angle, "HBonds", "changes with the protonation state"),
], ids=["bond-set", "bond-added", "constraint-set", "constraint-added", "angle-set", "angle-added", "angle-zeroed",
        "torsion-zeroed", "torsion-duplicate", "angle-constraint-set", "angle-constraint-added", "bond-in-no-state",
        "constrained-angle-with-a-switching-bond"])
def test_reconcile_restores_state_independent_terms(ff, plain, perturb, mode, expected):
    # The state-independent terms of the System are set wrongly, dropped or added. The reconcile
    # step restores what every state carries, as the constraint settings of the System would build
    # it. Every vertex is then the plain template again. Lysine is used where HAngles is needed,
    # because the carboxylates refuse it.
    kind = "LYS" if mode == "HAngles" else "AS4"
    kwargs = dict(nonbondedMethod=app.NoCutoff, constraints=getattr(app, mode) if mode else None, rigidWater=False,
                  removeCMMotion=False)
    topology, positions, system, sites = _build(ff, kind, **kwargs)
    at = {a.name: a.index for a in list(topology.residues())[1].atoms()}
    constraints = _constraints_by_pair(system)                   # the constraints as createSystem built them
    perturb(system, at)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            attachStateDependentTerms(system, topology, sites)
        return
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    restored = _constraints_by_pair(system)
    assert restored.keys() == constraints.keys()
    assert all(restored[pair] == pytest.approx(d, rel=1e-12, abs=1e-15) for pair, d in constraints.items())
    base = [a for a in replaced.reconciled[0] if not (kind == "AS4" and a[0] == "torsion" and a[2] == "set"
                                                     and a[1][0].startswith("HD"))]
    assert base == [expected], replaced.reconciled[0]
    ctx.setPositions(positions)
    for s in range(len(sites[0].protonationStates)):
        _vertex_matches(ctx, lambdas, system, plain, topology, positions, [(1, kind, s)], **kwargs)


def test_untitrated_residue_keeps_ff19sb_charges(ff, plain):
    # Two lysines, of which only the first is titrated. The second keeps the charges of ff19SB. The
    # first carries the charges of its state on every atom. The scaled 1-4 pairs across the boundary
    # combine the two sets of charges.
    native = app.ForceField(FF19SB)
    topology, positions = _chain_from_templates(native, ["ACE", "LYS", "LYS", "NME"])
    topology, positions, system, sites = _build(ff, "LYS", source=app.Modeller(topology, positions),
                                                indices=(1,), addHydrogens=False)
    ctx, lambdas, replaced = _bound_context(system, topology, sites)
    nb = _force(system, mm.NonbondedForce)
    residues = list(topology.residues())
    charge = lambda i: nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
    ff19sb = {a.name: float(a.parameters["charge"]) for a in native._templates["LYS"].atoms}
    assert all(charge(a.index) == ff19sb[a.name] for a in residues[2].atoms())
    state0 = {a.index: a.nonbondedParams.charge for a in sites[0].protonationStates[0].atoms}
    assert all(charge(a.index) == pytest.approx(state0[a.index], abs=1e-12) for a in residues[1].atoms())
    assert any(abs(state0[a.index] - ff19sb[a.name]) > 1e-3 for a in residues[1].atoms())
    index = {(r.index, a.name): a.index for r in residues for a in r.atoms()}
    for first, second in (((1, "C"), (2, "HA")), ((1, "O"), (2, "CA")), ((1, "CA"), (2, "H"))):
        i, j = index[first], index[second]
        k = next(k for k in range(nb.getNumExceptions()) if set(nb.getExceptionParameters(k)[:2]) == {i, j})
        product = nb.getExceptionParameters(k)[2].value_in_unit(u.elementary_charge ** 2)
        assert product == pytest.approx(state0[i] * ff19sb[second[1]] / 1.2, abs=1e-12), (first, second)


@pytest.mark.parametrize("source, kind", [("ff19SB", "AS4"), ("shipped", "AS4"), ("ff19SB", "HIP")])
def test_binding_again_after_registration_reproduces_the_exceptions(ff, source, kind):
    # Registration writes the exceptions of the reference state into the force, with sigma 0 for a
    # pair without a well. Binding again reads them back as the build state and must give the same
    # result. The HIP template of ff19SB keeps the charges of ff19SB, so the first binding also
    # rebases the atoms that all states share. The second binding finds them already rebased and
    # does not change the force.
    forcefield = ff if source == "ff19SB" else CpHForceField(CONSTPH_XML)
    topology, positions, system, sites = _build(forcefield, kind)
    attachStateDependentTerms(system, topology, sites)
    nb = _force(system, mm.NonbondedForce)

    def exceptions():
        return [[(e.exceptionIndex, e.particle1, e.particle2, e.chargeProduct, e.sigma, e.epsilon)
                 for e in state.exceptions] for state in sites[0].protonationStates]
    bindNonbondedExceptions(nb, topology, sites)
    before = exceptions()
    assert any(e[4] == 0.0 for state in before for e in state)          # pairs at the floor have sigma 0
    ProtonationLambdas(sites).register(nb)
    registered = mm.XmlSerializer.serialize(nb)
    bindNonbondedExceptions(nb, topology, sites)
    assert mm.XmlSerializer.serialize(nb) == registered
    after = exceptions()
    assert [[e[:3] for e in state] for state in after] == [[e[:3] for e in state] for state in before]
    for state_after, state_before in zip(after, before):
        for e_after, e_before in zip(state_after, state_before):
            assert e_after[3:] == pytest.approx(e_before[3:], abs=1e-12)


def test_reference_energies_are_required_for_these_states(ff):
    topology, positions, system, sites = _build(ff, "HIP")
    addOneWater(topology, system, positions)
    with pytest.raises(ValueError, match="none is bundled for the force field ff19sb.*as referenceEnergies="):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                      moveSet=MoveSet(pairProbability=0.0))

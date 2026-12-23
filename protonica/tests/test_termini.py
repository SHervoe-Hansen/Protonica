"""
Tests of the titratable termini of ff19SB-constph.xml.

They check that

- the force field gives every N-terminal template of ff19SB two states on its own types (the charged
  amine and the neutral one, H3 a dummy) while the template keeps ff19SB's charges, and every C-terminal
  template but cystine's and hydroxyproline's a four-placement template CX4 (carboxylate and the acid on
  four placements, typed as ASH's carboxyl), each naming its family; that the forms sum to their charges,
  the atoms a family does not switch carry one charge, the generic family shares its terminal main
  chain and keeps ff19SB's side chains but on CB's group, and a chain of plain termini builds the same
  System as OpenMM's ff19SB;
- the builder finds the termini it can titrate, names a terminus's atoms as its template does, gives a C
  terminus its four dummy protons in the AS4 convention (and keeps them on a second build), and refuses
  two sites on one residue and the side chain of a terminal residue;
- every vertex of a terminal site is the plain ff19SB form with the state's charges, plus the bonded
  terms of its dummies and the four-placement representation, at the built and at a displaced geometry;
- the pKa and the reference free energy are looked up under the family, and a constant-pH run keeps its
  bookkeeping.
"""
import math
import os
import random

import numpy as np
import pytest
import openmm as mm
from openmm import app
from openmm import unit as u

from protonica import DATA_DIR
from protonica.calibration import carboxylateSymmetryReport
from protonica.cphforcefield import CpHForceField
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.moves import Proposal, MoveSet
from protonica.offsets import ProtonationLambdas
from protonica.protonationbuilder import ProtonationBuilder, _dihedral_deg
from protonica.nonbondedexceptions import bindNonbondedExceptions
from protonica.stateterms import attachStateDependentTerms
from protonica.titration import protonationBias
from protonica.ncmc import NCMCEngine

REFERENCE = mm.Platform.getPlatformByName("Reference")
FF19SB = "amber19/protein.ff19SB.xml"
FF19SB_CONSTPH = os.path.join(str(DATA_DIR), "ff19SB-constph.xml")
CONSTPH_XML = os.path.join(str(DATA_DIR), "amber10-constph.xml")
SYSTEM_KWARGS = dict(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False, removeCMMotion=False)
#: the C terminus's placements (oxygen, proton) of states 1-4; on each oxygen the syn proton first
PLACEMENTS = [("OXT", "HXT1"), ("OXT", "HXT2"), ("O", "HO1"), ("O", "HO2")]
C_DUMMIES = {"HO1", "HO2", "HXT1", "HXT2"}
#: the terminal main chain of the generic families
MAIN_CHAIN = {"N": ("N", "H1", "H2", "H3", "CA", "HA", "C", "O"), "C": ("N", "H", "CA", "HA", "C", "O", "OXT")}
#: the atoms that switch with the protonation, by family
SWITCHING = {"NTERM": {"N", "H1", "H2", "H3", "CA", "HA"}, "NTERM_GLY": {"N", "H1", "H2", "H3", "CA", "HA2", "HA3"},
             "NTERM_PRO": {"N", "H2", "H3", "CA", "HA", "CD", "HD2", "HD3"},
             "CTERM": {"CA", "HA", "C", "O", "OXT"} | C_DUMMIES,
             "CTERM_GLY": {"CA", "HA2", "HA3", "C", "O", "OXT"} | C_DUMMIES,
             "CTERM_PRO": {"CA", "HA", "C", "O", "OXT"} | C_DUMMIES}
STANDARD = ["ALA", "ARG", "ASN", "ASP", "CYS", "CYX", "GLN", "GLU", "GLY", "HID", "HIE", "HIP", "ILE", "LEU", "LYS",
            "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
#: (residue, terminus) the vertex tests build: the three families' fitted residues and generic members
#: with a charged or titratable side chain kept in its template's form
CASES = [("ALA", "N"), ("GLY", "N"), ("PRO", "N"), ("LYS", "N"), ("HIS", "N"),
         ("ALA", "C"), ("GLY", "C"), ("PRO", "C"), ("ASP", "C"), ("TYR", "C")]


@pytest.fixture(scope="module")
def ff():
    return CpHForceField(FF19SB_CONSTPH)


@pytest.fixture(scope="module")
def openmm_ff19sb():
    return app.ForceField(FF19SB)


def _family(residue, terminus):
    suffix = {"GLY": "_GLY", "PRO": "_PRO"}.get(residue, "")
    return ("NTERM" if terminus == "N" else "CTERM") + suffix


# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------

def _terminal_peptide(residue, terminus):
    """
    A residue with one free terminus: the shipped X-NME or ACE-X for alanine, glycine and proline
    (the compounds the charges were fitted on), else the shipped ACE-X-NME with a cap removed (an N
    terminus loses ACE and the amide proton; a C terminus loses NME, whose N becomes OXT at a
    carboxylate bond length).
    """
    if residue in ("ALA", "GLY", "PRO"):
        name = f"{residue}-NME.pdb" if terminus == "N" else f"ACE-{residue}.pdb"
        pdb = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", name))
        return app.Modeller(pdb.topology, pdb.positions)
    pdb = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", f"ACE-{residue}-NME.pdb"))
    x = pdb.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    topology = app.Topology()
    chain = topology.addChain()
    new, positions, extra = {}, [], []
    drop = "ACE" if terminus == "N" else "NME"
    for res in pdb.topology.residues():
        if res.name == drop:
            continue
        r = topology.addResidue(res.name, chain)
        for atom in res.atoms():
            if terminus == "N" and res.name == residue and atom.name == "H":
                continue
            new[atom.index] = topology.addAtom(atom.name, atom.element, r)
            positions.append(x[atom.index])
        if terminus == "C" and res.name == residue:
            c = next(a for a in res.atoms() if a.name == "C")
            n = next(a for a in pdb.topology.atoms() if a.residue.name == "NME" and a.name == "N")
            v = x[n.index] - x[c.index]
            oxt = topology.addAtom("OXT", app.element.oxygen, r)
            positions.append(x[c.index] + 0.125 * v / np.linalg.norm(v))
            extra.append((new[c.index], oxt))
    for a, b in pdb.topology.bonds():
        if a.index in new and b.index in new:
            topology.addBond(new[a.index], new[b.index])
    for a, b in extra:
        topology.addBond(a, b)
    return app.Modeller(topology, [mm.Vec3(*(float(v) for v in p)) for p in positions] * u.nanometer)


def _terminal_index(structure, terminus):
    residues = [r for r in structure.topology.residues() if r.name not in ("ACE", "NME")]
    return residues[0].index if terminus == "N" else residues[-1].index


def _build(ff, residue, terminus, **kwargs):
    """The builder path for one terminus: topology, positions, system, sites, builder."""
    structure = _terminal_peptide(residue, terminus)
    index = _terminal_index(structure, terminus)
    builder = ProtonationBuilder(structure, ff)
    kwargs.setdefault("relaxHydrogens", False)
    sites = builder.initializeTitrationSites([], termini=[(index, terminus)], verbose=False, **kwargs)
    topology, positions = builder.getTopology(), builder.getPositions()
    return topology, positions, ff.createSystem(topology, **SYSTEM_KWARGS), sites, builder


def _energy(system, positions):
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    ctx.setPositions(positions)
    e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    del ctx
    return e


def _bound_context(system, topology, sites, replaced=None):
    """
    The Context as CpHSimulation builds it: terms attached, exceptions bound, offsets registered.
    ``replaced``, a list, receives what attachStateDependentTerms reports.
    """
    terms = attachStateDependentTerms(system, topology, sites)
    if replaced is not None:
        replaced.append(terms)
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    bindNonbondedExceptions(nb, topology, sites)
    lambdas = ProtonationLambdas(sites)
    lambdas.register(nb)
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    lambdas.setStateVector(ctx, [s.currentState for s in sites])
    return ctx, lambdas


def _displaced(positions, seed=11, scale=0.01):
    x = np.array(u.Quantity(positions).value_in_unit(u.nanometer))
    return (x + np.random.RandomState(seed).normal(scale=scale, size=x.shape)) * u.nanometer


# ---------------------------------------------------------------------------
# The plain ff19SB forms a terminal site is at its vertices
# ---------------------------------------------------------------------------

def _charges(state, renames=None, dummies=()):
    renames = renames or {}
    return {renames.get(a.name, a.name): a.nonbondedParams.charge for a in state.atoms if a.name not in dummies}


def _plain_forms(ff, openmm_ff19sb, kind, plain=None):
    """
    ``(force field, forms)``: plain ff19SB in which each state of the terminal kind is a residue
    template with the state's charges, and per state (template, dummies, renames). An N terminus's
    charged form is its own template, the neutral one that template without H3; a C terminus's
    carboxylate is its own template, the acid that template with its proton (HXT) on OXT or on O, typed
    as ASH's carboxyl (independently of the file under test), each placement the acid with its proton
    renamed HXT. The acid on O keeps the residue's atom order (O before OXT): ff19SB's improper on the
    carboxyl carbon of an alpha-carboxylic acid is a wildcard one, whose atoms OpenMM orders by their
    place in the template, so that order is part of the form (an acid built with the oxygens' names
    swapped instead has the improper of the mirror image).
    """
    states = ff.getResidueStates(kind)
    plain = plain or app.ForceField(FF19SB)
    forms = []
    if kind.startswith("N"):
        template = plain._templates[kind]
        charged, neutral = _charges(states[0]), _charges(states[1], dummies={"H3"})
        for atom in template.atoms:
            atom.parameters["charge"] = charged[atom.name]
        kept = [a for a in template.atoms if a.name != "H3"]
        index = {a.name: i for i, a in enumerate(kept)}
        amine = app.ForceField._TemplateData(kind + "-neutral")
        for atom in kept:
            amine.addAtom(app.ForceField._TemplateAtomData(atom.name, atom.type, atom.element,
                                                           {"charge": neutral[atom.name]}))
        for i, j in template.bonds:
            a, b = template.atoms[i].name, template.atoms[j].name
            if "H3" not in (a, b):
                amine.addBond(index[a], index[b])
        for i in template.externalBonds:
            amine.addExternalBond(index[template.atoms[i].name])
        plain.registerResidueTemplate(amine)
        forms = [(kind, set(), {}), (kind + "-neutral", {"H3"}, {})]
        if len(states) == 3:                 # proline's other invertomer: H2 the dummy, H3 the real proton
            forms.append((kind + "-neutral", {"H2"}, {"H3": "H2"}))
            assert _charges(states[2], renames={"H3": "H2"}, dummies={"H2"}) == neutral
        return plain, forms
    base = kind[:-1]
    template = plain._templates[base]
    carboxylate = _charges(states[0], dummies=C_DUMMIES)
    for atom in template.atoms:
        atom.parameters["charge"] = carboxylate[atom.name]
    acid_charges = _charges(states[1], renames={"HXT1": "HXT"}, dummies=C_DUMMIES - {"HXT1"})
    swapped = {"O": "OXT", "OXT": "O"}
    ash = {a.name: a for a in openmm_ff19sb._templates["ASH"].atoms}
    for oxygen in ("OXT", "O"):
        other = swapped[oxygen]
        retype = {oxygen: ash["OD2"].type, other: ash["OD1"].type}
        # on O, O takes the hydroxyl's charge and OXT the carbonyl's
        charge = {a: acid_charges[swapped.get(a, a) if oxygen == "O" else a] for a in acid_charges}
        acid = app.ForceField._TemplateData(f"{base}-acid-{oxygen}")
        for atom in template.atoms:
            acid.addAtom(app.ForceField._TemplateAtomData(atom.name, retype.get(atom.name, atom.type), atom.element,
                                                          {"charge": charge[atom.name]}))
        acid.addAtom(app.ForceField._TemplateAtomData("HXT", ash["HD2"].type, ash["HD2"].element,
                                                      {"charge": charge["HXT"]}))
        index = {a.name: i for i, a in enumerate(acid.atoms)}
        for i, j in template.bonds:
            acid.addBond(index[template.atoms[i].name], index[template.atoms[j].name])
        acid.addBond(index[oxygen], index["HXT"])
        for i in template.externalBonds:
            acid.addExternalBond(index[template.atoms[i].name])
        plain.registerResidueTemplate(acid)
    forms = [(base, set(C_DUMMIES), {})]
    for oxygen, proton in PLACEMENTS:
        forms.append((f"{base}-acid-{oxygen}", C_DUMMIES - {proton}, {proton: "HXT"}))
    # every placement is the same acid: the shipped states agree with the one the templates are made from
    for k, (oxygen, proton) in enumerate(PLACEMENTS, start=1):
        roles = {proton: "HXT", **(swapped if oxygen == "O" else {})}
        assert _charges(states[k], renames=roles, dummies=forms[k][1]) == acid_charges, (kind, k)
    return plain, forms


def _plain_system(plain, topology, positions, residueIndex, form, others=None, **system_kwargs):
    """
    The plain system in which the terminal residue is ``form`` and each residue of ``others`` (``{index:
    form}``, the other titrated residues) is its own: dummies deleted, atoms renamed. ``system_kwargs``
    override the module's createSystem arguments.
    """
    forms = dict(others or {})
    forms[residueIndex] = form
    modeller = app.Modeller(topology, positions)
    residues = list(modeller.topology.residues())
    modeller.delete([a for i, (_, dummies, _) in forms.items() for a in residues[i].atoms() if a.name in dummies])
    residues = list(modeller.topology.residues())
    for i, (_, _, renames) in forms.items():
        for atom in residues[i].atoms():
            atom.name = renames.get(atom.name, atom.name)
    system = plain.createSystem(modeller.topology, residueTemplates={residues[i]: f[0] for i, f in forms.items()},
                                **{**SYSTEM_KWARGS, **system_kwargs})
    return system, modeller.positions, modeller.topology


def _terms_of(system, atoms, to_topology, minimum=1):
    """The bonded terms of ``system`` touching at least ``minimum`` of ``atoms``, in topology indices."""
    def plain_numbers(params):
        return tuple(v._value if isinstance(v, u.Quantity) else v for v in params)
    terms = []
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for b in range(force.getNumBonds()):
                p1, p2, *params = force.getBondParameters(b)
                if len({p1, p2} & atoms) >= minimum:
                    terms.append(("bond", (to_topology[p1], to_topology[p2]), plain_numbers(params)))
        elif isinstance(force, mm.HarmonicAngleForce):
            for a in range(force.getNumAngles()):
                p1, p2, p3, *params = force.getAngleParameters(a)
                if len({p1, p2, p3} & atoms) >= minimum:
                    terms.append(("angle", tuple(to_topology[p] for p in (p1, p2, p3)), plain_numbers(params)))
        elif isinstance(force, mm.PeriodicTorsionForce):
            for t in range(force.getNumTorsions()):
                p1, p2, p3, p4, *params = force.getTorsionParameters(t)
                if len({p1, p2, p3, p4} & atoms) >= minimum:
                    terms.append(("torsion", tuple(to_topology[p] for p in (p1, p2, p3, p4)), plain_numbers(params)))
    return terms


_CONSTPH_PLAIN = []


def _constph_plain():
    """OpenMM's own ForceField of ff19SB-constph.xml (no Protonica machinery), built once."""
    if not _CONSTPH_PLAIN:
        _CONSTPH_PLAIN.append(app.ForceField(FF19SB_CONSTPH))
    return _CONSTPH_PLAIN[0]


def _dummy_energy(plain, forms, topology, positions, residueIndex, state, others=None, **system_kwargs):
    """
    What the dummies add at a vertex: each dummy's bonded terms in the plain form of the first state in
    which it is real, and, for a C terminus, the terms OpenMM builds from ff19SB-constph.xml that couple
    two of its four protons (the HO-OH-HO angle and the OH-C-HO-HO improper on each oxygen). ``others``
    gives the other titrated residues a plain form (:func:`_plain_system`); ``system_kwargs`` the
    System's constraints, under which a dummy's bond to a constrained hydrogen is no term at all.
    """
    residue = list(topology.residues())[residueIndex]
    index_of = {a.name: a.index for a in residue.atoms()}
    sub = mm.System()
    for _ in range(topology.getNumAtoms()):
        sub.addParticle(1.0)
    forces = {"bond": mm.HarmonicBondForce(), "angle": mm.HarmonicAngleForce(), "torsion": mm.PeriodicTorsionForce()}
    for force in forces.values():
        sub.addForce(force)
    add = {"bond": forces["bond"].addBond, "angle": forces["angle"].addAngle, "torsion": forces["torsion"].addTorsion}
    for dummy in sorted(forms[state][1]):
        real = next(s for s, form in enumerate(forms) if dummy not in form[1])
        system, _, plain_topology = _plain_system(plain, topology, positions, residueIndex, forms[real], others,
                                                  **system_kwargs)
        inverse = {new: old for old, new in forms[real][2].items()}
        to_topology = {}
        for r in plain_topology.residues():
            names = {a.name: a.index for a in list(topology.residues())[r.index].atoms()}
            back = inverse if r.index == residueIndex else \
                {new: old for old, new in (others or {}).get(r.index, (None, None, {}))[2].items()}
            for atom in r.atoms():
                to_topology[atom.index] = names[back.get(atom.name, atom.name)]
        target = next(a.index for a in list(plain_topology.residues())[residueIndex].atoms()
                      if a.name == forms[real][2].get(dummy, dummy))
        for kind, atoms, params in _terms_of(system, {target}, to_topology):
            add[kind](*atoms, *params)
    if C_DUMMIES <= set(index_of):
        system = _constph_plain().createSystem(topology, **{**SYSTEM_KWARGS, **system_kwargs})
        protons = {index_of[n] for n in C_DUMMIES}
        for kind, atoms, params in _terms_of(system, protons, {i: i for i in range(topology.getNumAtoms())}, 2):
            add[kind](*atoms, *params)
    return _energy(sub, positions)


# ---------------------------------------------------------------------------
# The force field
# ---------------------------------------------------------------------------

def test_every_n_terminal_template_titrates_on_its_own_types_and_keeps_ff19sb_charges(ff, openmm_ff19sb):
    names = ["N" + r for r in STANDARD]
    assert sorted(n for n in ff.listTitratableResidues() if n.startswith("N") and len(n) == 4) == sorted(names)
    for name in names:
        template, states = ff._templates[name], ff.getResidueStates(name)
        native = openmm_ff19sb._templates[name]
        assert [(a.name, a.type, a.parameters["charge"]) for a in template.atoms] == \
            [(a.name, a.type, a.parameters["charge"]) for a in native.atoms]
        assert ff.getResidueFamily(name) == _family(name[1:], "N")
        assert not ff.statesChangeAtomTypes(name)
        amine = sum(a.name in ("H1", "H2", "H3") for a in native.atoms)
        # a secondary amine (proline) has a second neutral state, its other nitrogen invertomer
        dummies = ["H3"] if amine == 3 else ["H3", "H2"]
        assert [s.protonCount for s in states] == [amine] + [amine - 1] * len(dummies)
        for state in states:
            assert [(a.name, a.atomType) for a in state.atoms] == [(a.name, a.type) for a in native.atoms]
        assert all(a.nonbondedParams.charge != 0.0 for a in states[0].atoms if a.name.startswith("H"))
        first = {a.name: a.nonbondedParams.charge for a in states[1].atoms}
        for state, dummy in zip(states[1:], dummies):
            atom = next(a for a in state.atoms if a.name == dummy)
            assert atom.nonbondedParams.charge == 0.0 and atom.nonbondedParams.epsilon == 0.0
            these = {a.name: a.nonbondedParams.charge for a in state.atoms}
            swap = {"H2": "H3", "H3": "H2"} if dummy == "H2" else {}
            assert {swap.get(n, n): q for n, q in these.items()} == first      # the same neutral form
        total = round(sum(float(a.parameters["charge"]) for a in native.atoms))
        for s, state in enumerate(states):
            want = total if s == 0 else total - 1
            assert sum(a.nonbondedParams.charge for a in state.atoms) == pytest.approx(want, abs=1e-9)


def test_every_c_terminal_template_has_a_four_placement_template(ff, openmm_ff19sb):
    names = ["C" + r + "4" for r in STANDARD if r != "CYX"]
    assert sorted(n for n in ff.listTitratableResidues() if n.startswith("C") and n.endswith("4")) == sorted(names)
    assert "CCYX4" not in ff._templates and "CHYP4" not in ff._templates
    ash = {a.name: a.type for a in openmm_ff19sb._templates["ASH"].atoms}
    for name in names:
        base = openmm_ff19sb._templates[name[:-1]]
        states = ff.getResidueStates(name)
        assert ff.getResidueFamily(name) == _family(name[1:-1], "C")
        assert [s.protonCount for s in states] == [0, 1, 1, 1, 1]
        types = [{a.name: a.atomType for a in s.atoms} for s in states]
        base_types = {a.name: a.type for a in base.atoms}
        assert {n: t for n, t in types[0].items() if n not in C_DUMMIES} == base_types
        for k, (oxygen, proton) in enumerate(PLACEMENTS, start=1):
            other = "O" if oxygen == "OXT" else "OXT"
            assert (types[k][oxygen], types[k][other], types[k][proton]) == (ash["OD2"], ash["OD1"], ash["HD2"])
            assert {n: t for n, t in types[k].items() if n not in C_DUMMIES | {"O", "OXT"}} == \
                {n: t for n, t in base_types.items() if n not in ("O", "OXT")}
        total = round(sum(float(a.parameters["charge"]) for a in base.atoms))
        for s, state in enumerate(states):
            assert sum(a.nonbondedParams.charge for a in state.atoms) == pytest.approx(total + (s > 0), abs=1e-9)
            real = {a.name for a in state.atoms if a.name in C_DUMMIES and a.nonbondedParams.charge != 0.0}
            assert real == (set() if s == 0 else {PLACEMENTS[s - 1][1]})
        # the template is the carboxylate's charges with both oxygens typed as hydroxyls
        template = {a.name: a for a in ff._templates[name].atoms}
        assert {template[n].type for n in ("O", "OXT")} == {ash["OD2"]}
        assert all(template[n].parameters["charge"] == 0.0 for n in C_DUMMIES)


def test_the_families_hold_their_switching_atoms_and_the_generic_main_chain(ff, openmm_ff19sb):
    main_chain = {}
    for name in ff.listTitratableResidues():
        family = ff.getResidueFamily(name)
        if family is None:
            continue
        states = ff.getResidueStates(name)
        charges = [{a.name: a.nonbondedParams.charge for a in s.atoms} for s in states]
        fixed = set(charges[0]) - SWITCHING[family]
        assert all(c[a] == charges[0][a] for c in charges[1:] for a in fixed), name
        assert any(charges[1][a] != charges[0][a] for a in SWITCHING[family] - C_DUMMIES), name
        if family in ("NTERM", "CTERM"):
            terminus = family[0]
            chain = tuple(tuple(c[a] for a in MAIN_CHAIN[terminus]) for c in charges)
            if terminus == "C":                               # with the acid's proton on each placement
                chain += tuple(charges[k][proton] for k, (_, proton) in enumerate(PLACEMENTS, start=1))
            assert main_chain.setdefault(family, chain) == chain, name
            native = {a.name: a.parameters["charge"] for a in openmm_ff19sb._templates[name.rstrip("4")].atoms}
            template = openmm_ff19sb._templates[name.rstrip("4")]
            cb = next(i for i, a in enumerate(template.atoms) if a.name == "CB")
            group = {"CB"} | {template.atoms[j if i == cb else i].name for i, j in template.bonds
                              if cb in (i, j) and template.atoms[j if i == cb else i].element.symbol == "H"}
            side = set(native) - set(MAIN_CHAIN[terminus]) - group
            assert all(charges[0][a] == pytest.approx(native[a], abs=1e-12) for a in side), name
            # what keeps the residue integral sits on CB's group, and is small
            residual = sum(charges[0][a] - native[a] for a in group)
            assert abs(residual) < 0.2, (name, residual)


def test_a_chain_of_plain_termini_builds_openmms_system(openmm_ff19sb):
    # every N- and C-terminal template, each a one-residue chain's end next to NME or ACE: the constant-pH
    # file builds the same System as OpenMM's ff19SB (the four-placement templates match no plain terminus)
    topology = app.Topology()
    for residue in STANDARD + ["HYP"]:
        for terminus in ("N", "C"):
            name = ("N" if terminus == "N" else "C") + residue
            if name not in openmm_ff19sb._templates:
                continue
            chain = topology.addChain()
            by_residue = []
            for label in ([name, "NME"] if terminus == "N" else ["ACE", name]):
                template = openmm_ff19sb._templates[label]
                r = topology.addResidue(label, chain)
                atoms = {a.name: topology.addAtom(a.name, openmm_ff19sb._atomTypes[a.type].element, r)
                         for a in template.atoms}
                for i, j in template.bonds:
                    topology.addBond(atoms[template.atoms[i].name], atoms[template.atoms[j].name])
                by_residue.append(atoms)
            topology.addBond(by_residue[0]["C"], by_residue[1]["N"])
    cyx = [a for a in topology.atoms() if a.residue.name in ("NCYX", "CCYX") and a.name == "SG"]
    topology.addBond(cyx[0], cyx[1])
    expected = mm.XmlSerializer.serialize(openmm_ff19sb.createSystem(topology, **SYSTEM_KWARGS))
    assert mm.XmlSerializer.serialize(app.ForceField(FF19SB_CONSTPH).createSystem(topology, **SYSTEM_KWARGS)) == expected


# ---------------------------------------------------------------------------
# The builder
# ---------------------------------------------------------------------------

def test_the_builder_finds_the_termini_it_can_titrate(ff):
    for residue, terminus in CASES:
        structure = _terminal_peptide(residue, terminus)
        builder = ProtonationBuilder(structure, ff)
        assert builder.findTitratableTermini() == [(_terminal_index(structure, terminus), terminus)]
        assert builder.titratableResidues == []
    # capped residues have no terminus; amber10-constph.xml titrates none
    capped = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", "ACE-LYS-NME.pdb"))
    assert ProtonationBuilder(capped, ff).findTitratableTermini() == []
    with pytest.warns(UserWarning, match="chain end"):
        assert ProtonationBuilder(_terminal_peptide("LYS", "N"), CpHForceField(CONSTPH_XML)).findTitratableTermini() == []


def test_a_c_terminus_needs_its_oxt_and_cystine_has_none(ff):
    structure = _terminal_peptide("ALA", "C")
    structure.delete([a for a in structure.topology.atoms() if a.name == "OXT"])
    assert ProtonationBuilder(structure, ff).findTitratableTermini() == []
    # two C-terminal cysteines bonded through their SG: CCYX has no four-placement template
    first, second = _terminal_peptide("CYS", "C"), _terminal_peptide("CYS", "C")
    shifted = [mm.Vec3(p.x + 0.4, p.y, p.z) for p in second.positions.value_in_unit(u.nanometer)] * u.nanometer
    first.add(second.topology, shifted)
    sg = [a for a in first.topology.atoms() if a.name == "SG"]
    first.topology.addBond(sg[0], sg[1])
    with pytest.warns(UserWarning):
        assert ProtonationBuilder(first, ff).findTitratableTermini() == []


def test_the_builder_names_the_atoms_as_the_template_and_adds_the_dummies(ff):
    topology, positions, system, sites, builder = _build(ff, "LYS", "N")
    residue = list(topology.residues())[0]
    assert {"H1", "H2", "H3"} <= {a.name for a in residue.atoms()} and "H" not in {a.name for a in residue.atoms()}
    assert (sites[0].residueName, sites[0].family, sites[0].referenceKey) == ("NLYS", "NTERM", "NTERM")
    assert sorted(sites[0].getTitratableHydrogens()) == ["H3"]
    topology, positions, system, sites, builder = _build(ff, "ALA", "C")
    residue = list(topology.residues())[1]
    atoms = {a.name: a.index for a in residue.atoms()}
    assert (sites[0].residueName, sites[0].referenceKey) == ("CALA4", "CTERM")
    assert sorted(sites[0].getTitratableHydrogens()) == sorted(C_DUMMIES)
    assert [t.name for t in ff.getMatchingTemplates(topology)] == ["ACE", "CALA4"]
    x = positions.value_in_unit(u.nanometer)
    for oxygen, (cis, trans) in (("O", ("HO2", "HO1")), ("OXT", ("HXT2", "HXT1"))):
        for proton, want in ((cis, 0.0), (trans, 180.0)):
            angle = _dihedral_deg(*(x[atoms[n]] for n in ("CA", "C", oxygen, proton)))
            assert abs((angle - want + 180.0) % 360.0 - 180.0) < 1.0, (proton, angle)
            assert np.linalg.norm(np.asarray(x[atoms[oxygen]]) - np.asarray(x[atoms[proton]])) == \
                pytest.approx(0.096, abs=1e-5)                       # placed to the micrometre of a nm
    bonded = {frozenset((a.name, b.name)) for a, b in topology.bonds() if a.residue is residue and b.residue is residue}
    assert {frozenset((o, h)) for o, h in PLACEMENTS} <= bonded


def test_a_second_build_keeps_the_dummies_and_replaces_a_stray_proton(ff, tmp_path):
    topology, positions, system, sites, builder = _build(ff, "GLY", "C", relaxHydrogens=True)
    path = tmp_path / "built.pdb"
    builder.writePDB(str(path))
    again = ProtonationBuilder(app.PDBFile(str(path)), ff)
    index = _terminal_index(again.modeller, "C")
    sites_again = again.initializeTitrationSites([], termini=[(index, "C")], relaxHydrogens=False, verbose=False)
    before = {a.name: positions[a.index] for a in list(topology.residues())[index].atoms()}
    after_topology, after = again.getTopology(), again.getPositions()
    residue = list(after_topology.residues())[index]
    assert {a.name for a in residue.atoms()} == set(before)
    for atom in residue.atoms():
        assert np.allclose(after[atom.index].value_in_unit(u.nanometer), before[atom.name].value_in_unit(u.nanometer),
                           atol=1e-3)                                    # PDB precision
    assert sites_again[0].residueName == "CGLY4"
    # an acid proton of another name, as a neutral C terminus may arrive, makes way for the dummies
    builder = ProtonationBuilder(_with_acid_proton(_terminal_peptide("ALA", "C")), ff)
    sites = builder.initializeTitrationSites([], termini=[(1, "C")], relaxHydrogens=False, verbose=False)
    names = {a.name for a in list(builder.getTopology().residues())[1].atoms()}
    assert "HXT" not in names and C_DUMMIES <= names and sites[0].residueName == "CALA4"


def _with_acid_proton(structure):
    """``structure`` (ACE-X) with HXT on X's OXT, as a neutral C terminus may arrive."""
    topology = app.Topology()
    chain = topology.addChain()
    new, positions = {}, []
    x = structure.positions.value_in_unit(u.nanometer)
    extra = None
    for residue in structure.topology.residues():
        r = topology.addResidue(residue.name, chain)
        for atom in residue.atoms():
            new[atom.index] = topology.addAtom(atom.name, atom.element, r)
            positions.append(x[atom.index])
            if atom.name == "OXT":
                extra = (new[atom.index], topology.addAtom("HXT", app.element.hydrogen, r))
                positions.append(x[atom.index] + mm.Vec3(0.0, 0.0, 0.097))
    for a, b in structure.topology.bonds():
        topology.addBond(new[a.index], new[b.index])
    topology.addBond(*extra)
    return app.Modeller(topology, positions * u.nanometer)


def test_a_c_terminus_is_found_by_its_second_oxygen_and_named_by_its_template(ff):
    # oxygens named OT1/OT2 (CHARMM), in a topology built without PDBFile, which would rename them
    structure = _terminal_peptide("ALA", "C")
    for atom in structure.topology.atoms():
        atom.name = {"O": "OT1", "OXT": "OT2"}.get(atom.name, atom.name) if atom.residue.name == "ALA" else atom.name
    builder = ProtonationBuilder(structure, ff)
    assert builder.findTitratableTermini() == [(1, "C")]
    sites = builder.initializeTitrationSites([], termini=[(1, "C")], relaxHydrogens=False, verbose=False)
    assert {"O", "OXT"} | C_DUMMIES <= {a.name for a in list(builder.getTopology().residues())[1].atoms()}
    # and with an acid proton on OT2, as a neutral CHARMM C terminus arrives: it makes way for the dummies
    structure = _with_acid_proton(_terminal_peptide("ALA", "C"))
    for atom in structure.topology.atoms():
        if atom.residue.name == "ALA":
            atom.name = {"O": "OT1", "OXT": "OT2", "HXT": "HT2"}.get(atom.name, atom.name)
    builder = ProtonationBuilder(structure, ff)
    sites = builder.initializeTitrationSites([], termini=[(1, "C")], relaxHydrogens=False, verbose=False)
    names = {a.name for a in list(builder.getTopology().residues())[1].atoms()}
    assert "HT2" not in names and C_DUMMIES <= names and sites[0].residueName == "CALA4"
    # without the second oxygen, the refusal says so
    structure = _terminal_peptide("ALA", "C")
    structure.delete([a for a in structure.topology.atoms() if a.name == "OXT"])
    builder = ProtonationBuilder(structure, ff)
    with pytest.raises(ValueError, match="OXT"):
        builder.initializeTitrationSites([], termini=[(1, "C")], verbose=False)


def test_unfixed_c_terminal_dummies_in_the_wrong_basin_are_reported(ff, tmp_path):
    topology, positions, system, sites, builder = _build(ff, "ALA", "C")
    atoms = {a.name: a.index for a in list(topology.residues())[1].atoms()}
    x = list(positions.value_in_unit(u.nanometer))
    x[atoms["HO1"]], x[atoms["HO2"]] = x[atoms["HO2"]], x[atoms["HO1"]]      # HO1 and HO2 trade places
    path = tmp_path / "swapped.pdb"
    with open(path, "w") as fh:
        app.PDBFile.writeFile(topology, x * u.nanometer, fh)
    again = ProtonationBuilder(app.PDBFile(str(path)), ff)
    with pytest.warns(UserWarning, match="cis/trans"):
        again.initializeTitrationSites([], termini=[(1, "C")], autoFixH=False, relaxHydrogens=False, verbose=False)


def test_a_c_terminus_not_titrated_loses_the_dummies_of_an_earlier_build(ff, openmm_ff19sb, tmp_path):
    # a structure written by the builder and read back carries the dummies; left untitrated, the C
    # terminus must be ff19SB's own (CALA), not the four-placement template
    topology, positions, system, sites, builder = _build(ff, "ALA", "C")
    path = tmp_path / "built.pdb"
    builder.writePDB(str(path))
    again = ProtonationBuilder(app.PDBFile(str(path)), ff)
    with pytest.warns(UserWarning, match="dummy protons"):
        assert again.initializeTitrationSites([], verbose=False) == []
    topology = again.getTopology()
    assert not C_DUMMIES & {a.name for a in topology.atoms()}
    assert [t.name for t in ff.getMatchingTemplates(topology)] == ["ACE", "CALA"]
    assert mm.XmlSerializer.serialize(ff.createSystem(topology, **SYSTEM_KWARGS)) == \
        mm.XmlSerializer.serialize(openmm_ff19sb.createSystem(topology, **SYSTEM_KWARGS))


def test_the_builder_refuses_two_sites_on_one_residue_and_unknown_termini(ff):
    builder = ProtonationBuilder(_terminal_peptide("ALA", "N"), ff)
    with pytest.raises(ValueError, match="not chain termini"):
        builder.initializeTitrationSites([], termini=[(0, "C")], verbose=False)
    with pytest.raises(ValueError, match="Duplicate termini"):
        builder.initializeTitrationSites([], termini=[(0, "N"), (0, "N")], verbose=False)
    # a one-residue chain: both termini on one residue, left out of the list and refused together
    pdb = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", "ACE-ALA.pdb"))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.delete([r for r in modeller.topology.residues() if r.name == "ACE"])
    builder = ProtonationBuilder(modeller, ff)
    with pytest.warns(UserWarning, match="one-residue chains"):
        assert builder.findTitratableTermini() == []
    with pytest.raises(ValueError, match="two titration sites"):
        builder.initializeTitrationSites([], termini=[(0, "N"), (0, "C")], verbose=False)
    # the side chain of a terminal residue
    with pytest.warns(UserWarning, match="chain end"):
        builder = ProtonationBuilder(_terminal_peptide("LYS", "N"), ff)
    with pytest.raises(ValueError, match="chain-terminal"):
        builder.initializeTitrationSites([0], termini=[(0, "N")], verbose=False)


# ---------------------------------------------------------------------------
# The vertices
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("residue, terminus", CASES)
def test_vertices_reproduce_the_plain_ff19sb_forms(ff, openmm_ff19sb, residue, terminus):
    topology, positions, system, sites, _ = _build(ff, residue, terminus)
    kind = sites[0].residueName
    index = sites[0].residueIndex
    plain, forms = _plain_forms(ff, openmm_ff19sb, kind)
    ctx, lambdas = _bound_context(system, topology, sites)
    for state in range(len(forms)):
        lambdas.setState(ctx, 0, state)
        for x in (positions, _displaced(positions)):
            ctx.setPositions(x)
            e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            plain_system, plain_positions, _ = _plain_system(plain, topology, x, index, forms[state])
            e_plain = _energy(plain_system, plain_positions)
            e_dummy = _dummy_energy(plain, forms, topology, x, index, state)
            assert e_alch == pytest.approx(e_plain + e_dummy, abs=1e-6), (kind, state, e_alch, e_plain, e_dummy)


def _dipeptide(first=0):
    """
    Two neighbouring residues of lysozyme (examples/anniversary_hewl/4LYT_cphmd.pdb), the second given
    an OXT where the next residue's N was, in the PDB's atom order: from the first, Lys1-Val2, a chain
    whose N terminus (NLYS) and C terminus (CVAL4) are neighbours.
    """
    path = os.path.join(os.path.dirname(str(DATA_DIR)), "..", "examples", "anniversary_hewl", "4LYT_cphmd.pdb")
    pdb = app.PDBFile(path)
    residues = list(pdb.topology.residues())[first:first + 3]
    x = pdb.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    topology = app.Topology()
    chain = topology.addChain()
    new, positions = {}, []
    for residue in residues[:2]:
        r = topology.addResidue(residue.name, chain)
        for atom in residue.atoms():
            new[atom.index] = topology.addAtom(atom.name, atom.element, r)
            positions.append(x[atom.index])
    c = next(a for a in residues[1].atoms() if a.name == "C")
    n = next(a for a in residues[2].atoms() if a.name == "N")
    v = x[n.index] - x[c.index]
    oxt = topology.addAtom("OXT", app.element.oxygen, r)
    positions.append(x[c.index] + 0.125 * v / np.linalg.norm(v))
    for a, b in pdb.topology.bonds():
        if a.index in new and b.index in new:
            topology.addBond(new[a.index], new[b.index])
    topology.addBond(new[c.index], oxt)
    return app.Modeller(topology, [mm.Vec3(*(float(v) for v in p)) for p in positions] * u.nanometer)


@pytest.mark.skipif(not os.path.exists(os.path.join(os.path.dirname(str(DATA_DIR)), "..", "examples", "anniversary_hewl",
                                                    "4LYT_cphmd.pdb")), reason="lysozyme structure not available")
def test_neighbouring_termini_reproduce_every_combination(ff, openmm_ff19sb):
    # the two termini of a dipeptide share a scaled 1-4 pair whose atoms both switch, CA(1)-CA(2): every
    # combination of their states is the plain forms plus the dummies, which needs the cross-site term
    with pytest.warns(UserWarning, match="chain end"):
        builder = ProtonationBuilder(_dipeptide(), ff)
    assert builder.findTitratableTermini() == [(0, "N"), (1, "C")]
    sites = builder.initializeTitrationSites([], termini=[(0, "N"), (1, "C")], relaxHydrogens=False,
                                             verbose=False)
    topology, positions = builder.getTopology(), builder.getPositions()
    assert [s.residueName for s in sites] == ["NLYS", "CVAL4"]
    system = ff.createSystem(topology, **SYSTEM_KWARGS)
    replaced = []
    ctx, lambdas = _bound_context(system, topology, sites, replaced)
    pairs = replaced[0].crossSite.get((0, 1), [])
    assert len(replaced[0].crossSiteForces) == 1 and len(pairs) == 1
    plain, n_forms = _plain_forms(ff, openmm_ff19sb, "NLYS")
    plain, c_forms = _plain_forms(ff, openmm_ff19sb, "CVAL4", plain)
    for n_state in range(2):
        for c_state in range(5):
            lambdas.setStateVector(ctx, [n_state, c_state])
            for x in (positions, _displaced(positions)):
                ctx.setPositions(x)
                e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                modeller = app.Modeller(topology, x)
                for index, (template, dummies, renames) in ((0, n_forms[n_state]), (1, c_forms[c_state])):
                    residue = list(modeller.topology.residues())[index]
                    modeller.delete([a for a in residue.atoms() if a.name in dummies])
                residues = list(modeller.topology.residues())
                for index, (template, dummies, renames) in ((0, n_forms[n_state]), (1, c_forms[c_state])):
                    for atom in residues[index].atoms():
                        atom.name = renames.get(atom.name, atom.name)
                plain_system = plain.createSystem(modeller.topology, residueTemplates={
                    residues[0]: n_forms[n_state][0], residues[1]: c_forms[c_state][0]}, **SYSTEM_KWARGS)
                e_plain = _energy(plain_system, modeller.positions)
                e_dummy = (_dummy_energy(plain, n_forms, topology, x, 0, n_state, {1: c_forms[0]})
                           + _dummy_energy(plain, c_forms, topology, x, 1, c_state, {0: n_forms[0]}))
                assert e_alch == pytest.approx(e_plain + e_dummy, abs=1e-6), (n_state, c_state, e_alch,
                                                                              e_plain + e_dummy)


@pytest.mark.skipif(not os.path.exists(os.path.join(os.path.dirname(str(DATA_DIR)), "..", "examples", "anniversary_hewl",
                                                    "4LYT_cphmd.pdb")), reason="lysozyme structure not available")
@pytest.mark.parametrize("first", [18, 1])               # lysozyme's Asn19-Tyr20 and Val2-Phe3
def test_a_c_terminus_in_the_pdbs_atom_order_reproduces_the_forms(ff, openmm_ff19sb, first):
    # OpenMM orders a wildcard improper's outer atoms by the residue's atom order, here the PDB's and not
    # the template's: the aromatic ring's impropers stay as OpenMM builds them for this residue
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # Tyr20 is at the chain end
        builder = ProtonationBuilder(_dipeptide(first), ff)
    sites = builder.initializeTitrationSites([], termini=[(1, "C")], relaxHydrogens=False, verbose=False)
    topology, positions = builder.getTopology(), builder.getPositions()
    assert sites[0].residueName == {18: "CTYR4", 1: "CPHE4"}[first]
    order = [a.name for a in list(topology.residues())[1].atoms()]
    assert order != [a.get("name") for a in ff._residue_elements[sites[0].residueName].findall("Atom")]
    system = ff.createSystem(topology, **SYSTEM_KWARGS)
    ctx, lambdas = _bound_context(system, topology, sites)
    plain, forms = _plain_forms(ff, openmm_ff19sb, sites[0].residueName)
    for state in range(len(forms)):
        lambdas.setState(ctx, 0, state)
        for x in (positions, _displaced(positions)):
            ctx.setPositions(x)
            e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            plain_system, plain_positions, _ = _plain_system(plain, topology, x, 1, forms[state])
            e_plain = _energy(plain_system, plain_positions)
            e_dummy = _dummy_energy(plain, forms, topology, x, 1, state)
            assert e_alch == pytest.approx(e_plain + e_dummy, abs=1e-6), (state, e_alch, e_plain + e_dummy)


@pytest.mark.parametrize("residue, terminus", [("ALA", "N"), ("PRO", "C")])
def test_solvated_pme_vertices_match_the_forms(ff, openmm_ff19sb, residue, terminus):
    structure = _terminal_peptide(residue, terminus)
    index = _terminal_index(structure, terminus)
    water = CpHForceField(FF19SB_CONSTPH, "amber14/tip3p.xml")
    builder = ProtonationBuilder(structure, water)
    sites = builder.initializeTitrationSites([], termini=[(index, terminus)], relaxHydrogens=False, verbose=False)
    modeller = app.Modeller(builder.getTopology(), builder.getPositions())
    modeller.addSolvent(water, model="tip3p", padding=0.8 * u.nanometer, neutralize=False)
    kwargs = dict(nonbondedMethod=app.PME, nonbondedCutoff=0.8 * u.nanometer, constraints=None, rigidWater=False,
                  ewaldErrorTolerance=1e-6, useDispersionCorrection=False)
    system = water.createSystem(modeller.topology, **kwargs)
    ctx, lambdas = _bound_context(system, modeller.topology, sites)
    plain, forms = _plain_forms(ff, openmm_ff19sb, sites[0].residueName)
    plain.loadFile("amber14/tip3p.xml")
    for state in range(len(forms)):
        lambdas.setState(ctx, 0, state)
        ctx.setPositions(modeller.positions)
        e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        template, dummies, renames = forms[state]
        m = app.Modeller(modeller.topology, modeller.positions)
        residue_ = list(m.topology.residues())[index]
        m.delete([a for a in residue_.atoms() if a.name in dummies])
        residue_ = list(m.topology.residues())[index]
        for atom in residue_.atoms():
            atom.name = renames.get(atom.name, atom.name)
        plain_system = plain.createSystem(m.topology, residueTemplates={residue_: template}, **kwargs)
        e_plain = _energy(plain_system, m.positions)
        e_dummy = _dummy_energy(plain, forms, builder.getTopology(), builder.getPositions(), index, state)
        assert e_alch == pytest.approx(e_plain + e_dummy, abs=2e-3), (state, e_alch, e_plain, e_dummy)


# ---------------------------------------------------------------------------
# pKa, reference energies, bookkeeping
# ---------------------------------------------------------------------------

def _two_termini(ff):
    """ALA-NME and ACE-GLY side by side, both termini titrated: topology, positions, system, sites."""
    n_terminal, c_terminal = _terminal_peptide("ALA", "N"), _terminal_peptide("GLY", "C")
    shifted = [mm.Vec3(p.x + 1.5, p.y, p.z) for p in c_terminal.positions.value_in_unit(u.nanometer)] * u.nanometer
    n_terminal.add(c_terminal.topology, shifted)
    builder = ProtonationBuilder(n_terminal, ff)
    termini = builder.findTitratableTermini()
    assert termini == [(0, "N"), (3, "C")]
    sites = builder.initializeTitrationSites([], termini=termini, relaxHydrogens=False, verbose=False)
    topology, positions = builder.getTopology(), builder.getPositions()
    return topology, positions, ff.createSystem(topology, **SYSTEM_KWARGS), sites


def _gref(values):
    return {"metadata": {"units": "kJ/mol"}, "residues": {k: {"default": v} for k, v in values.items()}}


def test_the_pka_and_the_reference_energy_are_the_familys(ff):
    topology, positions, system, sites = _two_termini(ff)
    assert [s.referenceKey for s in sites] == ["NTERM", "CTERM_GLY"]
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0),
                        referenceEnergies=_gref({"NTERM": 11.0, "CTERM_GLY": -7.0}))
    n_site, c_site = sim.titration.titrationData.titrationSites
    assert [s.macrostate for s in n_site.protonationStates] == [(8.0,), ()]
    assert [s.macrostate for s in c_site.protonationStates] == [(), (3.67,), (3.67,), (3.67,), (3.67,)]
    rt = (u.MOLAR_GAS_CONSTANT_R * 300 * u.kelvin).in_units_of(u.kilojoule_per_mole)
    # a map keyed by the residue templates has nothing for the family
    with pytest.raises(ValueError, match="No reference energy defined for NTERM"):
        protonationBias(Proposal([0], [0], [1]), [n_site, c_site], sim.titration.pKaMap,
                         _gref({"NALA": 0.0, "CGLY4": 0.0}), 7.0, rt)
    # deprotonating the amine: nu = -1 for H3, so -(ln10 RT (pH - 8.0) + 11.0)
    bias = protonationBias(Proposal([0], [0], [1]), [n_site, c_site], sim.titration.pKaMap,
                            sim.titration.grefMap, 9.0, rt)
    assert bias.value_in_unit(u.kilojoule_per_mole) == pytest.approx(
        -(np.log(10) * rt.value_in_unit(u.kilojoule_per_mole) * (9.0 - 8.0) + 11.0))
    # protonating the carboxylate on any placement: nu = +1, so ln10 RT (pH - 3.67) - 7.0
    for k in range(1, 5):
        bias = protonationBias(Proposal([1], [0], [k]), [n_site, c_site], sim.titration.pKaMap,
                                sim.titration.grefMap, 3.0, rt)
        assert bias.value_in_unit(u.kilojoule_per_mole) == pytest.approx(
            np.log(10) * rt.value_in_unit(u.kilojoule_per_mole) * (3.0 - 3.67) - 7.0)


def test_the_neutral_n_terminal_proline_is_one_macrostate_of_two_invertomers(ff):
    from protonica.calibration import channelMicrostates
    from protonica.titration import assignMacrostates
    import json
    topology, positions, system, sites, _ = _build(ff, "PRO", "N")
    site = sites[0]
    assert site.residueName == "NPRO" and site.referenceKey == "NTERM_PRO"
    assert sorted(site.getTitratableHydrogens()) == ["H2", "H3"]
    with open(os.path.join(str(DATA_DIR), "pKa.json")) as fh:
        assignMacrostates(sites, json.load(fh))
    assert [s.macrostate for s in site.protonationStates] == [(8.0, 8.0), (8.0,), (8.0,)]
    # both invertomers are deprotonations of the same channel
    rt = (u.MOLAR_GAS_CONSTANT_R * 300 * u.kelvin).in_units_of(u.kilojoule_per_mole)
    with open(os.path.join(str(DATA_DIR), "pKa.json")) as fh:
        pka = json.load(fh)
    biases = [protonationBias(Proposal([0], [0], [k]), sites, pka, _gref({"NTERM_PRO": 5.0}), 9.0, rt)
              .value_in_unit(u.kilojoule_per_mole) for k in (1, 2)]
    assert biases[0] == pytest.approx(biases[1])
    assert protonationBias(Proposal([0], [1], [2]), sites, pka, _gref({"NTERM_PRO": 5.0}), 9.0, rt) \
        .value_in_unit(u.kilojoule_per_mole) == pytest.approx(0.0)
    # channelMicrostates' (protonated states, deprotonated state) form cannot hold two deprotonated
    # microstates: it points to channelEdges, which can
    with pytest.raises(NotImplementedError, match="channelEdges"):
        channelMicrostates(site, "default")
    topology, positions, system, sites, _ = _build(ff, "ALA", "C")
    assert channelMicrostates(sites[0], "default") == ([1, 2, 3, 4], 0)
    topology, positions, system, sites, _ = _build(ff, "ALA", "N")
    assert channelMicrostates(sites[0], "default") == ([0], 1)


@pytest.mark.stochastic
@pytest.mark.parametrize("dg", [(30.0, 34.0), (30.0, 30.0), (30.0, 45.0)])
def test_the_deprotonated_side_reference_titrates_the_proline_amine_at_its_pka(ff, dg):
    """END-TO-END contract for a channel with two DEPROTONATED microstates, the deprotonated-side
    counterpart of test_moves' half-protonation test: charging free energies of the two invertomer
    edges -> combineChannel(side="deprotonated") -> the real SingleSiteMove kernel with
    assignMacrostates and protonationBias at pH = pKa -> the protonated macrostate at 50/50 and the
    invertomers within the neutral one in their own Boltzmann ratio. The protonated-side formula would
    be off by +0.26 and +2.0 pKa in the first and last case."""
    import json
    from protonica.calibration import combineChannel
    from protonica.moves import SingleSiteMove
    from protonica.titration import assignMacrostates
    from protonica.titration_data import TitrationData, TitrationSite
    random.seed(11)
    temperature = 298.15
    kt = 8.31446261815324e-3 * temperature
    site = TitrationSite(residueIndex=0, residueName="NPRO", protonationStates=ff.getResidueStates("NPRO"),
                         currentState=0, family=ff.getResidueFamily("NPRO"))
    with open(os.path.join(str(DATA_DIR), "pKa.json")) as fh:
        pKaMap = json.load(fh)
    assignMacrostates([site], pKaMap)
    pka = pKaMap["residues"][site.referenceKey]["default"]
    reference, _std, weights = combineChannel(list(dg), [0.0, 0.0], temperature, "deprotonated")
    gref = _gref({site.referenceKey: reference})
    free_energy = [0.0, dg[0], dg[1]]                  # G(protonated) = 0; dg = G(invertomer) - G(protonated)
    rt = kt * u.kilojoule_per_mole
    data = TitrationData([site])
    counts = [0, 0, 0]
    for _ in range(200_000):
        proposal = SingleSiteMove.propose(data, 0)
        if not proposal.isNull:
            bias = protonationBias(proposal, [site], pKaMap, gref, pka, rt).value_in_unit(u.kilojoule_per_mole)
            work = free_energy[proposal.newStates[0]] - free_energy[proposal.oldStates[0]]
            log_accept = -(work + bias) / kt + (proposal.logQRev - proposal.logQFwd)
            if log_accept >= 0.0 or math.log(random.random()) < log_accept:
                site.currentState = proposal.newStates[0]
        counts[site.currentState] += 1
    total = sum(counts)
    assert counts[0] / total == pytest.approx(0.5, abs=0.015)
    assert counts[1] / max(1, counts[1] + counts[2]) == pytest.approx(weights[0], abs=0.02)


@pytest.mark.stochastic
def test_the_sampler_reaches_the_proline_invertomers_in_their_proportions(ff):
    # instantaneous switches at a fixed geometry: the chain samples exp(-(E_k + B_k)/kT) / g_k, g_k the
    # number of microstates of state k's macrostate (1 charged, 2 neutral), the carboxylates' convention
    random.seed(7)                                          # the build: Modeller places the hydrogens
    topology, positions, system, sites, _ = _build(ff, "PRO", "N")
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0),
                        engine=NCMCEngine(perturbationSteps=1, propagationSteps=0),
                        referenceEnergies=_gref({"NTERM_PRO": 0.0}), seed=7)
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 2)
    rt = (u.MOLAR_GAS_CONSTANT_R * sim.temperature).value_in_unit(u.kilojoule_per_mole)

    def energy(k):
        sim.protonation.setStateVector([k])
        return sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    e = np.array([energy(k) for k in range(3)])
    ph = 8.0
    g_ref = (e[1] - e[0]) - 0.3 * rt                 # the first invertomer 0.3 kT above the charged amine
    sim.titration.grefMap["residues"]["NTERM_PRO"]["default"] = g_ref
    bias = np.array([0.0, -g_ref, -g_ref])
    weights = np.exp(-(e + bias - (e + bias).min()) / rt) / np.array([1, 2, 2])
    expected = weights / weights.sum()
    sim.protonation.setStateVector([0])
    sim.pH = ph
    counts = np.zeros(3)
    for _ in range(4000):
        sim.titrate()
        counts[sim.protonation.getStateVector()[0]] += 1
    assert counts / counts.sum() == pytest.approx(expected, abs=0.035), (counts / counts.sum(), expected)
    assert min(counts) > 0


def test_bookkeeping_stays_consistent_through_the_moves(ff):
    # instantaneous switches at a fixed geometry (no MD between them), with reference energies that make
    # deprotonating the amine and the syn acid on OXT cost kT ln 2: those deprotonations are accepted half
    # the time and the reverse protonations always (the other placements sit higher), so both sites flip
    # back and forth, and the globals follow the states
    random.seed(20261219)                                   # the build: Modeller places the hydrogens
    topology, positions, system, sites = _two_termini(ff)
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0),
                        engine=NCMCEngine(perturbationSteps=1, propagationSteps=0),
                        referenceEnergies=_gref({"NTERM": 0.0, "CTERM_GLY": 0.0}), seed=20261219)
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 2)
    lambdas = sim._lambdas
    rt = (u.MOLAR_GAS_CONSTANT_R * sim.temperature).value_in_unit(u.kilojoule_per_mole)
    ph = 6.0

    def energy(vector):
        sim.protonation.setStateVector(vector)
        return sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    e = {v: energy(list(v)) for v in ((0, 1), (1, 1), (0, 0))}
    gref = sim.titration.grefMap["residues"]
    # the bias of a deprotonation is -(RT ln10 (pH - pKa) + G): G = work - RT ln10 (pH - pKa) - RT ln 2
    gref["NTERM"]["default"] = (e[(1, 1)] - e[(0, 1)]) - np.log(10) * rt * (ph - 8.0) - rt * np.log(2)
    gref["CTERM_GLY"]["default"] = (e[(0, 0)] - e[(0, 1)]) - np.log(10) * rt * (ph - 3.67) - rt * np.log(2)
    sim.protonation.setStateVector([0, 1])
    sim.pH = ph
    seen = [set(), set()]
    for _ in range(60):
        sim.titrate()
        vector = sim.protonation.getStateVector()
        assert vector == [s.currentState for s in sim.titration.titrationData.titrationSites]
        for siteIndex, state in enumerate(vector):
            seen[siteIndex].add(state)
            for name, value in lambdas.vertex(siteIndex, state).items():
                assert sim.context.getParameter(name) == value
        assert sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) == \
            pytest.approx(energy(vector), abs=1e-9)
    assert sim.titration.numAttempts > sim.titration.numAccepted > 0
    assert seen[0] == {0, 1} and 0 in seen[1] and len(seen[1]) > 1, seen


def test_the_pre_screen_and_the_validator_use_the_family(ff):
    from protonica.calibration import CalibrationProtocol, identifyTransformations, titrationFraction
    from protonica.prescreen import InherentPKaPrescreen
    import json
    topology, positions, system, sites = _two_termini(ff)
    with open(os.path.join(str(DATA_DIR), "pKa.json")) as fh:
        pka = json.load(fh)
    screen = InherentPKaPrescreen()
    screen.validate(sites)
    # deprotonating the amine at pH 9: -ln10 (9 - 8.0); protonating the acid at pH 3: ln10 (3 - 3.67)
    assert screen.inherentBiasKT(Proposal([0], [0], [1]), sites, pka, 9.0) == pytest.approx(-np.log(10))
    assert screen.inherentBiasKT(Proposal([1], [0], [2]), sites, pka, 3.0) == pytest.approx(np.log(10) * (3.0 - 3.67))
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=_gref({"NTERM": 0.0, "CTERM_GLY": 0.0}))
    sim.context.setPositions(positions)
    transform = identifyTransformations(sim.titrationSites[1], ["default"])[0]
    protocol = CalibrationProtocol(validationIterations=1, validationMDSteps=1)
    titrationFraction(sim, transform, 12.5, pH=3.67, protocol=protocol, siteIndex=1)
    assert sim.titration.grefMap["residues"]["CTERM_GLY"]["default"] == 12.5
    assert "CGLY4" not in sim.titration.grefMap["residues"]


def test_titration_curves_read_the_termini_with_their_force_field(tmp_path):
    from protonica.io import CpHMDLogWriter, PROTONATION_LOG_FORMAT
    from protonica.analysis import TitrationCurves
    header = {"format": PROTONATION_LOG_FORMAT, "system_name": "x", "temperature_K": 300.0, "ionic_strength_M": 0.0,
              "residues": {"0": {"name": "NALA", "chain": "A", "resSeq": 1, "possible_states": [0, 1]},
                           "5": {"name": "CALA4", "chain": "A", "resSeq": 6, "possible_states": list(range(5))}}}
    path = str(tmp_path / "a.pro")
    with CpHMDLogWriter.create(path, header, sync=False) as writer:
        for step in range(20):
            writer.append(step=step, time=float(step), pH=7.0, states={"0": step % 2, "5": step % 5})
    with pytest.warns(UserWarning, match="no protonation states"):
        curves = TitrationCurves.fromLogs(path, burnin=0.0)
    assert curves.sites == []
    curves = TitrationCurves.fromLogs(path, burnin=0.0, forcefieldXML=FF19SB_CONSTPH)
    assert sorted(s.resname for s in curves.sites) == ["CALA4", "NALA"]


def test_the_symmetry_report_reads_the_c_terminal_placements():
    class Result:
        def __init__(self, deltaG):
            self.deltaG, self.std = deltaG, 0.1
    named = [(k, Result(10.0 + 0.01 * k), proton) for k, (_, proton) in enumerate(PLACEMENTS, start=1)]
    report = carboxylateSymmetryReport(named)
    assert report is not None and report["consistent"]
    assert sorted(report["syn"]["states"]) == [1, 3] and sorted(report["anti"]["states"]) == [2, 4]

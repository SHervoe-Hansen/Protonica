"""
make_ff19sb_constph.py -- write protonica/data/ff19SB-constph.xml, the constant-pH Amber ff19SB.

The file is OpenMM's amber19/protein.ff19SB.xml with Protonica's protonation states added, the way
amber10-constph.xml carries them for its force field; everything else is OpenMM's file, element for
element. The additions:

* a <Protons> block in the residue templates HIP, LYS, CYS and TYR, with one <State> per protonation
  form that lists every atom with the type of that form's ff19SB template (HIP/HID/HIE, LYS/LYN,
  CYS/CYM; for tyrosine, whose deprotonated form ff19SB lacks, the tyrosine types in both states) and
  its constant-pH charge (below). A proton that a form lacks is a dummy: no charge, no Lennard-Jones
  well depth, and the bonded terms of a state in which it is real. The templates keep ff19SB's own
  charges, so a residue that is not titrated is exactly ff19SB; Protonica puts a titrated residue's
  atoms on its states' charges (bindNonbondedExceptions rebases the atoms no state changes);
* the residue templates AS4 and GL4, after ASH and GLH: Amber's four-placement carboxylates, with two
  protons on each oxygen, both oxygens typed as hydroxyls so that every proton is bonded, the
  carboxylate's charges, and a <Protons> block holding the carboxylate (state 0) and the acid with its
  proton on each of the four placements (states 1-4, in the order of amber10-constph.xml; the ASH/GLH
  template has its proton on OD2/OE2, so a placement on the other oxygen swaps the oxygen roles);
* titratable termini, in families after st-AMBER 14SB (Sequeira, Roitberg and Machuqueiro 2025): a
  <Protons> block in every N-terminal template of ff19SB, the charged amine (state 0) and the neutral one
  with H3 a dummy (state 1), on the template's own types -- proline's neutral amine, a secondary one
  whose two nitrogen invertomers no rotation interconverts, also with H2 the dummy (state 2), H3 then
  carrying H2's charge; and, after each C-terminal template CX, a
  four-placement template CX4 like AS4, with protons HXT1/HXT2 on OXT and HO1/HO2 on O (the syn proton
  of each oxygen first), the carboxylate (state 0) and the acid on its four placements (states 1-4),
  the acid typed as ASH's carboxyl. Each terminal <Protons> block names its family (family="NTERM",
  "NTERM_GLY", "NTERM_PRO", "CTERM", "CTERM_GLY", "CTERM_PRO"), under which the pKa and the reference
  free energy are looked up: one per family, not per residue type. The charges are read from
  tools/ff19sb/ff19sb_constph_termini.json (made by RESP fits that are not in the repository); the N-terminal templates
  keep ff19SB's charges, so that a terminus that is not titrated is exactly ff19SB. C-terminal cystine and
  hydroxyproline have no titratable terminus;
* the two terms of Amber's constant-pH carboxylates that ff19SB lacks, read from amber10-constph.xml:
  the HO-OH-HO angle, in <HarmonicAngleForce>, and the OH-C-HO-HO improper on each carboxyl oxygen, in a
  <PeriodicTorsionForce> of its own with OpenMM's default improper ordering, as in amber10-constph.xml,
  so that OpenMM orders its atoms as there. They keep the two protons on one oxygen 180 degrees apart
  about the C-O bond, as in Amber's constant-pH residues (docs/guide/force-fields.md says what that does
  to the syn/anti balance), and couple two protons that are never real together;
* a comment naming the sources, with their SHA-256, and these additions, and one with OpenMM's copyright
  and MIT permission notice, under which OpenMM distributes the file this one is made from.

The constant-pH charges are read from tools/ff19sb/ff19sb_constph_charges.json, made by RESP fits as well,
whose scheme and summary the file's comment repeats. In every scheme
the main chain (N H CA HA C O) and CB, every atom with a scaled 1-4 partner in a neighbouring residue,
carry one charge set per residue type in all its states, so no charge in a cross-residue 1-4 pair
changes with the protonation state, and the reference free energy carries no sequence dependence
through those scaled terms. The script stops unless the table keeps the invariants it declares.

Reference free energies (the states' g_k) are placeholders: none are calibrated for ff19SB.

    python tools/ff19sb/make_ff19sb_constph.py
"""
import argparse
import hashlib
import json
import os
import xml.etree.ElementTree as ET

import openmm
from openmm import app

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SOURCE = os.path.join(os.path.dirname(app.__file__), "data", "amber19", "protein.ff19SB.xml")
SHIPPED = os.path.join(REPO, "protonica", "data", "amber10-constph.xml")
OUT = os.path.join(REPO, "protonica", "data", "ff19SB-constph.xml")
CHARGES = os.path.join(HERE, "ff19sb_constph_charges.json")
TERMINI = os.path.join(HERE, "ff19sb_constph_termini.json")
#: the main chain, which with CB holds every atom that has a scaled 1-4 partner in a neighbouring residue
MAIN_CHAIN = ("N", "H", "CA", "HA", "C", "O")

#: OpenMM's copyright and permission notice (its Licenses.txt, section 1), which the MIT License asks a copy
#: of the file to carry
OPENMM_NOTICE = (
    "The OpenMM force-field file this one is made from is part of OpenMM, distributed under the MIT License. "
    "Portions copyright \u00a9 2008-2025 Stanford University and the Authors. Permission is hereby granted, "
    "free of charge, to any person obtaining a copy of this software and associated documentation files (the "
    "\"Software\"), to deal in the Software without restriction, including without limitation the rights to use, "
    "copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit "
    "persons to whom the Software is furnished to do so, subject to the following conditions: The above "
    "copyright notice and this permission notice shall be included in all copies or substantial portions of "
    "the Software. THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, "
    "INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND "
    "NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY "
    "CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, "
    "OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.")

#: residue -> its states, each an ff19SB template with the protons it has (the residue's own template,
#: which carries every proton, is state 0)
TEMPLATE_KINDS = {
    "HIP": [("HIP", 2), ("HID", 1), ("HIE", 1)],
    "LYS": [("LYS", 3), ("LYN", 2)],
    "CYS": [("CYS", 1), ("CYM", 0)],
}

#: charge-only kinds: the ff19SB template is the protonated state; the deprotonated state, which ff19SB
#: lacks, keeps its types and takes the charges of the form named here
CHARGE_ONLY = {"TYR": dict(proton="HH", deprotonated="TYD")}

#: residue type -> its forms in the charge table, the reference form (whose charges beyond CB are
#: ff19SB's) first
FAMILIES = {"ASP": ("ASP", "ASH"), "GLU": ("GLU", "GLH"), "HIS": ("HIE", "HID", "HIP"), "LYS": ("LYS", "LYN"),
            "CYS": ("CYS", "CYM"), "TYR": ("TYR", "TYD")}

#: residue -> the carboxylate and acid templates, the acid's hydroxyl oxygen and proton, and the four
#: placements (oxygen, proton) in the shipped state order
CARBOXYLATES = {
    "AS4": dict(base="ASP", acid="ASH", acid_oxygen="OD2", acid_proton="HD2",
                placements=[("OD2", "HD21"), ("OD2", "HD22"), ("OD1", "HD11"), ("OD1", "HD12")]),
    "GL4": dict(base="GLU", acid="GLH", acid_oxygen="OE2", acid_proton="HE2",
                placements=[("OE2", "HE21"), ("OE2", "HE22"), ("OE1", "HE11"), ("OE1", "HE12")]),
}


#: the C terminus's four placements (oxygen, proton) in the order of AS4's: the acid's hydroxyl oxygen
#: (OXT) first, and on each oxygen the syn proton (C-C-O-H trans) before the anti one
C_TERMINAL_PLACEMENTS = [("OXT", "HXT1"), ("OXT", "HXT2"), ("O", "HO1"), ("O", "HO2")]
#: the acid the C-terminal states are built from: the C-terminal template with HXT on OXT, OXT typed as
#: ASH's hydroxyl oxygen, O as its carbonyl oxygen and HXT as its proton
C_TERMINAL_ACID = dict(hydroxyl=("OXT", "OD2"), carbonyl=("O", "OD1"), proton=("HXT", "HD2"), carbon=("C", "CG"))
#: the terminal main chain every member of a generic family shares
TERMINAL_MAIN_CHAIN = {"N": ("N", "H1", "H2", "H3", "CA", "HA", "C", "O"),
                       "C": ("N", "H", "CA", "HA", "C", "O", "OXT", "HXT")}
#: residue types without a titratable C terminus (C-terminal cystine: its SG bond leaves the derivation
#: of the bonded terms in a capped compound without a partner; hydroxyproline: not fitted)
NO_C_TERMINUS = ("CYX", "HYP")


def _check_charges(ff, table):
    """
    The charge table keeps the invariants the file promises, against OpenMM's ff19SB: every form has its
    template's atoms (the tyrosinate: tyrosine's without HH); the atoms the table shares (every atom with
    a scaled 1-4 partner in a neighbouring residue, at least) carry one charge set per residue type; every
    form sums to its template's integer charge (the tyrosinate: -1); and, where the table says so, each
    shared main chain sums to zero and the reference form keeps ff19SB's charges on every other atom.
    """
    micro = lambda q: int(round(q * 1_000_000))
    forms, shared = table["forms"], tuple(table["shared"])
    if not set(MAIN_CHAIN + ("CB",)) <= set(shared):
        raise SystemExit("the charge table does not share every atom with a 1-4 partner in a neighbour")
    for family, (reference, *others) in FAMILIES.items():
        common = None
        for form in (reference, *others):
            charges = forms[form]
            template = ff._templates["TYR" if form == "TYD" else form]
            names = [a.name for a in template.atoms if not (form == "TYD" and a.name == "HH")]
            if sorted(charges) != sorted(names):
                raise SystemExit(f"{form}: the charge table's atoms are not the template's")
            these = {a: micro(charges[a]) for a in shared}
            if common is None:
                common = these
                if table.get("neutral_main_chain") and sum(these[a] for a in MAIN_CHAIN) != 0:
                    raise SystemExit(f"{family}: the shared main chain does not sum to zero")
            elif these != common:
                raise SystemExit(f"{form}: the shared atoms differ from {reference}'s")
            native_total = round(sum(float(a.parameters["charge"]) for a in template.atoms))
            total = -1 if form == "TYD" else native_total
            if sum(micro(q) for q in charges.values()) != total * 1_000_000:
                raise SystemExit(f"{form}: the charges do not sum to {total}")
            if form == reference and table.get("reference_keeps_ff19sb"):
                native = {a.name: micro(float(a.parameters["charge"])) for a in template.atoms}
                off = [a for a in names if a not in shared and micro(charges[a]) != native[a]]
                if off:
                    raise SystemExit(f"{form}: the reference form differs from ff19SB on {off}")


def _sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _state_atom(state, name, atom_type, charge, lj, dummy):
    if dummy:
        ET.SubElement(state, "Atom", name=name, type=atom_type, charge="0.0",
                      sigma=repr(float(lj[atom_type]["sigma"])), epsilon="0.0")
    else:
        ET.SubElement(state, "Atom", name=name, type=atom_type, charge=repr(float(charge)))


def _residue_element(residues, name):
    found = [r for r in residues.findall("Residue") if r.get("name") == name]
    if len(found) != 1:
        raise SystemExit(f"OpenMM's ff19SB has {len(found)} residue templates named {name}")
    return found[0]


def _check_template_element(element, template):
    """The residue element in the file and the parsed template agree on atoms, types and charges."""
    atoms = [(a.get("name"), a.get("type"), float(a.get("charge"))) for a in element.findall("Atom")]
    expected = [(a.name, a.type, float(a.parameters["charge"])) for a in template.atoms]
    if atoms != expected:
        raise SystemExit(f"{template.name}: the file's residue element and OpenMM's parsed template differ")


def _template_kinds(ff, lj, residues, forms):
    for kind, states in TEMPLATE_KINDS.items():
        union = ff._templates[kind]
        element = _residue_element(residues, kind)
        _check_template_element(element, union)
        protons = ET.SubElement(element, "Protons", number_of_states=str(len(states)))
        for index, (template_name, n_protons) in enumerate(states):
            template = ff._templates[template_name]
            by_name = {a.name: a for a in template.atoms}
            missing = set(by_name) - {a.name for a in union.atoms}
            if missing:
                raise SystemExit(f"{template_name} has atoms {sorted(missing)} that {kind} lacks")
            state = ET.SubElement(protons, "State", index=str(index), g_k="0.0", proton_count=str(n_protons))
            for atom in union.atoms:
                if atom.name in by_name:
                    _state_atom(state, atom.name, by_name[atom.name].type, forms[template_name][atom.name], lj,
                                dummy=False)
                else:
                    _state_atom(state, atom.name, atom.type, 0.0, lj, dummy=True)


def _charge_only_kinds(ff, lj, residues, forms):
    for kind, spec in CHARGE_ONLY.items():
        template = ff._templates[kind]
        element = _residue_element(residues, kind)
        _check_template_element(element, template)
        protonated, deprotonated = forms[kind], forms[spec["deprotonated"]]
        protons = ET.SubElement(element, "Protons", number_of_states="2")
        state = ET.SubElement(protons, "State", index="0", g_k="0.0", proton_count="1")
        for atom in template.atoms:
            _state_atom(state, atom.name, atom.type, protonated[atom.name], lj, dummy=False)
        state = ET.SubElement(protons, "State", index="1", g_k="0.0", proton_count="0")
        for atom in template.atoms:
            dummy = atom.name == spec["proton"]
            _state_atom(state, atom.name, atom.type, 0.0 if dummy else deprotonated[atom.name], lj, dummy=dummy)


def _carboxyl_carbon_type(ff):
    """The type of the carboxyl carbon in the acid templates (bonded to the acid's hydroxyl oxygen)."""
    types = set()
    for spec in CARBOXYLATES.values():
        acid = ff._templates[spec["acid"]]
        oxygen = next(i for i, a in enumerate(acid.atoms) if a.name == spec["acid_oxygen"])
        for i, j in acid.bonds:
            if oxygen in (i, j):
                partner = acid.atoms[j if i == oxygen else i]
                if partner.element.symbol == "C":
                    types.add(partner.type)
    if len(types) != 1:
        raise SystemExit(f"the carboxyl carbons of the acid templates have types {sorted(types)}")
    return types.pop()


def _four_placement_residue(kind, base, acid, acid_oxygen, acid_proton, placements, base_charge, acid_charge,
                            lj, family=None):
    """
    The residue element of a four-placement carboxyl: ``base`` (the carboxylate template) with two protons
    on each carboxyl oxygen, typed as ``acid`` (the acid template, its proton ``acid_proton`` on
    ``acid_oxygen``) with both oxygens hydroxyls so that every proton is bonded, charged as the
    carboxylate (protons uncharged), and a <Protons> block holding the carboxylate (state 0) and the acid
    with its proton on each placement (states 1-4; a placement on the other oxygen swaps the oxygen roles).
    ``base_charge`` and ``acid_charge`` are the forms' charges by the templates' atom names.
    """
    base_by_name = {a.name: a for a in base.atoms}
    acid_by_name = {a.name: a for a in acid.atoms}
    oxygens = sorted({o for o, _ in placements})
    if len(oxygens) != 2 or acid_oxygen not in oxygens:
        raise SystemExit(f"{kind}: the placements must cover two oxygens including the acid's")
    other_oxygen = next(o for o in oxygens if o != acid_oxygen)
    protons_on = {o: [h for oo, h in placements if oo == o] for o in oxygens}
    if set(acid_by_name) - {acid_proton} != set(base_by_name):
        raise SystemExit(f"{kind}: {acid.name} is not {base.name} plus {acid_proton}")
    if sorted(base_charge) != sorted(base_by_name) or sorted(acid_charge) != sorted(acid_by_name):
        raise SystemExit(f"{kind}: the charges do not cover the templates' atoms")
    hydroxyl_type = acid_by_name[acid_oxygen].type
    proton_type = acid_by_name[acid_proton].type
    # the template: the carboxylate's atoms with each oxygen followed by its two protons, typed
    # as the acid with both oxygens hydroxyls, charged as the carboxylate (protons uncharged)
    names = []
    for atom in base.atoms:
        names.append(atom.name)
        names.extend(protons_on.get(atom.name, []))
    all_protons = protons_on[oxygens[0]] + protons_on[oxygens[1]]
    template_type = {}
    for name in names:
        if name in all_protons:
            template_type[name] = proton_type
        elif name in oxygens:
            template_type[name] = hydroxyl_type
        else:
            template_type[name] = acid_by_name[name].type
    residue = ET.Element("Residue", name=kind)
    for name in names:
        charge = base_charge[name] if name in base_by_name else 0.0
        ET.SubElement(residue, "Atom", charge=repr(float(charge)), name=name, type=template_type[name])
    for i, j in base.bonds:
        ET.SubElement(residue, "Bond", atomName1=base.atoms[i].name, atomName2=base.atoms[j].name)
    for oxygen in oxygens:
        for proton in protons_on[oxygen]:
            ET.SubElement(residue, "Bond", atomName1=oxygen, atomName2=proton)
    for i in base.externalBonds:
        ET.SubElement(residue, "ExternalBond", atomName=base.atoms[i].name)
    attributes = dict(number_of_states=str(1 + len(placements)))
    if family is not None:
        attributes["family"] = family
    protons = ET.SubElement(residue, "Protons", **attributes)
    state = ET.SubElement(protons, "State", index="0", g_k="0.0", proton_count="0")
    for name in names:
        if name in base_by_name:
            _state_atom(state, name, base_by_name[name].type, base_charge[name], lj, False)
        else:
            _state_atom(state, name, template_type[name], 0.0, lj, dummy=True)
    for index, (oxygen, proton) in enumerate(placements, start=1):
        # the acid template with its hydroxyl on `oxygen`: swap the oxygen roles if needed
        role = {acid_oxygen: oxygen, other_oxygen: next(o for o in oxygens if o != oxygen), acid_proton: proton}
        acid_atom_of = {role.get(a.name, a.name): a for a in acid.atoms}
        acid_charge_of = {role.get(a.name, a.name): acid_charge[a.name] for a in acid.atoms}
        state = ET.SubElement(protons, "State", index=str(index), g_k="0.0", proton_count="1")
        for name in names:
            if name in acid_atom_of:
                _state_atom(state, name, acid_atom_of[name].type, acid_charge_of[name], lj, dummy=False)
            else:
                _state_atom(state, name, template_type[name], 0.0, lj, dummy=True)
    return residue, hydroxyl_type, proton_type


def _carboxylate_kinds(ff, lj, residues, forms):
    types = set()
    for kind, spec in CARBOXYLATES.items():
        if any(r.get("name") == kind for r in residues.findall("Residue")):
            raise SystemExit(f"OpenMM's ff19SB already has a residue template named {kind}")
        residue, hydroxyl_type, proton_type = _four_placement_residue(
            kind, ff._templates[spec["base"]], ff._templates[spec["acid"]], spec["acid_oxygen"],
            spec["acid_proton"], spec["placements"], forms[spec["base"]], forms[spec["acid"]], lj)
        types.add((hydroxyl_type, proton_type))
        # next to the acid template it is built from
        children = list(residues)
        residues.insert(children.index(_residue_element(residues, spec["acid"])) + 1, residue)
    if len(types) != 1:
        raise SystemExit(f"the carboxylates' hydroxyls have different types: {sorted(types)}")
    return types.pop()


def _check_termini(ff, table):
    """
    The terminal charge table keeps the invariants the file promises, against OpenMM's ff19SB: every
    N-terminal template and every C-terminal one but NO_C_TERMINUS's is in exactly one family; each
    template's charged form has the template's atoms and sums to its charge, the neutral form one unit
    up or down (the N terminus with H3 at zero, the C terminus with HXT added); the atoms a family does
    not switch carry one charge in both forms; a generic family's members share the terminal main chain
    in each form and keep ff19SB's side chain on every atom but CB and its hydrogens.
    """
    micro = lambda q: int(round(q * 1_000_000))
    templates, families = table["templates"], table["families"]
    for terminus, prefix in (("N", "N"), ("C", "C")):
        expected = {t for t in ff._templates if t.startswith(prefix) and len(t) == 4
                    and ff._templates.get(t[1:]) is not None and t not in ("NME", "NHE")}
        expected -= {prefix + r for r in NO_C_TERMINUS} if terminus == "C" else set()
        listed = [m for f in families.values() if f["terminus"] == terminus for m in f["members"]]
        if sorted(listed) != sorted(expected) or len(set(listed)) != len(listed):
            raise SystemExit(f"the {terminus}-terminal families do not hold each template once: "
                             f"{sorted(set(listed) ^ expected)}")
    for family_name, family in families.items():
        terminus, switching = family["terminus"], set(family["switching"])
        generic = len(family["members"]) > 1
        main = None
        for name in family["members"]:
            entry, template = templates[name], ff._templates[name]
            if entry["family"] != family_name or entry["terminus"] != terminus:
                raise SystemExit(f"{name}: listed in {family_name} but labelled {entry['family']}")
            atoms = [a.name for a in template.atoms]
            charged, neutral = entry["charged"], entry["neutral"]
            if sorted(charged) != sorted(atoms):
                raise SystemExit(f"{name}: the charged form's atoms are not the template's")
            neutral_atoms = atoms + (["HXT"] if terminus == "C" else [])
            if sorted(neutral) != sorted(neutral_atoms):
                raise SystemExit(f"{name}: the neutral form's atoms are not the template's{' and HXT' if terminus == 'C' else ''}")
            if terminus == "N" and neutral["H3"] != 0.0:
                raise SystemExit(f"{name}: H3 is not a dummy in the neutral form")
            total = round(sum(float(a.parameters["charge"]) for a in template.atoms))
            for form, want in ((charged, total), (neutral, total - 1 if terminus == "N" else total + 1)):
                if sum(micro(q) for q in form.values()) != want * 1_000_000:
                    raise SystemExit(f"{name}: a form does not sum to {want}")
            fixed = [a for a in atoms if a not in switching]
            if any(micro(charged[a]) != micro(neutral[a]) for a in fixed):
                raise SystemExit(f"{name}: an atom outside {sorted(switching)} changes with the state")
            if generic:
                chain = {(form, a): micro(f[a]) for form, f in (("c", charged), ("n", neutral))
                         for a in TERMINAL_MAIN_CHAIN[terminus] if a in f}
                main = main or chain
                if chain != main:
                    raise SystemExit(f"{name}: the terminal main chain differs within {family_name}")
                cb = template.atoms[[a.name for a in template.atoms].index("CB")]
                cb_index = template.atoms.index(cb)
                cb_group = {"CB"} | {template.atoms[j if i == cb_index else i].name for i, j in template.bonds
                                     if cb_index in (i, j) and template.atoms[j if i == cb_index else i].element.symbol == "H"}
                native = {a.name: micro(float(a.parameters["charge"])) for a in template.atoms}
                off = [a for a in atoms if a not in TERMINAL_MAIN_CHAIN[terminus] and a not in cb_group
                       and micro(charged[a]) != native[a]]
                if off:
                    raise SystemExit(f"{name}: the side chain differs from ff19SB's beyond CB's group: {off}")


def _terminal_acid(ff, base):
    """The acid of a C-terminal template, which ff19SB lacks: the template plus HXT on OXT, typed as ASH's carboxyl."""
    ash = {a.name: a for a in ff._templates["ASH"].atoms}
    retype = {name: ash[ash_name].type for name, ash_name in C_TERMINAL_ACID.values()}
    if ash[C_TERMINAL_ACID["carbon"][1]].type != next(a.type for a in base.atoms if a.name == "C"):
        raise SystemExit(f"{base.name}: the carboxyl carbon's type is not ASH's")
    acid = app.ForceField._TemplateData(base.name + "-acid")
    for atom in base.atoms:
        acid.addAtom(app.ForceField._TemplateAtomData(atom.name, retype.get(atom.name, atom.type), atom.element))
        if atom.name == "OXT":
            proton = ash[C_TERMINAL_ACID["proton"][1]]
            acid.addAtom(app.ForceField._TemplateAtomData("HXT", proton.type, proton.element))
    index = {a.name: i for i, a in enumerate(acid.atoms)}
    for i, j in base.bonds:
        acid.addBond(index[base.atoms[i].name], index[base.atoms[j].name])
    acid.addBond(index["OXT"], index["HXT"])
    for i in base.externalBonds:
        acid.addExternalBond(index[base.atoms[i].name])
    return acid


def _terminal_kinds(ff, lj, residues, table):
    """The N-terminal <Protons> blocks and the C-terminal four-placement templates (module docstring)."""
    types = set()
    for name, entry in table["templates"].items():
        template = ff._templates[name]
        if entry["terminus"] == "N":
            element = _residue_element(residues, name)
            _check_template_element(element, template)
            amine = [a.name for a in template.atoms if a.name in ("H1", "H2", "H3")]
            # the neutral amine: H3 a dummy; a secondary amine (proline) has two nitrogen invertomers,
            # which no rotation interconverts, so its other one, with H2 the dummy and H3 carrying H2's
            # charge, is a state of its own
            neutral = [("H3", {})] + ([("H2", {"H3": "H2"})] if len(amine) == 2 else [])
            protons = ET.SubElement(element, "Protons", number_of_states=str(1 + len(neutral)), family=entry["family"])
            state = ET.SubElement(protons, "State", index="0", g_k="0.0", proton_count=str(len(amine)))
            for atom in template.atoms:
                _state_atom(state, atom.name, atom.type, entry["charged"][atom.name], lj, dummy=False)
            for index, (dummy_name, takes) in enumerate(neutral, start=1):
                state = ET.SubElement(protons, "State", index=str(index), g_k="0.0", proton_count=str(len(amine) - 1))
                for atom in template.atoms:
                    dummy = atom.name == dummy_name
                    charge = 0.0 if dummy else entry["neutral"][takes.get(atom.name, atom.name)]
                    _state_atom(state, atom.name, atom.type, charge, lj, dummy=dummy)
        else:
            kind = name + "4"
            if any(r.get("name") == kind for r in residues.findall("Residue")):
                raise SystemExit(f"OpenMM's ff19SB already has a residue template named {kind}")
            _check_template_element(_residue_element(residues, name), template)
            residue, hydroxyl_type, proton_type = _four_placement_residue(
                kind, template, _terminal_acid(ff, template), "OXT", "HXT", C_TERMINAL_PLACEMENTS,
                entry["charged"], entry["neutral"], lj, family=entry["family"])
            types.add((hydroxyl_type, proton_type))
            children = list(residues)
            residues.insert(children.index(_residue_element(residues, name)) + 1, residue)
    return types


def _shipped_representation_terms(shipped):
    """The HO-OH-HO angle and the OH-C-HO-HO improper of the shipped force field's carboxylates."""
    angle = next(a for a in shipped.iter("Angle")
                 if (a.get("type1"), a.get("type2"), a.get("type3")) == ("HO", "OH", "HO"))
    improper = next(t for t in shipped.iter("Improper")
                    if (t.get("type1"), t.get("type2"), t.get("type3"), t.get("type4")) == ("OH", "C", "HO", "HO"))
    torsions = next(f for f in shipped.iter("PeriodicTorsionForce") if improper in list(f))
    if torsions.get("ordering", "default") != "default" or improper.get("periodicity2") is not None:
        raise SystemExit("the shipped carboxyl improper is not a single default-ordered term")
    return (dict(angle=angle.get("angle"), k=angle.get("k")),
            dict(periodicity1=improper.get("periodicity1"), phase1=improper.get("phase1"), k1=improper.get("k1")))


def main(out=OUT):
    ff = app.ForceField(SOURCE)
    lj = next(g for g in ff._forces if g.__class__.__name__ == "NonbondedGenerator").params.paramsForType
    tree = ET.parse(SOURCE, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    root = tree.getroot()
    shipped = ET.parse(SHIPPED).getroot()
    residues = root.find("Residues")
    with open(CHARGES) as fh:
        table = json.load(fh)
    _check_charges(ff, table)
    with open(TERMINI) as fh:
        termini = json.load(fh)
    _check_termini(ff, termini)
    forms = table["forms"]
    _template_kinds(ff, lj, residues, forms)
    _charge_only_kinds(ff, lj, residues, forms)
    hydroxyl_type, proton_type = _carboxylate_kinds(ff, lj, residues, forms)
    if _terminal_kinds(ff, lj, residues, termini) - {(hydroxyl_type, proton_type)}:
        raise SystemExit("the C termini's hydroxyls are not typed as the carboxylates'")
    angle, improper = _shipped_representation_terms(shipped)
    ET.SubElement(root.find("HarmonicAngleForce"), "Angle", angle=angle["angle"], class1=proton_type,
                  class2=hydroxyl_type, class3=proton_type, k=angle["k"])
    # a <PeriodicTorsionForce> of its own: ff19SB's orders its impropers as Amber does, the shipped
    # carboxyl improper uses OpenMM's default ordering, which decides the order of its atoms
    children = list(root)
    torsions = ET.Element("PeriodicTorsionForce")
    ET.SubElement(torsions, "Improper", class1=hydroxyl_type, class2=_carboxyl_carbon_type(ff), class3=proton_type,
                  class4=proton_type, **improper)
    root.insert(children.index(root.find("PeriodicTorsionForce")) + 1, torsions)
    root.insert(0, ET.Comment(
        # (The comment names the folder that these files were in when the shipped file was made. With the one of today it would be another file.)
        f" Constant-pH Amber ff19SB for Protonica, generated by dev/ff19sb/make_ff19sb_constph.py from OpenMM "
        f"{openmm.__version__}'s amber19/protein.ff19SB.xml (SHA-256 {_sha256(SOURCE)}), the charge table "
        f"dev/ff19sb/ff19sb_constph_charges.json (SHA-256 {_sha256(CHARGES)}), the terminal charge table "
        f"dev/ff19sb/ff19sb_constph_termini.json (SHA-256 {_sha256(TERMINI)}) and Protonica's amber10-constph.xml "
        f"(SHA-256 {_sha256(SHIPPED)}). Everything is OpenMM's file except: a <Protons> block in HIP, LYS, CYS "
        f"and TYR, one <State> per protonation form with the atom types of that form's ff19SB template (TYR's "
        f"deprotonated state, which ff19SB lacks: the tyrosine types) and the constant-pH charges of the table "
        f"(the templates themselves keep ff19SB's charges, for residues that are not titrated); the residues AS4 and GL4, Amber's "
        f"four-placement carboxylates, after ASH and GLH; titratable termini: a <Protons> block in every N-terminal "
        f"template (the neutral amine with H3 a dummy, on the template's types; proline's also with H2 the dummy, "
        f"its other nitrogen invertomer; the templates keep ff19SB's charges) and, after each C-terminal template CX but CCYX and CHYP, a four-placement template CX4 like "
        f"AS4 (HXT1/HXT2 on OXT, HO1/HO2 on O; the acid typed as ASH's carboxyl), each block naming its family, "
        f"under which pKa and reference free energy are looked up ({termini['scheme']}: {termini['summary']}); "
        f"and, from amber10-constph.xml, the HO-OH-HO angle and "
        f"the OH-C-HO-HO improper (in a PeriodicTorsionForce of its own, default improper ordering) that keep "
        f"the two protons on a carboxyl oxygen apart. The constant-pH charges ({table['scheme']}): "
        f"{table['summary']}. A proton a form lacks is a dummy: no charge, no "
        f"Lennard-Jones well depth, the bonded terms of a state in which it is real. Reference free energies "
        f"(g_k) are placeholders: none are calibrated for ff19SB. Load it as CpHForceField(path) with a water "
        f"model, e.g. amber14/tip3p.xml. "))
    root.insert(1, ET.Comment(f" {OPENMM_NOTICE} "))
    ET.indent(root, space="  ")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(ET.tostring(root, encoding="unicode"))
        fh.write("\n")
    print("wrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the constant-pH ff19SB force field (see the top of this file).")
    parser.add_argument("out", nargs="?", default=OUT, help="the file to write (default: the one that the package ships)")
    main(parser.parse_args().out)

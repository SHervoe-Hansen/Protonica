"""
Write protonica/data/ff19SB-constph.xml, the constant-pH version of Amber ff19SB.

The output is the file amber19/protein.ff19SB.xml of OpenMM with the protonation states of
Protonica, in the same form as in amber10-constph.xml. Everything else is the file of OpenMM,
element for element. Run the script with::

    python tools/ff19sb/make_ff19sb_constph.py

It makes these additions:

* a <Protons> block in the residue templates HIP, LYS, CYS and TYR
* the residue templates AS4 and GL4
* a <Protons> block in every N-terminal template, and new templates for the C termini
* two terms for the carboxylates, which are read from amber10-constph.xml
* two comments, with the sources and with the license of OpenMM

HIP, LYS, CYS and TYR
---------------------
The <Protons> block has one <State> per protonation form. A state lists every atom with its type and
its constant-pH charge. The types are those of the ff19SB template for this form (HIP, HID and HIE,
LYS and LYN, or CYS and CYM). ff19SB has no deprotonated tyrosine, so both states of TYR have the
types of tyrosine.

If a form lacks a proton, this proton is a dummy. It has no charge and no Lennard-Jones well depth,
and it has the bonded terms of a state in which it is real.

The templates keep the charges of ff19SB, so a residue that is not titrated is exactly that of
ff19SB. If a residue is titrated, Protonica gives its atoms the charges of its states.
bindNonbondedExceptions does this for the atoms that are the same in every state.

AS4 and GL4
-----------
These templates are inserted after ASH and GLH. They are the carboxylates of Amber with four
placements of the proton, two on each oxygen. Both oxygens have the hydroxyl type, so that every
proton is bonded. The templates have the charges of the carboxylate.

State 0 is the carboxylate. States 1-4 are the acid with its proton on one of the four placements,
in the order of amber10-constph.xml. In the templates ASH and GLH, the proton is on OD2 or OE2. For
a placement on the other oxygen, the roles of the two oxygens are swapped.

Chain ends
----------
The chain ends are grouped into families, as in st-AMBER 14SB (Sequeira, Roitberg and Machuqueiro
2025).

Every N-terminal template of ff19SB gets a <Protons> block with the atom types of the template.
State 0 is the charged amine. State 1 is the neutral amine, in which H3 is a dummy. The amine of
proline is a secondary amine. When it is neutral, its nitrogen has two invertomers, and no rotation
converts one into the other. Proline therefore also has a state 2, in which H2 is the dummy and H3
has the charge of H2.

After each C-terminal template CX, there is a new template CX4 with four placements, which is built
like AS4. It has the protons HXT1 and HXT2 on OXT, and HO1 and HO2 on O. The first proton of each
oxygen is the syn one. State 0 is the carboxylate, and states 1-4 are the acid on its four
placements, with the types of the carboxyl group of ASH.

Each of these <Protons> blocks names its family in the attribute "family". The families are "NTERM",
"NTERM_GLY", "NTERM_PRO", "CTERM", "CTERM_GLY" and "CTERM_PRO". The pKa and the reference free
energy are looked up under this name, so there is one of each per family and not one per residue
type.

The charges are read from tools/ff19sb/ff19sb_constph_termini.json. They come from RESP fits that
are not in the repository. The N-terminal templates keep the charges of ff19SB, so a terminus that
is not titrated is exactly that of ff19SB. The C terminus of a cystine or a hydroxyproline cannot
titrate.

Terms for the carboxylates
--------------------------
ff19SB lacks two terms of Amber's constant-pH carboxylates, so they are read from
amber10-constph.xml. One is the HO-OH-HO angle in <HarmonicAngleForce>. The other is the OH-C-HO-HO
improper on each carboxyl oxygen. It is in its own <PeriodicTorsionForce> with the default improper
ordering of OpenMM, as in amber10-constph.xml, so that OpenMM orders its atoms in the same way.

The two terms keep the two protons on one oxygen 180 degrees apart about the C-O bond, as in the
constant-pH residues of Amber. They couple two protons that are never real at the same time.
docs/theory/ff19sb-parameters.md explains what this does to the syn/anti balance.

Charges of the side chains
--------------------------
The constant-pH charges are read from tools/ff19sb/ff19sb_constph_charges.json. They also come from
RESP fits. The first comment in the output repeats the scheme and the summary of this table.

In every scheme, the main chain (N, H, CA, HA, C, O) and CB have one set of charges per residue
type, which is the same in all states. These atoms include every atom that has a scaled 1-4 partner
in a neighboring residue. No charge in a 1-4 pair between two residues therefore changes with the
protonation state, and these terms do not make the reference free energy depend on the sequence. The
script stops if the table does not meet the conditions that it declares.

The reference free energies in the output (the g_k of the states) are placeholders and not
calibrated values.

Comments in the output
----------------------
The first comment names the sources with their SHA-256, and it describes these additions. The second
one contains the copyright and the MIT permission notice of OpenMM, under which OpenMM distributes
the original file.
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
#: The main chain. Together with CB, it contains every atom that has a scaled 1-4 partner in a
#: neighboring residue.
MAIN_CHAIN = ("N", "H", "CA", "HA", "C", "O")

#: The copyright and permission notice of OpenMM (section 1 of its Licenses.txt). The MIT License
#: requires it in every copy of the file.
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

#: The states of each residue. Each state is an ff19SB template with its number of protons. State 0
#: is the template of the residue itself, which has all protons.
TEMPLATE_KINDS = {
    "HIP": [("HIP", 2), ("HID", 1), ("HIE", 1)],
    "LYS": [("LYS", 3), ("LYN", 2)],
    "CYS": [("CYS", 1), ("CYM", 0)],
}

#: Residues in which only the charges change. The protonated state is the ff19SB template. ff19SB
#: has no template for the deprotonated state, so this state keeps the atom types and gets the
#: charges of the form that is named here.
CHARGE_ONLY = {"TYR": dict(proton="HH", deprotonated="TYD")}

#: The forms of each residue type in the charge table, with the reference form first. If the table
#: declares reference_keeps_ff19sb, the charges of the reference form beyond CB are those of ff19SB.
FAMILIES = {"ASP": ("ASP", "ASH"), "GLU": ("GLU", "GLH"), "HIS": ("HIE", "HID", "HIP"), "LYS": ("LYS", "LYN"),
            "CYS": ("CYS", "CYM"), "TYR": ("TYR", "TYD")}

#: The carboxylates. Each entry names the templates of the carboxylate and the acid, and the
#: hydroxyl oxygen and the proton of the acid. The four placements (oxygen, proton) are in the order
#: of the states in amber10-constph.xml.
CARBOXYLATES = {
    "AS4": dict(base="ASP", acid="ASH", acid_oxygen="OD2", acid_proton="HD2",
                placements=[("OD2", "HD21"), ("OD2", "HD22"), ("OD1", "HD11"), ("OD1", "HD12")]),
    "GL4": dict(base="GLU", acid="GLH", acid_oxygen="OE2", acid_proton="HE2",
                placements=[("OE2", "HE21"), ("OE2", "HE22"), ("OE1", "HE11"), ("OE1", "HE12")]),
}


#: The four placements (oxygen, proton) of the C terminus, in the same order as for AS4. The
#: hydroxyl oxygen of the acid (OXT) comes first. On each oxygen, the syn proton (C-C-O-H trans)
#: comes before the anti one.
C_TERMINAL_PLACEMENTS = [("OXT", "HXT1"), ("OXT", "HXT2"), ("O", "HO1"), ("O", "HO2")]
#: The acid from which the C-terminal states are built. It is the C-terminal template with HXT on
#: OXT. OXT has the type of the hydroxyl oxygen of ASH, O that of its carbonyl oxygen, and HXT that
#: of its proton.
C_TERMINAL_ACID = dict(hydroxyl=("OXT", "OD2"), carbonyl=("O", "OD1"), proton=("HXT", "HD2"), carbon=("C", "CG"))
#: The terminal main chain. Its charges are the same in all members of a generic family.
TERMINAL_MAIN_CHAIN = {"N": ("N", "H1", "H2", "H3", "CA", "HA", "C", "O"),
                       "C": ("N", "H", "CA", "HA", "C", "O", "OXT", "HXT")}
#: Residue types whose C terminus cannot titrate. The bonded terms are derived in a capped compound,
#: in which the SG bond of a C-terminal cystine has no partner. Hydroxyproline was not fitted.
NO_C_TERMINUS = ("CYX", "HYP")


def _check_charges(ff, table):
    """
    Check the charge table against the ff19SB of OpenMM.

    The script stops if one of these conditions is not met:

    * Every form has the atoms of its template. The tyrosinate has those of tyrosine without HH.
    * The shared atoms of the table have one set of charges per residue type. They include at least
      every atom with a scaled 1-4 partner in a neighboring residue.
    * The charges of every form sum to the integer charge of its template. For the tyrosinate, the
      sum is -1.
    * If the table declares it, each shared main chain sums to zero.
    * If the table declares it, the reference form has the charges of ff19SB on every other atom.
    """
    micro = lambda q: int(round(q * 1_000_000))
    forms, shared = table["forms"], tuple(table["shared"])
    if not set(MAIN_CHAIN + ("CB",)) <= set(shared):
        raise SystemExit("the charge table does not share every atom that has a 1-4 partner in a neighbor")
    for family, (reference, *others) in FAMILIES.items():
        common = None
        for form in (reference, *others):
            charges = forms[form]
            template = ff._templates["TYR" if form == "TYD" else form]
            names = [a.name for a in template.atoms if not (form == "TYD" and a.name == "HH")]
            if sorted(charges) != sorted(names):
                raise SystemExit(f"{form}: the atoms of the charge table differ from those of the template")
            these = {a: micro(charges[a]) for a in shared}
            if common is None:
                common = these
                if table.get("neutral_main_chain") and sum(these[a] for a in MAIN_CHAIN) != 0:
                    raise SystemExit(f"{family}: the charges of the shared main chain do not add up to zero")
            elif these != common:
                raise SystemExit(f"{form}: the charges of the shared atoms differ from those of {reference}")
            native_total = round(sum(float(a.parameters["charge"]) for a in template.atoms))
            total = -1 if form == "TYD" else native_total
            if sum(micro(q) for q in charges.values()) != total * 1_000_000:
                raise SystemExit(f"{form}: the charges do not add up to {total}")
            if form == reference and table.get("reference_keeps_ff19sb"):
                native = {a.name: micro(float(a.parameters["charge"])) for a in template.atoms}
                off = [a for a in names if a not in shared and micro(charges[a]) != native[a]]
                if off:
                    raise SystemExit(f"{form}: the reference form differs from ff19SB for {off}")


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
        raise SystemExit(f"the ff19SB of OpenMM has {len(found)} residue templates named {name}")
    return found[0]


def _check_template_element(element, template):
    """Check that the residue element and the parsed template agree in atoms, types and charges."""
    atoms = [(a.get("name"), a.get("type"), float(a.get("charge"))) for a in element.findall("Atom")]
    expected = [(a.name, a.type, float(a.parameters["charge"])) for a in template.atoms]
    if atoms != expected:
        raise SystemExit(f"{template.name}: the residue element of the file differs from the template that OpenMM "
                         "made of it")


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
    """Return the type of the carboxyl carbon, which is bonded to the hydroxyl oxygen of the acid."""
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
    Return the residue element of a carboxyl group with four placements of the proton.

    The types of its hydroxyl oxygens and of its protons are returned as well.

    The template has the atoms of ``base``, the template of the carboxylate, and two protons on each
    carboxyl oxygen. The atom types are those of ``acid``, the template of the acid, whose proton
    ``acid_proton`` is on ``acid_oxygen``. Both oxygens have the hydroxyl type, so that every proton
    is bonded. The charges are those of the carboxylate, and the protons have none.

    In the <Protons> block, state 0 is the carboxylate. States 1-4 are the acid with its proton on
    one of the placements. For a placement on the other oxygen, the roles of the two oxygens are
    swapped. ``base_charge`` and ``acid_charge`` contain the charges of the two forms by the atom
    names of the templates.
    """
    base_by_name = {a.name: a for a in base.atoms}
    acid_by_name = {a.name: a for a in acid.atoms}
    oxygens = sorted({o for o, _ in placements})
    if len(oxygens) != 2 or acid_oxygen not in oxygens:
        raise SystemExit(f"{kind}: the placements must cover two oxygens, and one of them must be the oxygen of "
                         "the acid")
    other_oxygen = next(o for o in oxygens if o != acid_oxygen)
    protons_on = {o: [h for oo, h in placements if oo == o] for o in oxygens}
    if set(acid_by_name) - {acid_proton} != set(base_by_name):
        raise SystemExit(f"{kind}: {acid.name} is not {base.name} plus {acid_proton}")
    if sorted(base_charge) != sorted(base_by_name) or sorted(acid_charge) != sorted(acid_by_name):
        raise SystemExit(f"{kind}: the charges do not cover the atoms of the templates")
    hydroxyl_type = acid_by_name[acid_oxygen].type
    proton_type = acid_by_name[acid_proton].type
    # The template has the atoms and charges of the carboxylate. Each oxygen is followed by its two
    # protons, which have no charge. The types are those of the acid, with two hydroxyl oxygens.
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
        # Place the hydroxyl group of the acid template on `oxygen`. If this is the other oxygen,
        # the roles of the two oxygens are swapped.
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
            raise SystemExit(f"the ff19SB of OpenMM already has a residue template named {kind}")
        residue, hydroxyl_type, proton_type = _four_placement_residue(
            kind, ff._templates[spec["base"]], ff._templates[spec["acid"]], spec["acid_oxygen"],
            spec["acid_proton"], spec["placements"], forms[spec["base"]], forms[spec["acid"]], lj)
        types.add((hydroxyl_type, proton_type))
        # Insert the residue after the acid template from which it is built.
        children = list(residues)
        residues.insert(children.index(_residue_element(residues, spec["acid"])) + 1, residue)
    if len(types) != 1:
        raise SystemExit(f"the hydroxyl groups of the carboxylates have different types: {sorted(types)}")
    return types.pop()


def _check_termini(ff, table):
    """
    Check the charge table of the termini against the ff19SB of OpenMM.

    The script stops if one of these conditions is not met:

    * Every N-terminal template is in exactly one family, and so is every C-terminal template except
      those in NO_C_TERMINUS.
    * The charged form of a template has the atoms of the template, and its charges sum to the
      charge of the template.
    * The neutral form of an N terminus has a charge of zero on H3, and its total charge is one unit
      lower. The neutral form of a C terminus also has HXT, and its total charge is one unit higher.
    * The atoms that a family does not switch have the same charge in both forms.
    * The members of a generic family have the same charges on the terminal main chain in each form.
      Their side chains have the charges of ff19SB on every atom except CB and its hydrogens.
    """
    micro = lambda q: int(round(q * 1_000_000))
    templates, families = table["templates"], table["families"]
    for terminus, prefix in (("N", "N"), ("C", "C")):
        expected = {t for t in ff._templates if t.startswith(prefix) and len(t) == 4
                    and ff._templates.get(t[1:]) is not None and t not in ("NME", "NHE")}
        expected -= {prefix + r for r in NO_C_TERMINUS} if terminus == "C" else set()
        listed = [m for f in families.values() if f["terminus"] == terminus for m in f["members"]]
        if sorted(listed) != sorted(expected) or len(set(listed)) != len(listed):
            raise SystemExit(f"the {terminus}-terminal families do not contain each template once: "
                             f"{sorted(set(listed) ^ expected)}")
    for family_name, family in families.items():
        terminus, switching = family["terminus"], set(family["switching"])
        generic = len(family["members"]) > 1
        main = None
        for name in family["members"]:
            entry, template = templates[name], ff._templates[name]
            if entry["family"] != family_name or entry["terminus"] != terminus:
                raise SystemExit(f"{name}: in the list of {family_name}, but with the label {entry['family']}")
            atoms = [a.name for a in template.atoms]
            charged, neutral = entry["charged"], entry["neutral"]
            if sorted(charged) != sorted(atoms):
                raise SystemExit(f"{name}: the atoms of the charged form differ from those of the template")
            neutral_atoms = atoms + (["HXT"] if terminus == "C" else [])
            if sorted(neutral) != sorted(neutral_atoms):
                raise SystemExit(f"{name}: the atoms of the neutral form differ from those of the "
                                 f"template{' and HXT' if terminus == 'C' else ''}")
            if terminus == "N" and neutral["H3"] != 0.0:
                raise SystemExit(f"{name}: H3 is not a dummy in the neutral form")
            total = round(sum(float(a.parameters["charge"]) for a in template.atoms))
            for form, want in ((charged, total), (neutral, total - 1 if terminus == "N" else total + 1)):
                if sum(micro(q) for q in form.values()) != want * 1_000_000:
                    raise SystemExit(f"{name}: the charges of a form do not add up to {want}")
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
                    raise SystemExit(f"{name}: the side chain differs from that of ff19SB outside the group of "
                                     f"CB: {off}")


def _terminal_acid(ff, base):
    """Return the acid of a C-terminal template, which ff19SB does not have.

    It is the template with HXT on OXT, and its carboxyl group has the types of ASH."""
    ash = {a.name: a for a in ff._templates["ASH"].atoms}
    retype = {name: ash[ash_name].type for name, ash_name in C_TERMINAL_ACID.values()}
    if ash[C_TERMINAL_ACID["carbon"][1]].type != next(a.type for a in base.atoms if a.name == "C"):
        raise SystemExit(f"{base.name}: the type of the carboxyl carbon is not that of ASH")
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
    """Add the N-terminal <Protons> blocks and the C-terminal templates with four placements.

    The docstring of the module describes them."""
    types = set()
    for name, entry in table["templates"].items():
        template = ff._templates[name]
        if entry["terminus"] == "N":
            element = _residue_element(residues, name)
            _check_template_element(element, template)
            amine = [a.name for a in template.atoms if a.name in ("H1", "H2", "H3")]
            # In the neutral amine, H3 is a dummy. The nitrogen of a secondary amine (proline) has
            # two invertomers, and no rotation converts one into the other. The other invertomer is
            # therefore a separate state, in which H2 is the dummy and H3 has the charge of H2.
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
                raise SystemExit(f"the ff19SB of OpenMM already has a residue template named {kind}")
            _check_template_element(_residue_element(residues, name), template)
            residue, hydroxyl_type, proton_type = _four_placement_residue(
                kind, template, _terminal_acid(ff, template), "OXT", "HXT", C_TERMINAL_PLACEMENTS,
                entry["charged"], entry["neutral"], lj, family=entry["family"])
            types.add((hydroxyl_type, proton_type))
            children = list(residues)
            residues.insert(children.index(_residue_element(residues, name)) + 1, residue)
    return types


def _shipped_representation_terms(shipped):
    """Return the HO-OH-HO angle and the OH-C-HO-HO improper of the carboxylates in amber10."""
    angle = next(a for a in shipped.iter("Angle")
                 if (a.get("type1"), a.get("type2"), a.get("type3")) == ("HO", "OH", "HO"))
    improper = next(t for t in shipped.iter("Improper")
                    if (t.get("type1"), t.get("type2"), t.get("type3"), t.get("type4")) == ("OH", "C", "HO", "HO"))
    torsions = next(f for f in shipped.iter("PeriodicTorsionForce") if improper in list(f))
    if torsions.get("ordering", "default") != "default" or improper.get("periodicity2") is not None:
        raise SystemExit("the carboxyl improper of the shipped file is not a single term in the default order")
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
        raise SystemExit("the hydroxyl groups of the C termini do not have the types of the carboxylates")
    angle, improper = _shipped_representation_terms(shipped)
    ET.SubElement(root.find("HarmonicAngleForce"), "Angle", angle=angle["angle"], class1=proton_type,
                  class2=hydroxyl_type, class3=proton_type, k=angle["k"])
    # The improper needs its own <PeriodicTorsionForce>. The one of ff19SB orders its impropers as
    # Amber does. This improper uses the default ordering of OpenMM, as in amber10-constph.xml, and
    # the ordering decides the order of its atoms.
    children = list(root)
    torsions = ET.Element("PeriodicTorsionForce")
    ET.SubElement(torsions, "Improper", class1=hydroxyl_type, class2=_carboxyl_carbon_type(ff), class3=proton_type,
                  class4=proton_type, **improper)
    root.insert(children.index(root.find("PeriodicTorsionForce")) + 1, torsions)
    root.insert(0, ET.Comment(
        # The text names the folder dev/ff19sb, in which these files were when the bundled file was
        # made. With the current folder, the output would differ from the bundled file.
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
    parser = argparse.ArgumentParser(description="Write the constant-pH ff19SB force field (see the beginning of "
                                                 "this file).")
    parser.add_argument("out", nargs="?", default=OUT, help="the output file (default: the file in the package)")
    main(parser.parse_args().out)

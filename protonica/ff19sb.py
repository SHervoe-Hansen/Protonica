"""
ff19sb.py: constant-pH protonation states with the full parameter set of Amber ff19SB.

Protonica's titration moves switch the parameters of a site between its protonation states along
global parameters that the NCMC program interpolates. The shipped constant-pH force field changes
only the charges between states, the convention of Amber's constant-pH module. Amber ff19SB (as
shipped with OpenMM, ``amber19/protein.ff19SB.xml``) defines each protonation form of a residue as
its own template (ASP and ASH, GLU and GLH, HID, HIE and HIP, LYS and LYN, CYS and CYM) with its
own atom types, so the two forms differ in their charges, in the Lennard-Jones parameters of the
atoms whose type changes, in the bonded terms among those atoms, and in the residue's CMAP map.
This module derives every protonation state of a titratable residue from the ff19SB templates and
makes all of those terms switch with the state:

* charges, sigma and epsilon are carried by the per-state :class:`~protonica.titration_data.Atom`
  parameters that :class:`~protonica.offsets.ProtonationLambdas` turns into parameter offsets of
  the ``NonbondedForce`` (particles and 1-4 exceptions alike);
* bonds, angles and torsions whose parameters differ between states are moved out of the harmonic
  and periodic forces into one ``CustomBondForce``, ``CustomAngleForce`` and ``CustomTorsionForce``
  per site, whose parameters are the state weights' linear blend of the per-state values;
* the residue's CMAP term is moved into a ``CustomCompoundBondForce`` that blends the per-state
  maps, tabulated as periodic two-dimensional functions.

The custom forces read the same ``protonica_lambda_<site>_<state>`` globals as the nonbonded
offsets, so the on-device NCMC program drives them without change, the work accumulated from the
total energy includes them, and every vertex of the switch is exactly the ff19SB residue of that
state (the terms of the dummy protons, which keep the parameters of the protonated template in
every state, add a state-independent constant). The deprotonated form keeps its protons as dummies
with zero charge and zero epsilon; the carboxylates have a single protonated state, the one of the
ff19SB template, rather than the four placements of the shipped constant-pH residues.

Because the templates change the backbone charges as well, a scaled 1-4 pair across the peptide
bond between two titratable residues depends on the states of both; its Coulomb part is moved into
a ``CustomBondForce`` that reads both sites' globals, and its Lennard-Jones part, which does not
change, stays in the ``NonbondedForce``.

Not covered in this iteration: tyrosine (ff19SB ships no deprotonated template), titratable
residues at a chain terminus (their templates carry no CMAP) and cysteines in a disulfide bridge,
which are skipped with a warning unless asked for; the hybrid engine, which refuses these states
since it decides its moves on the solute's nonbonded energy alone; and reference free energies,
which have to be calibrated for this parameter set and are passed in explicitly.

This software is part of the Protonica project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi

Institution: The University of Osaka

Copyright (c) 2025 Stefan Hervø-Hansen, Nobuyuki Matubayasi.
All rights reserved.

License: MIT License
See the LICENSE file for details.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

For citation details, see the `CITATION` file in the root directory.
"""
__author__ = "Stefan Hervø-Hansen"

import itertools
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import openmm as mm
from openmm import app
from openmm import unit as u

from .offsets import ProtonationLambdas
from .titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite

FF19SB_XML = "amber19/protein.ff19SB.xml"

#: Protonica site name -> (template with every proton, [(template of each state, proton count)]).
#: The first state is the reference state of the lambdas; the template with every proton is the
#: one the topology is built with.
RESIDUE_STATES: Dict[str, Tuple[str, List[Tuple[str, int]]]] = {
    "AS4": ("ASH", [("ASP", 0), ("ASH", 1)]),
    "GL4": ("GLH", [("GLU", 0), ("GLH", 1)]),
    "HIP": ("HIP", [("HIP", 2), ("HID", 1), ("HIE", 1)]),
    "LYS": ("LYS", [("LYS", 3), ("LYN", 2)]),
    "CYS": ("CYS", [("CYS", 1), ("CYM", 0)]),
}
#: Residue names (standard, ff19SB and constant-pH) -> Protonica site name.
NAME_TO_SITE: Dict[str, str] = {
    "ASP": "AS4", "ASH": "AS4", "AS4": "AS4", "GLU": "GL4", "GLH": "GL4", "GL4": "GL4",
    "HIS": "HIP", "HID": "HIP", "HIE": "HIP", "HIP": "HIP", "HSD": "HIP", "HSE": "HIP",
    "HSP": "HIP",
    "LYS": "LYS", "LYN": "LYS", "CYS": "CYS", "CYM": "CYS",
}
#: Standard residue name and hydrogen variant that make ``Modeller.addHydrogens`` add every proton.
_HYDROGEN_VARIANT: Dict[str, Tuple[str, str]] = {
    "AS4": ("ASP", "ASH"), "GL4": ("GLU", "GLH"), "HIP": ("HIS", "HIP"), "LYS": ("LYS", "LYS"),
    "CYS": ("CYS", "CYS"),
}
UNSUPPORTED = {"TYR": "ff19SB ships no deprotonated tyrosine template"}

_TWO_PI = 2.0 * math.pi


def load_ff19sb(*extra_files: str) -> app.ForceField:
    """The ff19SB force field shipped with OpenMM, plus water and ion files such as
    ``amber14/tip3p.xml``."""
    return app.ForceField(FF19SB_XML, *extra_files)


# ----------------------------------------------------------------------------------------------
# Per-state parameters from the templates
# ----------------------------------------------------------------------------------------------

@dataclass
class StateParameters:
    """
    Every parameter of one protonation state of a residue, keyed by atom name.

    Atoms of the preceding and following residue that enter a term are named ``-C`` and ``+N``
    (the only ones that can, through the peptide bond and the CMAP term). Bond keys are sorted
    pairs; angle and torsion keys are oriented so that the smaller of the tuple and its reverse is
    used, which identifies a term independently of the direction it was written in.
    """
    template: str
    proton_count: int
    atoms: Dict[str, NonBondedParams] = field(default_factory=dict)
    bonds: Dict[Tuple[str, ...], Tuple[float, float]] = field(default_factory=dict)        # (r0, k)
    angles: Dict[Tuple[str, ...], Tuple[float, float]] = field(default_factory=dict)   # (theta0, k)
    # per 4-tuple: [(n, phase, k), ...]
    torsions: Dict[Tuple[str, ...], List[Tuple[int, float, float]]] = field(default_factory=dict)
    # (the 8 atom names of the two dihedrals, map index, grid size, grid values)
    cmap: Optional[Tuple[Tuple[str, ...], int, int, np.ndarray]] = None
    dummies: Tuple[str, ...] = ()


def _oriented(names: Sequence[str]) -> Tuple[str, ...]:
    forward, backward = tuple(names), tuple(reversed(names))
    return min(forward, backward)


def _capped_topology(forcefield: app.ForceField, template_name: str) -> app.Topology:
    """ACE-X-NME built from the force field's own templates (parameters need no coordinates)."""
    # Reads the force field's parsed templates and atom types (private, but stable across the
    # OpenMM 7 and 8 series); the alternative, a PDB per template, would need coordinates.
    topology = app.Topology()
    chain = topology.addChain("A")
    residues_atoms = []
    for name in ("ACE", template_name, "NME"):
        template = forcefield._templates[name]
        residue = topology.addResidue(name, chain)
        atoms = [topology.addAtom(ta.name, forcefield._atomTypes[ta.type].element, residue)
                 for ta in template.atoms]
        for i, j in template.bonds:
            topology.addBond(atoms[i], atoms[j])
        residues_atoms.append({a.name: a for a in atoms})
    topology.addBond(residues_atoms[0]["C"], residues_atoms[1]["N"])
    topology.addBond(residues_atoms[1]["C"], residues_atoms[2]["N"])
    return topology


def extract_template_parameters(forcefield: app.ForceField, template_name: str,
                                proton_count: int = 0) -> StateParameters:
    """
    The parameters ff19SB gives the residue ``template_name`` in the capped tripeptide ACE-X-NME.

    Every bond, angle, torsion and CMAP term that involves at least one atom of the residue is
    collected; atoms of the caps enter as ``-C`` (the preceding carbonyl carbon) and ``+N`` (the
    following amide nitrogen) and are checked below to be the only cap atoms any such term uses.
    """
    topology = _capped_topology(forcefield, template_name)
    system = forcefield.createSystem(topology, nonbondedMethod=app.NoCutoff, constraints=None,
                                     rigidWater=False, removeCMMotion=False)
    atoms = list(topology.atoms())
    names: Dict[int, str] = {}
    for atom in atoms:
        if atom.residue.name == template_name:
            names[atom.index] = atom.name
        elif atom.residue.name == "ACE":
            names[atom.index] = "-" + atom.name
        else:
            names[atom.index] = "+" + atom.name
    own = {i for i, n in names.items() if not n.startswith(("-", "+"))}
    params = StateParameters(template=template_name, proton_count=proton_count)

    def involves(indices):
        return any(i in own for i in indices)

    def qualify(indices):
        # Cap atoms are tagged by their role; terms that reach them are checked to be the same in
        # every state (the backbone classes do not change), and only -C and +N, the two atoms the
        # CMAP term uses, are ever mapped onto a real neighbour.
        return tuple(names[i] for i in indices)

    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            for i in own:
                q, sigma, epsilon = force.getParticleParameters(i)
                params.atoms[names[i]] = NonBondedParams(q._value, sigma._value, epsilon._value)
        elif isinstance(force, mm.HarmonicBondForce):
            for b in range(force.getNumBonds()):
                p1, p2, r0, k = force.getBondParameters(b)
                if involves((p1, p2)):
                    params.bonds[tuple(sorted(qualify((p1, p2))))] = (r0._value, k._value)
        elif isinstance(force, mm.HarmonicAngleForce):
            for a in range(force.getNumAngles()):
                p1, p2, p3, t0, k = force.getAngleParameters(a)
                if involves((p1, p2, p3)):
                    params.angles[_oriented(qualify((p1, p2, p3)))] = (t0._value, k._value)
        elif isinstance(force, mm.PeriodicTorsionForce):
            for t in range(force.getNumTorsions()):
                p1, p2, p3, p4, n, phase, k = force.getTorsionParameters(t)
                if involves((p1, p2, p3, p4)):
                    params.torsions.setdefault(_oriented(qualify((p1, p2, p3, p4))), []).append(
                        (int(n), phase._value, k._value))
        elif isinstance(force, mm.CMAPTorsionForce):
            for t in range(force.getNumTorsions()):
                m, a1, a2, a3, a4, b1, b2, b3, b4 = force.getTorsionParameters(t)
                if involves((a1, a2, a3, a4, b1, b2, b3, b4)):
                    if params.cmap is not None:
                        raise ValueError(
                            f"{template_name}: more than one CMAP term touches the residue")
                    size, values = force.getMapParameters(m)
                    if isinstance(values, u.Quantity):
                        values = values.value_in_unit(u.kilojoule_per_mole)
                    grid = np.array([float(v) for v in values], dtype=float)
                    params.cmap = (qualify((a1, a2, a3, a4, b1, b2, b3, b4)), int(m), int(size),
                                   grid)
    for key in params.torsions:
        params.torsions[key].sort()
    return params


def residue_state_parameters(forcefield: app.ForceField, site_name: str) -> List[StateParameters]:
    """
    The protonation states of a titratable residue, each with the complete ff19SB parameters.

    The atom set of every state is that of the template with every proton; a proton the state's
    template lacks is a dummy with zero charge and zero epsilon that keeps the bonded terms and
    the sigma of the protonated template, so that its contribution is the same constant in every
    state. Terms that reach the neighbouring residues are required to be the same in every state
    (they are: the backbone classes do not change with the protonation), except the CMAP map.
    """
    if site_name in UNSUPPORTED:
        raise NotImplementedError(f"{site_name}: {UNSUPPORTED[site_name]}")
    if site_name not in RESIDUE_STATES:
        raise KeyError(f"{site_name!r} is not a titratable residue of this module; "
                       f"known: {sorted(RESIDUE_STATES)}")
    union_name, state_templates = RESIDUE_STATES[site_name]
    union = extract_template_parameters(forcefield, union_name)
    states = []
    for template, n_protons in state_templates:
        p = extract_template_parameters(forcefield, template, n_protons)
        dummies = tuple(sorted(set(union.atoms) - set(p.atoms)))
        if set(p.atoms) - set(union.atoms):
            raise ValueError(f"{template} has atoms the protonated template {union_name} lacks: "
                             f"{sorted(set(p.atoms) - set(union.atoms))}")
        full = StateParameters(template=template, proton_count=n_protons, dummies=dummies)
        for name in union.atoms:
            if name in p.atoms:
                full.atoms[name] = p.atoms[name]
            else:
                full.atoms[name] = NonBondedParams(0.0, union.atoms[name].sigma, 0.0)
        for kind in ("bonds", "angles", "torsions"):
            own_terms = getattr(p, kind)
            union_terms = getattr(union, kind)
            merged = dict(own_terms)
            for key, value in union_terms.items():
                if any(n in dummies for n in key):
                    if key in merged:
                        raise ValueError(
                            f"{template}: term {key} involves a dummy but exists in the state")
                    merged[key] = value
            missing = set(union_terms) - set(merged)
            extra = set(merged) - set(union_terms)
            if kind == "torsions":
                # The force field writes different torsion terms for the two type patterns (a
                # specific term in one, wildcard terms in the other): a 4-tuple without a term in
                # a state has zero energy there, which the blend represents as k = 0.
                for key in missing:
                    merged[key] = []
            elif missing or extra:
                raise ValueError(f"{template}: {kind} differ in their terms from {union_name}: "
                                 f"missing {sorted(missing)[:5]}, extra {sorted(extra)[:5]}")
            for key, value in merged.items():
                if any(n.startswith(("-", "+")) for n in key) and value != union_terms.get(key, []):
                    raise ValueError(
                        f"{template}: term {key} reaching a neighbour differs from {union_name}")
            setattr(full, kind, merged)
        if (p.cmap is None) != (union.cmap is None):
            raise ValueError(f"{template} and {union_name} disagree on having a CMAP term")
        if p.cmap is not None and p.cmap[0] != union.cmap[0]:
            raise ValueError(f"{template}: CMAP atoms {p.cmap[0]} differ from {union.cmap[0]}")
        full.cmap = p.cmap
        states.append(full)
    return states


def state_dependent_keys(states: Sequence[StateParameters]) -> Dict[str, List[Tuple[str, ...]]]:
    """
    The bond, angle and torsion keys whose parameters differ between any two states, and the
    CMAP atoms if the map does.
    """
    out: Dict[str, List[Tuple[str, ...]]] = {}
    for kind in ("bonds", "angles", "torsions"):
        keys = []
        all_keys = sorted({k for s in states for k in getattr(s, kind)})
        for key in all_keys:
            values = [getattr(s, kind).get(key, []) for s in states]
            if any(v != values[0] for v in values[1:]):
                keys.append(key)
        out[kind] = keys
    maps = {s.cmap[1] if s.cmap is not None else None for s in states}
    out["cmap"] = [states[0].cmap[0]] if (states[0].cmap is not None and len(maps) > 1) else []
    return out


# ----------------------------------------------------------------------------------------------
# Topology preparation and sites
# ----------------------------------------------------------------------------------------------

def _site_name_of(residue: app.topology.Residue) -> Optional[str]:
    return NAME_TO_SITE.get(residue.name)


def _copy_topology(topology: app.Topology) -> app.Topology:
    """A fresh Topology with the same chains, residues, atoms and bonds (Modeller edits in
    place)."""
    new = app.Topology()
    new.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())
    atoms = {}
    for chain in topology.chains():
        new_chain = new.addChain(chain.id)
        for residue in chain.residues():
            new_residue = new.addResidue(residue.name, new_chain, residue.id, residue.insertionCode)
            for atom in residue.atoms():
                atoms[atom] = new.addAtom(atom.name, atom.element, new_residue, atom.id)
    for bond in topology.bonds():
        new.addBond(atoms[bond[0]], atoms[bond[1]], bond.type, bond.order)
    return new


def prepare_topology(topology: app.Topology, positions, forcefield: app.ForceField,
                     titratable: Optional[Iterable[int]] = None,
                     add_hydrogens: bool = True) -> Tuple[app.Modeller, List[int]]:
    """
    Rename the titratable residues to the ff19SB template with every proton and add the protons.

    Parameters
    ----------
    topology, positions
        The input structure, with standard or Amber protonation-form residue names. The topology
        is copied, not modified.
    forcefield : ForceField
        The ff19SB force field, as from :func:`load_ff19sb`.
    titratable : iterable of int, optional
        Residue indices to titrate. By default every residue of a known kind that the module can
        handle is taken, and the ones it cannot (a tyrosine, a residue at a chain terminus, a
        cysteine in a disulfide bridge) are skipped with a warning; an index given explicitly for
        such a residue raises instead, and an index of a residue that is not titratable at all
        raises ``KeyError``.
    add_hydrogens : bool, default=True
        Run ``Modeller.addHydrogens`` with the protonated variant of every titratable residue
        (standard residues get their default hydrogens).

    Returns
    -------
    (Modeller, list of int)
        The modeller holding the prepared topology and positions, and the titratable residues'
        indices in it.

    Raises
    ------
    NotImplementedError
        For a tyrosine asked for explicitly.
    ValueError
        For a chain-terminal residue or a bridged cysteine asked for explicitly.
    KeyError
        For an explicit index that is not a titratable residue.
    """
    modeller = app.Modeller(_copy_topology(topology), positions)
    residues = list(modeller.topology.residues())
    requested = None if titratable is None else set(int(i) for i in titratable)
    if requested is not None:
        unknown = requested - {r.index for r in residues}
        if unknown:
            raise KeyError(f"residue indices {sorted(unknown)} are not in the topology")
    # A PDB with residue names the reader does not know (AS4, GL4, CYX) gets no peptide bonds for
    # them, and the preparation would fail much later inside Modeller: refuse it here.
    for chain in modeller.topology.chains():
        chain_residues = list(chain.residues())
        for previous, residue in zip(chain_residues, chain_residues[1:]):
            bonded = any({a.residue, b.residue} == {previous, residue}
                         for a, b in modeller.topology.bonds())
            if not bonded:
                raise ValueError(
                    f"residues {previous.index} {previous.name} and {residue.index} "
                    f"{residue.name} follow each other in chain {chain.id} but are not bonded; "
                    f"rename residues the PDB reader does not know (AS4, GL4, CYX) to ASP, GLU "
                    f"and CYS before reading")
    bridged = {atom.residue.index for a, b in modeller.topology.bonds()
               if a.residue is not b.residue and a.name == "SG" and b.name == "SG"
               for atom in (a, b)}
    chosen = []
    for residue in residues:
        asked = requested is not None and residue.index in requested
        if requested is not None and not asked:
            continue
        if residue.name in UNSUPPORTED:
            message = f"residue {residue.index} {residue.name}: {UNSUPPORTED[residue.name]}"
            if asked:
                raise NotImplementedError(message)
            warnings.warn(message + "; skipped")
            continue
        site = _site_name_of(residue)
        if site is None:
            if asked:
                raise KeyError(
                    f"residue {residue.index} {residue.name} is not a titratable residue")
            continue
        chain_residues = list(residue.chain.residues())
        if residue is chain_residues[0] or residue is chain_residues[-1]:
            message = (f"residue {residue.index} {residue.name} is at a chain terminus; the "
                       f"terminal "
                       f"templates carry no CMAP term and are not supported here")
            if asked:
                raise ValueError(message)
            warnings.warn(message + "; skipped")
            continue
        if residue.index in bridged:
            message = f"residue {residue.index} {residue.name} is in a disulfide bridge"
            if asked:
                raise ValueError(message)
            warnings.warn(message + "; skipped")
            continue
        chosen.append(residue.index)
    chosen_set = set(chosen)
    if add_hydrogens:
        variants: List[Optional[str]] = []
        for residue in residues:
            if residue.index in chosen_set:
                standard, variant = _HYDROGEN_VARIANT[_site_name_of(residue)]
                residue.name = standard
                variants.append(variant)
            else:
                variants.append(None)
        modeller.addHydrogens(forcefield, variants=variants)
    for residue in modeller.topology.residues():
        if residue.index in chosen_set:
            residue.name = RESIDUE_STATES[_site_name_of(residue)][0]
    return modeller, chosen


def build_sites(forcefield: app.ForceField, topology: app.Topology,
                residue_indices: Iterable[int],
                ) -> Tuple[List[TitrationSite], Dict[int, List[StateParameters]]]:
    """
    Titration sites with the full per-state parameters, bound to the topology's atom indices.

    Returns the sites and, per residue index, the :class:`StateParameters` of its states (which
    :func:`attach_state_dependent_terms` needs).
    """
    residues = {r.index: r for r in topology.residues()}
    sites, parameters = [], {}
    for index in residue_indices:
        residue = residues[index]
        site_name = _site_name_of(residue)
        if site_name is None:
            raise KeyError(f"residue {index} {residue.name} is not titratable here")
        union_name, state_templates = RESIDUE_STATES[site_name]
        if residue.name != union_name:
            raise ValueError(f"residue {index} is named {residue.name}; prepare_topology names it "
                             f"{union_name}")
        states = residue_state_parameters(forcefield, site_name)
        by_name = {a.name: a.index for a in residue.atoms()}
        missing = set(states[0].atoms) - set(by_name)
        if missing:
            raise ValueError(
                f"residue {index} {residue.name} lacks atoms {sorted(missing)} of the template")
        protonation_states = []
        for s in states:
            atoms = [Atom(name, by_name[name], NonBondedParams(p.charge, p.sigma, p.epsilon))
                     for name, p in s.atoms.items()]
            protonation_states.append(ProtonationState(atoms=atoms, proton_count=s.proton_count))
        current = [t for t, _ in state_templates].index(union_name)
        sites.append(TitrationSite(residue_index=index, residue_name=site_name,
                                   protonation_states=protonation_states, current_state=current))
        parameters[index] = states
    return sites, parameters


# ----------------------------------------------------------------------------------------------
# State-dependent bonded and CMAP terms
# ----------------------------------------------------------------------------------------------

def _weights(names: Sequence[str], n_states: int, reference: int) -> List[str]:
    """Expressions of the state weights in terms of the site's globals (reference = 1 - sum)."""
    others = [n for n in names]
    weights = []
    k = 0
    for s in range(n_states):
        if s == reference:
            weights.append("(1" + "".join(f"-{n}" for n in others) + ")" if others else "1")
        else:
            weights.append(others[k])
            k += 1
    return weights


def _periodic_grid(size: int, grid: np.ndarray) -> Tuple[int, List[float]]:
    """A CMAP grid (angles from 0 in steps of 2pi/size) as a (size+1)^2 grid closing the period."""
    n = size + 1
    values = [0.0] * (n * n)
    for j in range(n):
        for i in range(n):
            values[i + n * j] = float(grid[(i % size) + size * (j % size)])
    return n, values


@dataclass
class ReplacedTerms:
    """What :func:`attach_state_dependent_terms` moved into custom forces, for inspection."""
    bonds: Dict[int, List[int]] = field(default_factory=dict)       # site -> bond entries zeroed
    angles: Dict[int, List[int]] = field(default_factory=dict)
    torsions: Dict[int, List[int]] = field(default_factory=dict)
    cmap: Dict[int, int] = field(default_factory=dict)              # site -> CMAP entry redirected
    forces: Dict[int, List[mm.Force]] = field(default_factory=dict)  # site -> custom forces added
    # (site, site) -> exception entries whose charge product moved to a custom force
    cross_site: Dict[Tuple[int, int], List[int]] = field(default_factory=dict)
    cross_site_forces: List[mm.Force] = field(default_factory=list)


def attach_state_dependent_terms(system: mm.System, topology: app.Topology,
                                 sites: Sequence[TitrationSite],
                                 parameters: Dict[int, List[StateParameters]]) -> ReplacedTerms:
    """
    Move every bonded and CMAP term whose parameters differ between a site's states into custom
    forces that blend the per-state values with the site's lambda globals, and the Coulomb part of
    every scaled 1-4 pair shared by two sites into a custom force that reads both sites' globals.

    Must run before the ``Context`` is created and before
    :meth:`~protonica.offsets.ProtonationLambdas.register`, which adds the same globals to the
    ``NonbondedForce``; the reference state is state 0 of every site, as there. The original
    entries are zeroed in place (force constant 0; the CMAP term redirected to a zero map; the
    charge product of a shared 1-4 pair set to 0), so that the reference state is reproduced with
    every global at zero, as for the nonbonded offsets.

    Parameters
    ----------
    system : openmm.System
        The system built from the prepared topology; modified in place.
    topology : openmm.app.Topology
        The prepared topology (:func:`prepare_topology`).
    sites : sequence of TitrationSite
        The sites of :func:`build_sites`, in the order the simulation will use.
    parameters : dict
        The per-residue :class:`StateParameters` that :func:`build_sites` returned.

    Returns
    -------
    ReplacedTerms
        What was moved, for inspection.

    Raises
    ------
    NotImplementedError
        If a 1-4 pair shared by two sites has a state-dependent Lennard-Jones parameter on
        either atom (none does in ff19SB, where only side-chain atoms change type).
    """
    lambdas = ProtonationLambdas(sites)
    bond_force = angle_force = torsion_force = cmap_force = None
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce) and bond_force is None:
            bond_force = force
        elif isinstance(force, mm.HarmonicAngleForce) and angle_force is None:
            angle_force = force
        elif isinstance(force, mm.PeriodicTorsionForce) and torsion_force is None:
            torsion_force = force
        elif isinstance(force, mm.CMAPTorsionForce) and cmap_force is None:
            cmap_force = force
    bond_entries: Dict[Tuple[int, int], int] = {}
    if bond_force is not None:
        for b in range(bond_force.getNumBonds()):
            p1, p2, _, _ = bond_force.getBondParameters(b)
            bond_entries[tuple(sorted((p1, p2)))] = b
    angle_entries: Dict[Tuple[int, ...], int] = {}
    if angle_force is not None:
        for a in range(angle_force.getNumAngles()):
            p1, p2, p3 = angle_force.getAngleParameters(a)[:3]
            angle_entries[_oriented((p1, p2, p3))] = a
    torsion_entries: Dict[Tuple[int, ...], List[int]] = {}
    if torsion_force is not None:
        for t in range(torsion_force.getNumTorsions()):
            p1, p2, p3, p4 = torsion_force.getTorsionParameters(t)[:4]
            torsion_entries.setdefault(_oriented((p1, p2, p3, p4)), []).append(t)
    cmap_entries: Dict[Tuple[int, ...], int] = {}
    if cmap_force is not None:
        for t in range(cmap_force.getNumTorsions()):
            entry = cmap_force.getTorsionParameters(t)
            cmap_entries[tuple(entry[1:9])] = t
    residues = {r.index: r for r in topology.residues()}
    replaced = ReplacedTerms()
    zero_map = None
    for site_index, site in enumerate(sites):
        states = parameters[site.residue_index]
        residue = residues[site.residue_index]
        index_of = {a.name: a.index for a in residue.atoms()}
        # the neighbours through the peptide bonds
        for bond in topology.bonds():
            a, b = bond
            for x, y in ((a, b), (b, a)):
                if x.residue is residue and y.residue is not residue:
                    if x.name == "N" and y.name == "C":
                        index_of["-C"] = y.index
                    elif x.name == "C" and y.name == "N":
                        index_of["+N"] = y.index
        keys = state_dependent_keys(states)
        names = lambdas.site_names(site_index)
        reference = lambdas._reference_index(site)
        n_states = len(states)
        weights = _weights(names, n_states, reference)
        defaults = lambdas.vertex(site_index, site.current_state)
        added: List[mm.Force] = []

        def add_globals(force):
            for name in names:
                force.addGlobalParameter(name, defaults[name])

        def indices(key):
            return tuple(index_of[n] for n in key)

        if keys["bonds"]:
            if bond_force is None:
                raise ValueError(
                    "the System has no HarmonicBondForce for the state-dependent bonds")
            kk = " + ".join(f"{w}*k{s}" for s, w in enumerate(weights))
            rr = " + ".join(f"{w}*r{s}" for s, w in enumerate(weights))
            force = mm.CustomBondForce(f"0.5*kk*(r-rr)^2; kk = {kk}; rr = {rr}")
            for s in range(n_states):
                force.addPerBondParameter(f"k{s}")
                force.addPerBondParameter(f"r{s}")
            add_globals(force)
            zeroed = []
            for key in keys["bonds"]:
                idx = tuple(sorted(indices(key)))
                entry = bond_entries[idx]
                p1, p2, r0, k = bond_force.getBondParameters(entry)
                bond_force.setBondParameters(entry, p1, p2, r0, 0.0)
                per = []
                for s in states:
                    r0s, ks = s.bonds[key]
                    per += [ks, r0s]
                force.addBond(idx[0], idx[1], per)
                zeroed.append(entry)
            force.setName(f"protonica_ff19sb_bonds_{site_index}")
            system.addForce(force)
            added.append(force)
            replaced.bonds[site_index] = zeroed
        if keys["angles"]:
            kk = " + ".join(f"{w}*k{s}" for s, w in enumerate(weights))
            tt = " + ".join(f"{w}*t{s}" for s, w in enumerate(weights))
            force = mm.CustomAngleForce(f"0.5*kk*(theta-tt)^2; kk = {kk}; tt = {tt}")
            for s in range(n_states):
                force.addPerAngleParameter(f"k{s}")
                force.addPerAngleParameter(f"t{s}")
            add_globals(force)
            zeroed = []
            for key in keys["angles"]:
                idx = indices(key)
                entry = angle_entries[_oriented(idx)]
                p1, p2, p3, t0, k = angle_force.getAngleParameters(entry)
                angle_force.setAngleParameters(entry, p1, p2, p3, t0, 0.0)
                per = []
                for s in states:
                    t0s, ks = s.angles[key]
                    per += [ks, t0s]
                force.addAngle(idx[0], idx[1], idx[2], per)
                zeroed.append(entry)
            force.setName(f"protonica_ff19sb_angles_{site_index}")
            system.addForce(force)
            added.append(force)
            replaced.angles[site_index] = zeroed
        if keys["torsions"]:
            kk = " + ".join(f"{w}*k{s}" for s, w in enumerate(weights))
            pp = " + ".join(f"{w}*p{s}" for s, w in enumerate(weights))
            force = mm.CustomTorsionForce(f"kk*(1+cos(n*theta-pp)); kk = {kk}; pp = {pp}")
            force.addPerTorsionParameter("n")
            for s in range(n_states):
                force.addPerTorsionParameter(f"k{s}")
                force.addPerTorsionParameter(f"p{s}")
            add_globals(force)
            zeroed = []
            for key in keys["torsions"]:
                idx = indices(key)
                entries = torsion_entries.get(_oriented(idx), [])
                for entry in entries:
                    p1, p2, p3, p4, n, phase, k = torsion_force.getTorsionParameters(entry)
                    torsion_force.setTorsionParameters(entry, p1, p2, p3, p4, n, phase, 0.0)
                    zeroed.append(entry)
                periodicities = sorted({n for s in states for (n, _, _) in s.torsions.get(key, [])})
                for n in periodicities:
                    per = [float(n)]
                    phase_any = next(ph for s in states for (nn, ph, _) in s.torsions.get(key, [])
                                     if nn == n)
                    for s in states:
                        terms = [(ph, k) for (nn, ph, k) in s.torsions.get(key, []) if nn == n]
                        if len(terms) > 1:
                            raise ValueError(
                                f"{key}: periodicity {n} appears twice in {s.template}")
                        ph, k = terms[0] if terms else (phase_any, 0.0)
                        per += [k, ph]
                    force.addTorsion(idx[0], idx[1], idx[2], idx[3], per)
            force.setName(f"protonica_ff19sb_torsions_{site_index}")
            system.addForce(force)
            added.append(force)
            replaced.torsions[site_index] = zeroed
        if keys["cmap"]:
            if cmap_force is None:
                raise ValueError("the System has no CMAPTorsionForce for the state-dependent CMAP")
            key = keys["cmap"][0]
            idx = indices(key)
            entry = cmap_entries[idx]
            if zero_map is None:
                size = cmap_force.getMapParameters(0)[0]
                zero_map = cmap_force.addMap(size, [0.0] * (size * size))
            cmap_force.setTorsionParameters(entry, zero_map, *idx)
            terms = " + ".join(f"{w}*cmap{s}(phiw, psiw)" for s, w in enumerate(weights))
            force = mm.CustomCompoundBondForce(
                5, f"{terms}; phiw = phi + {_TWO_PI!r}*step(-phi); "
                   f"psiw = psi + {_TWO_PI!r}*step(-psi); "
                   f"phi = dihedral(p1,p2,p3,p4); psi = dihedral(p2,p3,p4,p5)")
            for s, state in enumerate(states):
                _, _, size, grid = state.cmap
                n, values = _periodic_grid(size, grid)
                function = mm.Continuous2DFunction(n, n, values, 0.0, _TWO_PI, 0.0, _TWO_PI, True)
                force.addTabulatedFunction(f"cmap{s}", function)
            add_globals(force)
            # phi = -C, N, CA, C ; psi = N, CA, C, +N : the five distinct atoms in order
            force.addBond([idx[0], idx[1], idx[2], idx[3], idx[7]], [])
            force.setName(f"protonica_ff19sb_cmap_{site_index}")
            system.addForce(force)
            added.append(force)
            replaced.cmap[site_index] = entry
        replaced.forces[site_index] = added
    _attach_cross_site_coulomb(system, sites, lambdas, replaced)
    return replaced


# 1/(4 pi eps0) in kJ/mol nm / e^2, as OpenMM's SimTKOpenMMRealType.h defines it
_ONE_4PI_EPS0 = 138.93545764438198


def _attach_cross_site_coulomb(system: mm.System, sites: Sequence[TitrationSite],
                               lambdas: ProtonationLambdas, replaced: ReplacedTerms) -> None:
    """
    Scaled 1-4 pairs whose two atoms belong to two different sites: the charge product depends
    on both states, which no single-global offset can carry, so the Coulomb part goes into one
    ``CustomBondForce`` per pair of sites and the exception keeps only its Lennard-Jones part.
    """
    nb = next((f for f in system.getForces() if isinstance(f, mm.NonbondedForce)), None)
    if nb is None or len(sites) < 2:
        return
    site_of: Dict[int, int] = {}
    charges: Dict[int, List[float]] = {}            # atom -> charge per state of its site
    lj: Dict[int, set] = {}
    for site_index, site in enumerate(sites):
        for state in site.protonation_states:
            for atom in state.atoms:
                site_of[atom.index] = site_index
                charges.setdefault(atom.index, []).append(atom.nonbonded_params.charge)
                lj.setdefault(atom.index, set()).add(
                    (atom.nonbonded_params.sigma, atom.nonbonded_params.epsilon))
    forces: Dict[Tuple[int, int], mm.CustomBondForce] = {}
    for e in range(nb.getNumExceptions()):
        p1, p2, qq, sigma, epsilon = nb.getExceptionParameters(e)
        if p1 not in site_of or p2 not in site_of or site_of[p1] == site_of[p2]:
            continue
        qq = qq.value_in_unit(u.elementary_charge ** 2)
        if abs(qq) < 1e-12 and epsilon.value_in_unit(u.kilojoule_per_mole) < 1e-12:
            continue                                            # an exclusion
        if abs(qq) < 1e-12:
            continue                                            # already moved
        if len(lj[p1]) > 1 or len(lj[p2]) > 1:
            raise NotImplementedError(
                f"the 1-4 pair of atoms {p1} and {p2} is shared by two sites and changes its "
                f"Lennard-Jones parameters with the state; only the Coulomb part can be moved")
        q1 = nb.getParticleParameters(p1)[0].value_in_unit(u.elementary_charge)
        q2 = nb.getParticleParameters(p2)[0].value_in_unit(u.elementary_charge)
        scale = qq / (q1 * q2) if abs(q1 * q2) > 1e-9 else 1.0 / 1.2
        a, b = sorted((site_of[p1], site_of[p2]))
        if a == site_of[p2]:
            p1, p2 = p2, p1
        key = (a, b)
        if key not in forces:
            wa = _weights(lambdas.site_names(a), len(sites[a].protonation_states),
                          lambdas._reference_index(sites[a]))
            wb = _weights(lambdas.site_names(b), len(sites[b].protonation_states),
                          lambdas._reference_index(sites[b]))
            qa = " + ".join(f"{w}*qa{i}" for i, w in enumerate(wa))
            qb = " + ".join(f"{w}*qb{j}" for j, w in enumerate(wb))
            force = mm.CustomBondForce(f"{_ONE_4PI_EPS0!r}*scale*qa*qb/r; qa = {qa}; qb = {qb}")
            force.addPerBondParameter("scale")
            for i in range(len(wa)):
                force.addPerBondParameter(f"qa{i}")
            for j in range(len(wb)):
                force.addPerBondParameter(f"qb{j}")
            for site_index in (a, b):
                defaults = lambdas.vertex(site_index, sites[site_index].current_state)
                for name in lambdas.site_names(site_index):
                    force.addGlobalParameter(name, defaults[name])
            force.setName(f"protonica_ff19sb_coulomb14_{a}_{b}")
            system.addForce(force)
            forces[key] = force
            replaced.cross_site_forces.append(force)
        forces[key].addBond(p1, p2, [scale] + charges[p1] + charges[p2])
        nb.setExceptionParameters(e, p1, p2, 0.0, sigma, epsilon)
        replaced.cross_site.setdefault(key, []).append(e)


# ----------------------------------------------------------------------------------------------
# One call for the whole preparation
# ----------------------------------------------------------------------------------------------

def build_ff19sb_titration(topology: app.Topology, positions,
                           forcefield: Optional[app.ForceField] = None,
                           titratable: Optional[Iterable[int]] = None, add_hydrogens: bool = True,
                           **create_system_kwargs: Any):
    """
    Prepare a structure for constant-pH MD with ff19SB.

    Renames and protonates the titratable residues (:func:`prepare_topology`), builds the System
    with ``forcefield.createSystem(topology, **create_system_kwargs)``, builds the titration sites
    with the full per-state parameters (:func:`build_sites`) and moves the state-dependent bonded
    and CMAP terms into custom forces (:func:`attach_state_dependent_terms`). The result goes to
    :class:`~protonica.cphsimulation.CpHSimulation` as ``(topology, system, integrator, sites)``,
    with ``reference_energies`` passed explicitly, since none are calibrated for ff19SB.

    Returns
    -------
    (Topology, positions, System, list of TitrationSite, ReplacedTerms)
    """
    forcefield = forcefield if forcefield is not None else load_ff19sb()
    modeller, chosen = prepare_topology(topology, positions, forcefield, titratable, add_hydrogens)
    system = forcefield.createSystem(modeller.topology, **create_system_kwargs)
    sites, parameters = build_sites(forcefield, modeller.topology, chosen)
    replaced = attach_state_dependent_terms(system, modeller.topology, sites, parameters)
    return modeller.topology, modeller.positions, system, sites, replaced

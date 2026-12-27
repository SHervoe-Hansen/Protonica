"""
modeller.py: Provides the CpHModeller class, an OpenMM Modeller that makes the residues and
termini of a structure titratable and hands out their titration sites.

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

import functools
import inspect
import itertools
import math
import os
import re
from collections import Counter
from dataclasses import replace
from io import StringIO
from math import atan2, degrees
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple
from xml.etree import ElementTree
from xml.sax.saxutils import quoteattr

import numpy as np
import openmm
from openmm import (Context, LocalEnergyMinimizer, MinimizationReporter, NonbondedForce, OpenMMException, Platform, Vec3,
                    VerletIntegrator, app)
# openmm.unit defines its units dynamically, so static analysis cannot see these names
# noinspection PyUnresolvedReferences
from openmm.unit import Quantity, kilojoule_per_mole, nanometer

from ._quantities import checkedPH
from ._warnings import warnTheScript as _warn
from .cphforcefield import CpHForceField
from .titration_data import ProtonationState, TitrationSite, favoredState, modelPKas

__all__ = ["CpHModeller", "TITRATABLE_NAME_MAP"]

# ---------------------------------------------------------------------------
# Canonical residue-name mapping (single source of truth).
#
# Maps any recognized residue name -- whether a *standard* name (ASP, GLU, HIS)
# or a *constant-pH* name (AS4, GL4, HIP) -- to the titratable template name
# used by the constant-pH force field (the residue that carries the <Protons>
# block). This makes the preparation robust to inputs prepared either from a plain
# PDB (standard names) or from AMBER/tleap (constant-pH names such as the
# ``*_leap.pdb`` reference structures).
#
# The value is what the residue is renamed to in ``CpHModeller.addTitratableHydrogens``;
# entries that map to themselves (e.g. AS4 -> AS4, CYS -> CYS) are therefore
# idempotent and simply mark the residue as already being in titratable form.
# The keys are also the names that ``residues=`` of that method takes.
# ---------------------------------------------------------------------------
TITRATABLE_NAME_MAP: Dict[str, str] = {
    # aspartate / glutamate carboxylates (5-state syn/anti dummy-proton model). The names of
    # the protonated acids, ASH and GLH, are those of such a residue as well: its proton gives
    # way to the four dummies. (OpenMM's PDBFile reads them as ASP and GLU; a topology of
    # AmberPrmtopFile keeps them.)
    "ASP": "AS4", "AS4": "AS4", "ASH": "AS4",
    "GLU": "GL4", "GL4": "GL4", "GLH": "GL4",
    # histidine: the AMBER tautomer names (HIS/HID/HIE) and the CHARMM names
    # (HSD/HSE/HSP, as written by CHARMM-GUI) all collapse onto the fully-protonated
    # HIP model.
    "HIS": "HIP", "HID": "HIP", "HIE": "HIP", "HIP": "HIP",
    "HSD": "HIP", "HSE": "HIP", "HSP": "HIP",
    # cysteine: thiol (CYS) and thiolate (CYM). CYX is deliberately EXCLUDED -- a
    # disulfide-bonded cysteine is covalently locked and cannot titrate. OpenMM's PDBFile
    # renames CYX -> CYS on load (see pdbNames.xml), so a disulfide can arrive as a plain
    # CYS; any cysteine whose SG is bonded to another residue is therefore left out as well
    # (see :func:`_boundCysteines`).
    "CYS": "CYS", "CYM": "CYS",
    # tyrosine
    "TYR": "TYR",
    # lysine: protonated (LYS) and neutral (LYN)
    "LYS": "LYS", "LYN": "LYS",
}


def _titratableNames(forcefield: CpHForceField) -> Dict[str, str]:
    """
    The names of the residues whose side chains titrate with a force field, each with the template that it titrates on: those of
    :data:`TITRATABLE_NAME_MAP`, and under their own names all others that the force field has protonation states for. (The templates of
    chain ends have states as well. They belong to a family.)
    """
    known = {*TITRATABLE_NAME_MAP, *TITRATABLE_NAME_MAP.values(), *forcefield.protonationFamilies}
    return {**TITRATABLE_NAME_MAP, **{name: name for name in forcefield.protonationStates if name not in known}}


def _isNucleotide(atoms: Iterable[Any]) -> bool:
    """Whether the atoms are those of a nucleotide. The bundled amber10 has states for some, and Protonica no pKa: they titrate if they are named."""
    return any(atom.name == "C4'" for atom in atoms)


# The hydrogens that Modeller has from the template of a force field and not from a file, by residue: another force field may have others.
_KNOWN_FROM_TEMPLATES: Dict[str, Any] = {}


@functools.lru_cache(maxsize=None)
def _knownToOpenMM() -> FrozenSet[str]:
    """The residues that OpenMM has hydrogens for. ``Modeller`` does not tell before its first ``addHydrogens()``, which loads them."""
    root = ElementTree.parse(os.path.join(os.path.dirname(app.__file__), "data", "hydrogens.xml")).getroot()
    return frozenset(residue.get("name", "") for residue in root.findall("Residue"))


def _defineHydrogens(forcefield: CpHForceField, names: Iterable[str]) -> None:
    """Tell ``Modeller.addHydrogens`` of the hydrogens of residues that it has no definitions for, as their templates have them."""
    for name in sorted(set(names) - _knownToOpenMM()):
        if name in app.Modeller._residueHydrogens and app.Modeller._residueHydrogens[name] is not _KNOWN_FROM_TEMPLATES.get(name):
            continue
        atoms = forcefield._templates[name].atoms
        hydrogens = "".join(f"<H name={quoteattr(atom.name)} parent={quoteattr(atoms[atom.bondedTo[0]].name)}/>"
                            for atom in atoms if atom.element is not None and atom.element.symbol == "H" and atom.bondedTo)
        app.Modeller.loadHydrogenDefinitions(StringIO(f"<Residues><Residue name={quoteattr(name)}>{hydrogens}</Residue></Residues>"))
        _KNOWN_FROM_TEMPLATES[name] = app.Modeller._residueHydrogens[name]

# The constant-pH name every histidine maps to (the doubly-protonated form). Histidine needs
# special handling when its hydrogens are added: OpenMM's hydrogen definitions are keyed on the
# base name "HIS" (HID/HIE/HIP are variants of it), so His is canonicalized to "HIS" while its
# hydrogens are added -- with the addHydrogens variant forced to this name -- and only renamed
# to it afterwards. That is what lets a neutral or hydrogen-free histidine (e.g. straight from
# x-ray) be built up to the doubly-protonated state the constant-pH model titrates.
HISTIDINE_CPH_NAME = "HIP"

#: The variant of OpenMM's hydrogen definitions that a selected residue is given, by the name it
#: titrates under: the one with all of its protons. ``Modeller.addHydrogens`` chooses by its pH for
#: a residue without a variant (a lysine above pH 10 gets two of its three protons, a cysteine above
#: 8.5 no HG), and a site needs every proton its states name. Tyrosine has no variants, and AS4 and
#: GL4 have definitions of their own (``data/carboxylprotons.xml``).
_FORCED_VARIANTS: Dict[str, str] = {HISTIDINE_CPH_NAME: "HIP", "LYS": "LYS", "CYS": "CYS"}

#: The residues whose form ``Modeller.addHydrogens`` chooses by its pH alone: the hydrogen that
#: decides it, the highest pH at which it is added, and AMBER's name of the form that is not the one
#: of pH 7. AMBER's force fields have residue templates of those four forms inside a chain and none
#: at a chain end (see :func:`_formsWithoutTemplate`).
_FORMS_BY_PH: Dict[str, Tuple[str, float, str]] = {
    "ASP": ("HD2", 4.4, "ASH"), "GLU": ("HE2", 4.4, "GLH"), "CYS": ("HG", 8.5, "CYM"), "LYS": ("HZ3", 10.0, "LYN"),
}

#: The highest pH at which ``Modeller.addHydrogens`` gives a histidine both of its ring protons.
_HISTIDINE_PROTONATED_TO = 6.5


# ---------------------------------------------------------------------------
# Carboxyl dummy-proton geometry, per constant-pH residue.
#
# For each residue this records the two carbons defining the C-C-O-H dihedral used
# to classify a carboxyl proton's orientation, plus, for each carboxyl oxygen, its
# ordered proton pair ``(h_cis, h_trans)`` where ``h_cis`` targets ~0 deg and
# ``h_trans`` targets ~180 deg (dihedral measured with the standard convention of
# :func:`_dihedral_deg`, i.e. the same convention as OpenMM's CustomTorsionForce).
#
# The assignment follows the AMBER/tleap reference structures
# (``tests/amber/*_leap.pdb``): there, the SECOND-numbered proton on each oxygen
# (HD12/HD22, HE12/HE22) sits near 0 deg and the FIRST-numbered (HD11/HD21,
# HE11/HE21) near 180 deg. :func:`_orientCarboxylProtons` restores exactly
# this assignment, so a structure re-protonated here reproduces the AMBER
# dummy-proton placement. The two positions are energetically degenerate in this
# model, so the choice is purely a convention -- we adopt AMBER's.
#
# Vocabulary trap: "cis"/"trans" HERE read the C-C-O-H dihedral. Chemistry's syn/anti
# for a carboxylic acid reads H-O-C=O instead, and for the planar carboxyl the two
# dihedrals differ by exactly 180 deg -- so this table's "trans" protons (the
# first-numbered HD11/HD21, HE11/HE21) are chemistry's syn (Z), the rotamer ~2 kcal/mol
# more stable in water that carries ~95% of the titration macrostate, and "cis" is
# anti (E). calibration.carboxylateSymmetryReport labels by the chemistry convention;
# mixing the two conventions is how its labels were once swapped.
# ---------------------------------------------------------------------------
CARBOXYL_GEOMETRY: Dict[str, Dict[str, Any]] = {
    "AS4": {
        "carbons": ("CB", "CG"),
        "oxygens": (
            ("OD1", ("HD12", "HD11")),   # HD12 ~0 deg (cis), HD11 ~180 deg (trans)
            ("OD2", ("HD22", "HD21")),
        ),
    },
    "GL4": {
        "carbons": ("CG", "CD"),
        "oxygens": (
            ("OE1", ("HE12", "HE11")),
            ("OE2", ("HE22", "HE21")),
        ),
    },
}


# ---------------------------------------------------------------------------
# Titratable termini (the termini of ff19SB-constph.xml).
#
# An N terminus titrates on its own residue template (NALA, NGLY, ...), whose <Protons> block holds
# the charged amine and the neutral one with H3 a dummy. A C terminus titrates on a four-placement
# template CX4 (CALA4, ...): the C-terminal template with two dummy protons on each carboxyl oxygen,
# which the preparation adds -- HO1/HO2 on O and HXT1/HXT2 on OXT, on each oxygen the first-numbered
# one trans in the CA-C-O-H dihedral (chemistry's syn) and the second cis, as for AS4/GL4. A terminal
# residue keeps its name; its atoms take the names of the template OpenMM matches it to (an N-terminal
# proton read as "H" becomes "H1", say), which are the names its protonation states use.
# ---------------------------------------------------------------------------
C_TERMINAL_GEOMETRY: Dict[str, Any] = {
    "carbons": ("CA", "C"),
    "oxygens": (
        ("O", ("HO2", "HO1")),       # HO2 ~0 deg (cis), HO1 ~180 deg (trans)
        ("OXT", ("HXT2", "HXT1")),
    ),
}
#: where a new carboxyl dummy proton is put: ff19SB's OH-HO bond and C-OH-HO angle
_HYDROXYL_BOND_NM = 0.096
_HYDROXYL_ANGLE_DEG = 113.0
#: residue name -> the residue types (ff19SB names) it may be at a chain end, where they differ
_TERMINAL_RESIDUE_TYPES: Dict[str, Tuple[str, ...]] = {
    "HIS": ("HID", "HIE", "HIP"), "HID": ("HID",), "HIE": ("HIE",), "HIP": ("HIP",),
    "HSD": ("HID",), "HSE": ("HIE",), "HSP": ("HIP",),
}
#: the names of a C terminus's four dummy carboxyl protons
_C_TERMINAL_DUMMIES = ("HO1", "HO2", "HXT1", "HXT2")


#: the longest a peptide bond may be for two residues whose topology lacks it to count as linked
_PEPTIDE_BOND_NM = 0.2

# ---------------------------------------------------------------------------
# The bonds of AS4 and GL4, for a structure that comes without them.
#
# PDBFile bonds the atoms of the residues it knows by their names, and AS4 and GL4 are not among
# them: a PDB file from tleap, which writes no CONECT records for them, is read with these two
# residues unbonded. (Protonica does not register the names with ``Topology.loadBondDefinitions``:
# once registered, PDBFile bonds the C of one such residue to the N of the next whatever their
# distance, chain breaks included.) The table holds the bonds of the two residue templates of the
# constant-pH force fields; the bonds of a chain end are added where its atoms are there.
# ---------------------------------------------------------------------------
_MAIN_CHAIN_BONDS: Tuple[Tuple[str, str], ...] = (
    ("N", "CA"), ("N", "H"), ("CA", "HA"), ("CA", "CB"), ("CA", "C"), ("C", "O"),
    ("CB", "HB2"), ("CB", "HB3"),
)
_REPAIR_BONDS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "AS4": _MAIN_CHAIN_BONDS + (
        ("CB", "CG"), ("CG", "OD1"), ("CG", "OD2"),
        ("OD1", "HD11"), ("OD1", "HD12"), ("OD2", "HD21"), ("OD2", "HD22"),
    ),
    "GL4": _MAIN_CHAIN_BONDS + (
        ("CB", "CG"), ("CG", "HG2"), ("CG", "HG3"), ("CG", "CD"), ("CD", "OE1"), ("CD", "OE2"),
        ("OE1", "HE11"), ("OE1", "HE12"), ("OE2", "HE21"), ("OE2", "HE22"),
    ),
}
_TERMINAL_REPAIR_BONDS: Tuple[Tuple[str, str], ...] = (("N", "H1"), ("N", "H2"), ("N", "H3"), ("C", "OXT"))

#: the water boxes of ``Modeller.addSolvent`` that stand in for the models it has none for: the
#: geometry becomes the model's own once the force field's constraints are applied
_WATER_BOXES: Dict[str, str] = {"opc": "tip4pew", "opc3": "tip3p"}

#: the hydrogen definitions of AS4 and GL4, which ``Modeller.addHydrogens`` needs to know of
_HYDROGEN_DEFINITIONS = str(Path(__file__).resolve().parent / "data" / "carboxylprotons.xml")
app.Modeller.loadHydrogenDefinitions(_HYDROGEN_DEFINITIONS)


def _norm180(angle: float) -> float:
    """Wrap an angle in degrees to the half-open interval (-180, 180]."""
    return ((angle + 180.0) % 360.0) - 180.0


def _near_trans(angle: float, threshold_deg: float = 90.0) -> bool:
    """True if the (wrapped) dihedral is closer to 180 deg than to 0 deg."""
    return abs(_norm180(angle)) > threshold_deg


# -------------------------
# Internal helper functions
# -------------------------
def _as_array(point) -> np.ndarray:
    """A point (a ``Vec3`` or a positions-array row, with or without its length unit) in nanometers."""
    if isinstance(point, Quantity):
        point = point.value_in_unit(nanometer)
    return np.asarray(point, dtype=float)


def _vec(a: Vec3, b: Vec3) -> np.ndarray:
    """
    Return the vector from point `a` to point `b` as a NumPy array.

    Parameters
    ----------
    a : openmm.Vec3 or array_like
        Starting point (a ``Vec3`` or a row of a positions array).
    b : openmm.Vec3 or array_like
        Ending point.

    Returns
    -------
    numpy.ndarray, shape (3,)
        The Cartesian vector `b - a` in nanometers.
    """
    return _as_array(b) - _as_array(a)


def _dihedral_deg(p1: Vec3, p2: Vec3, p3: Vec3, p4: Vec3) -> float:
    """
    Compute a dihedral angle in degrees defined by four points.

    The angle is computed using the standard geometric definition of the
    torsion around the bond connecting points `p2`–`p3`.

    Parameters
    ----------
    p1, p2, p3, p4 : openmm.Vec3 or array_like
        Four points defining the dihedral angle: ``Vec3`` or rows of a positions array, in
        nanometers or carrying a length unit.

    Returns
    -------
    float
        Dihedral angle in degrees within the range (-180°, 180°).

    Notes
    -----
    The implementation normalizes the central bond vector and projects the
    adjacent bond vectors into the perpendicular plane. The angle is computed
    via `atan2` to preserve the correct sign convention, and matches OpenMM's
    ``CustomTorsionForce`` ``theta`` (IUPAC) convention. (The final bond vector is
    ``p4 - p3``; using ``p3 - p4`` here would offset every result by 180 deg and
    silently disagree with OpenMM torsions.)
    """
    b0 = _vec(p2, p1)
    b1 = _vec(p2, p3)
    b2 = _vec(p3, p4)

    # normalize b1 for projection
    b1_norm = b1 / np.linalg.norm(b1)

    # components perpendicular to b1
    v = b0 - np.dot(b0, b1_norm) * b1_norm
    w = b2 - np.dot(b2, b1_norm) * b1_norm

    x = np.dot(v, w)
    y = np.dot(np.cross(b1_norm, v), w)
    angle = atan2(y, x)  # radians
    return float(degrees(angle))


def _rotate_about_axis(point: Vec3, axis_start: Vec3, axis_end: Vec3, angle_deg: float) -> Vec3:
    """
    Rotate `point` about the line through `axis_start` -> `axis_end` by `angle_deg` degrees.

    Used to move a carboxyl dummy proton between the cis (~0 deg) and trans (~180 deg)
    dihedral basins by rotating it 180 deg about the C-O bond axis. Because the oxygen lies
    on the rotation axis, this changes only the ``C-C-O-H`` dihedral: the O-H bond length
    and the C-O-H angle (both measured at a point on the axis) are preserved exactly.

    Parameters
    ----------
    point : openmm.Vec3 or array_like
        The point to rotate: a ``Vec3`` or a row of a positions array, in nanometers or
        carrying a length unit.
    axis_start, axis_end : openmm.Vec3 or array_like
        Two points defining the rotation axis. For the carboxyl dihedral flip these are the
        second carbon and the oxygen (``C(2)`` and ``O``).
    angle_deg : float
        Rotation angle in degrees.

    Returns
    -------
    openmm.Vec3
        The rotated point as plain numbers in nanometers (an input carrying a length unit is
        converted to nanometers first).
    """
    p = _as_array(point)
    a = _as_array(axis_start)
    b = _as_array(axis_end)
    axis = b - a
    axis = axis / np.linalg.norm(axis)
    v = p - a
    theta = np.radians(angle_deg)
    # Rodrigues' rotation formula.
    rotated = (v * np.cos(theta)
               + np.cross(axis, v) * np.sin(theta)
               + axis * np.dot(axis, v) * (1.0 - np.cos(theta)))
    result = a + rotated
    return Vec3(float(result[0]), float(result[1]), float(result[2]))


def _place_atom(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond: float, angle_deg: float,
                torsion_deg: float) -> np.ndarray:
    """The position of D with |CD| = ``bond``, angle B-C-D and dihedral A-B-C-D (nm, degrees)."""
    angle, torsion = np.radians(angle_deg), np.radians(torsion_deg)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d = np.array([-bond * np.cos(angle), bond * np.sin(angle) * np.cos(torsion),
                  bond * np.sin(angle) * np.sin(torsion)])
    return c + d[0] * bc + d[1] * m + d[2] * n


# ---------------------------------------------------------------------------
# Reading a structure: a topology, and positions as plain numbers in nanometers
# ---------------------------------------------------------------------------
def _inNanometers(positions) -> List[Vec3]:
    """A new list of the positions as plain ``Vec3`` in nanometers (a quantity is converted)."""
    if isinstance(positions, Quantity):
        positions = positions.value_in_unit(nanometer)
    return [Vec3(float(p[0]), float(p[1]), float(p[2])) for p in positions]


def _label(residue: app.Residue) -> str:
    """A residue as a message names it: ``"ASP 52 of chain A (index 51)"``."""
    chain = str(residue.chain.id).strip()
    code = str(residue.insertionCode).strip()
    return f"{residue.name} {residue.id}{code}" + (f" of chain {chain}" if chain else "") + f" (index {residue.index})"


def _terminusLabel(residue: app.Residue, terminus: str) -> str:
    """A terminus as a message names it: ``"the N terminus of ALA 1 of chain A (index 0)"``."""
    return f"the {terminus} terminus of {_label(residue)}"


def _isIndex(value: Any) -> bool:
    """Whether a value given where a residue belongs is a whole number, which is most likely meant
    as the residue's index (``True`` is no number here)."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _isHydrogen(atom: app.Atom) -> bool:
    return atom.element is not None and atom.element.symbol == "H"


def _bondGraph(topology: app.Topology) -> Tuple[Dict[int, List[app.Atom]], Set[int]]:
    """``{atom index: the atoms bonded to it}``, and the indices of the atoms bonded to an atom of
    another residue."""
    neighbors: Dict[int, List[app.Atom]] = {}
    linked: Set[int] = set()
    for first, second in topology.bonds():
        neighbors.setdefault(first.index, []).append(second)
        neighbors.setdefault(second.index, []).append(first)
        if first.residue.index != second.residue.index:
            linked.update((first.index, second.index))
    return neighbors, linked


def _boundCysteines(topology: app.Topology) -> Set[int]:
    """
    The indices of the residues whose ``SG`` is bonded to an atom of another residue: the two halves
    of a disulfide, and a cysteine that a ligand is attached to.

    Such a sulfur has no proton, and the cysteine cannot titrate (``Modeller.addHydrogens`` gives it
    none by the same rule). It is read from the bonds and not from the residue name: OpenMM's
    ``PDBFile`` renames the conventional ``CYX`` to ``CYS`` on load.
    """
    found: Set[int] = set()
    for first, second in topology.bonds():
        if first.residue.index != second.residue.index:
            found.update(atom.residue.index for atom in (first, second) if atom.name == "SG")
    return found


def _chainEnds(topology: app.Topology, positions: Sequence[Vec3],
               graph: Optional[Tuple[Dict[int, List[app.Atom]], Set[int]]] = None) -> Dict[int, Tuple[str, ...]]:
    """
    ``{residue index: ("N",), ("C",) or ("N", "C")}`` for the amino-acid residues (those with N,
    CA and C) whose backbone N or C is linked to no other residue: not bonded to an atom of another
    residue, and either carrying what only a terminus has (a second oxygen on C, two or more
    protons on N) or, for a topology that lacks the bond (a structure whose residue names PDBFile
    does not know, read without CONECT records), not within a bond length of the C or N of the
    residue before or after it in the chain. The terminal atoms decide for two chain ends that
    face each other in one chain without a bond, as AmberPrmtopFile puts every residue in one chain.
    """
    neighbors, linked = graph if graph is not None else _bondGraph(topology)

    def terminal(atom_index, symbol):
        return sum(1 for p in neighbors.get(atom_index, ())
                   if p.element is not None and p.element.symbol == symbol) >= 2

    def close(a, b):
        return a is not None and b is not None and \
            float(np.linalg.norm(np.array(positions[a], float) - np.array(positions[b], float))) < _PEPTIDE_BOND_NM

    ends: Dict[int, Tuple[str, ...]] = {}
    for chain in topology.chains():
        residues = list(chain.residues())
        names = [{a.name: a.index for a in r.atoms()} for r in residues]
        for k, res in enumerate(residues):
            backbone = {n: names[k][n] for n in ("N", "CA", "C") if n in names[k]}
            if len(backbone) < 3:
                continue
            before = names[k - 1].get("C") if k > 0 else None
            after = names[k + 1].get("N") if k + 1 < len(residues) else None
            these = tuple(t for t, partner, symbol in (("N", before, "H"), ("C", after, "O"))
                          if backbone[t] not in linked
                          and (terminal(backbone[t], symbol) or not close(backbone[t], partner)))
            if these:
                ends[res.index] = these
    return ends


def _gaps(topology: app.Topology, positions: Sequence[Vec3]) -> List[Tuple[app.Residue, app.Residue, float]]:
    """
    The pairs of residues that are bonded, the C of one to the N of the other, over a distance no
    bond spans (more than :data:`_PEPTIDE_BOND_NM`), each with that distance in nm.

    ``PDBFile`` bonds every residue of a chain to the one that follows it in the file, also where
    the residues between the two are missing from the structure. With a periodic box the distance
    is that to the nearest image, so a chain that is written across the edge of its box has no gap.
    A box with a side of less than two such distances is none of the structure's (the unit cube
    ``CRYST1 1.000 1.000 1.000`` of a file without a cell, which ``PDBFile`` reads as a box of
    0.1 nm): in it every atom has an image within a bond of every other, and no image is taken.
    """
    box = topology.getPeriodicBoxVectors()
    if box is not None:
        box = [_as_array(v) for v in box]
        if min(box[0][0], box[1][1], box[2][2]) < 2 * _PEPTIDE_BOND_NM:
            box = None
    found = []
    for first, second in topology.bonds():
        if first.residue is second.residue or {first.name, second.name} != {"C", "N"}:
            continue
        delta = _as_array(positions[second.index]) - _as_array(positions[first.index])
        if box is not None:                             # reduced box vectors: c, then b, then a
            for vector, axis in ((box[2], 2), (box[1], 1), (box[0], 0)):
                delta = delta - vector * np.round(delta[axis] / vector[axis])
        distance = float(np.linalg.norm(delta))
        if distance > _PEPTIDE_BOND_NM:
            carbon, nitrogen = (first, second) if first.name == "C" else (second, first)
            found.append((carbon.residue, nitrogen.residue, distance))
    return found


def _hasCarboxylate(residue: app.Residue, neighbors: Dict[int, List[app.Atom]]) -> bool:
    """Whether the residue's backbone C has the second oxygen of a C terminus (OXT, by any name)."""
    c = next((a for a in residue.atoms() if a.name == "C"), None)
    if c is None:
        return False
    return sum(1 for p in neighbors.get(c.index, ())
               if p.residue.index == residue.index and p.element is not None and p.element.symbol == "O") >= 2


def _hasCTerminalDummies(residue: app.Residue) -> bool:
    """Whether the residue carries the C terminus's four dummy carboxyl protons."""
    names = {a.name for a in residue.atoms()}
    return set(_C_TERMINAL_DUMMIES) <= names and {"CA", "C", "O", "OXT"} <= names


def _terminalTemplates(forcefield: CpHForceField, residue: app.Residue, terminus: str,
                       bound: Set[int]) -> List[str]:
    """The force field's titratable templates the residue may take at this chain end."""
    types = _TERMINAL_RESIDUE_TYPES.get(residue.name, (residue.name,))
    if residue.name in ("CYS", "CYX") and residue.index in bound:
        types = ("CYX",)
    names = [("N" + t) if terminus == "N" else ("C" + t + "4") for t in types]
    return [n for n in names if n in forcefield.protonationStates]


def _candidateTermini(topology: app.Topology, forcefield: CpHForceField, ends: Dict[int, Tuple[str, ...]],
                      neighbors: Dict[int, List[app.Atom]], bound: Set[int]) -> List[Tuple[int, str]]:
    """Every chain terminus the force field can titrate, one-residue chains' two included, as
    ``(residue index, "N" or "C")`` in topology order. A C terminus needs its second oxygen."""
    found: List[Tuple[int, str]] = []
    for residue in topology.residues():
        for terminus in ends.get(residue.index, ()):
            if terminus == "C" and not _hasCarboxylate(residue, neighbors):
                continue
            if _terminalTemplates(forcefield, residue, terminus, bound):
                found.append((residue.index, terminus))
    return found


def _stateAtomNames(forcefield: CpHForceField, template: str) -> Set[str]:
    """The names of the atoms that the protonation states of a residue template name."""
    return {atom.name for state in forcefield.protonationStates.get(template, ()) for atom in state.atoms}


def _heavyStateAtoms(forcefield: CpHForceField, template: str) -> Dict[str, str]:
    """``{name: element symbol}`` of the atoms other than hydrogens that a template's states name.
    The element is read from the force field's residue template; a name it does not hold counts by
    its first letter."""
    data = getattr(forcefield, "_templates", {}).get(template)
    elements = {a.name: a.element for a in data.atoms} if data is not None else {}
    heavy: Dict[str, str] = {}
    for name in _stateAtomNames(forcefield, template):
        element = elements.get(name)
        symbol = element.symbol if element is not None else ("H" if name.startswith("H") else "?")
        if symbol != "H":
            heavy[name] = symbol
    return heavy


def _missingStateAtoms(forcefield: CpHForceField, residue: app.Residue, template: Optional[str] = None) -> List[str]:
    """
    The atom names that a residue's protonation states name and the residue lacks.

    The states are those of ``template`` (a terminus), or of the template the residue's name
    titrates on (:func:`_titratableNames`), so the answer does not depend on whether the residue
    has been renamed yet. A residue that does not titrate lacks nothing.
    """
    required = _stateAtomNames(forcefield, template or _titratableNames(forcefield).get(residue.name, ""))
    return sorted(required - {a.name for a in residue.atoms()})


def _buildTitrationSite(forcefield: CpHForceField, residue: app.Residue,
                        template: Optional[str] = None, currentState: int = 0) -> TitrationSite:
    """
    Construct a single :class:`~protonica.titration_data.TitrationSite` from a residue of a topology.

    The site's states are those of the force field with the indices that their atoms have in the
    topology. They are states of its own: two sites of one type share none.

    Parameters
    ----------
    forcefield : CpHForceField
        The force field whose protonation states the site takes.
    residue : openmm.app.Residue
        The (already renamed) titratable residue to build a site for.
    template : str, optional
        The residue template whose states the site takes, if not the residue's name (a
        terminus: ``"NALA"``, ``"CALA4"``, ...). The site is named after it and takes its family.
    currentState : int, default=0
        The index of the state that the site starts in.

    Raises
    ------
    ValueError
        If the force field has no protonation states under the name, or if a state names an
        atom that the residue lacks.
    """
    name = template or residue.name
    states: List[ProtonationState] = forcefield.getResidueStates(name)
    if len(states) == 0:
        raise ValueError(f"The force field has no protonation states for the residue template '{name}'.")
    indices = {atom.name: atom.index for atom in residue.atoms()}
    for state in states:
        for atom in state.atoms:
            if atom.name not in indices:
                raise ValueError(
                    f"Residue {_label(residue)} lacks the atom '{atom.name}' that the protonation states "
                    f"of '{name}' name. Has the residue been changed since its hydrogens were added?"
                )
    return TitrationSite(
        residueIndex=residue.index,
        residueName=name,
        protonationStates=[replace(state, atoms=[replace(atom, index=indices[atom.name]) for atom in state.atoms])
                           for state in states],
        currentState=currentState,
        family=forcefield.getResidueFamily(name),
        residueId=f"{residue.id}{str(residue.insertionCode).strip()}",
        chainId=str(residue.chain.id).strip() or None,
    )


# ---------------------------------------------------------------------------
# Changing a structure
# ---------------------------------------------------------------------------
def _restoreBonds(topology: app.Topology, positions) -> None:
    """
    Bond, in place, what ``PDBFile`` leaves unbonded in a structure for constant pH.

    - A residue named AS4 or GL4 that has no bond between two of its own atoms (a PDB file from
      tleap: ``PDBFile`` bonds the atoms of the residues it knows, and writes no CONECT records for
      a standard residue's) gets the bonds of its residue template, by the names of its atoms. Its
      N is bonded to the C of the residue before it in the chain when the two are within a bond
      length and neither is a chain end by its atoms: the N holds fewer than two hydrogens and
      that C fewer than two oxygens. (The bond to the residue after it ``PDBFile`` makes, from that
      residue's side, if it knows that residue.)
    - Each C terminus's four dummy carboxyl protons are bonded to their oxygens (a structure that
      Protonica wrote, read back).

    A bond that is there is left alone, so a structure with its bonds passes through unchanged.
    """
    neighbors, linked = _bondGraph(topology)
    internal = {a.residue.index for a, b in topology.bonds() if a.residue.index == b.residue.index}

    def bond(first: app.Atom, second: app.Atom) -> None:
        if all(p.index != second.index for p in neighbors.get(first.index, ())):
            topology.addBond(first, second)
            neighbors.setdefault(first.index, []).append(second)
            neighbors.setdefault(second.index, []).append(first)

    def holds(atom: app.Atom, symbol: str) -> int:
        return sum(1 for p in neighbors.get(atom.index, ()) if p.element is not None and p.element.symbol == symbol)

    points = None
    for chain in topology.chains():
        before: Optional[Dict[str, app.Atom]] = None
        for residue in chain.residues():
            atoms = {a.name: a for a in residue.atoms()}
            if residue.name in _REPAIR_BONDS and residue.index not in internal:
                for first, second in _REPAIR_BONDS[residue.name] + _TERMINAL_REPAIR_BONDS:
                    if first in atoms and second in atoms:
                        bond(atoms[first], atoms[second])
                n, c = atoms.get("N"), (before or {}).get("C")
                if n is not None and c is not None and n.index not in linked and c.index not in linked \
                        and holds(n, "H") < 2 and holds(c, "O") < 2:
                    if points is None:
                        points = positions.value_in_unit(nanometer) if isinstance(positions, Quantity) else positions
                    if float(np.linalg.norm(_vec(points[n.index], points[c.index]))) < _PEPTIDE_BOND_NM:
                        bond(c, n)
                        linked.update((c.index, n.index))
            if _hasCTerminalDummies(residue):
                for oxygen, protons in C_TERMINAL_GEOMETRY["oxygens"]:
                    for proton in protons:
                        bond(atoms[oxygen], atoms[proton])
            before = atoms


def _rebuilt(topology: app.Topology, positions: Sequence[Vec3],
             additions: Optional[Dict[int, List[Tuple[str, str, np.ndarray]]]] = None,
             was: Optional[Sequence[bool]] = None) -> Tuple[app.Topology, List[Vec3], List[bool]]:
    """
    A copy of a structure, with hydrogens inserted into residues of it.

    ``additions`` is ``{residue index: [(name, name of the parent atom, position in nm)]}``; each
    hydrogen is put right after its parent in the residue and bonded to it. The copy keeps the
    chains with their ids, the residues with their ids and insertion codes, the atoms with their
    ids and formal charges, the bonds with their types and orders, and the box. An inserted
    hydrogen takes an id that no atom of the structure holds: the numbers after the highest one
    (the id that ``Topology.addAtom`` gives by default is the atom's place in the topology, which
    an atom further on holds already, and a PDB file written with ``keepIds`` would number two
    atoms alike). Returned are the new topology, its positions (plain ``Vec3`` in nm) and, for
    each of its atoms, whether it is an atom of the original that ``was`` there (every atom of
    the original, if ``was`` is not given); an inserted atom was not.
    """
    additions = additions or {}
    copy = app.Topology()
    copy.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())
    numbered = [int(atom.id) for atom in topology.atoms() if str(atom.id).isascii() and str(atom.id).isdigit()]
    fresh = itertools.count(max(numbered, default=topology.getNumAtoms()) + 1)
    new_atom: Dict[int, app.Atom] = {}
    new_positions: List[Vec3] = []
    new_was: List[bool] = []
    new_bonds = []
    hydrogen = app.element.hydrogen
    for chain in topology.chains():
        new_chain = copy.addChain(chain.id)
        for residue in chain.residues():
            new_residue = copy.addResidue(residue.name, new_chain, residue.id, residue.insertionCode)
            after: Dict[str, List[Tuple[str, np.ndarray]]] = {}
            for name, parent, xyz in additions.get(residue.index, []):
                after.setdefault(parent, []).append((name, xyz))
            for atom in residue.atoms():
                new_atom[atom.index] = copy.addAtom(atom.name, atom.element, new_residue, atom.id,
                                                    getattr(atom, "formalCharge", None))
                new_positions.append(Vec3(*(float(v) for v in _as_array(positions[atom.index]))))
                new_was.append(True if was is None else bool(was[atom.index]))
                for name, xyz in after.get(atom.name, []):
                    h = copy.addAtom(name, hydrogen, new_residue, str(next(fresh)))
                    new_positions.append(Vec3(*(float(v) for v in xyz)))
                    new_was.append(False)
                    new_bonds.append((new_atom[atom.index], h))
    for bond in topology.bonds():
        copy.addBond(new_atom[bond[0].index], new_atom[bond[1].index], bond.type, bond.order)
    for a, b in new_bonds:
        copy.addBond(a, b)
    return copy, new_positions, new_was


def _origins(before: app.Topology, after: app.Topology) -> List[Optional[int]]:
    """
    For each atom of a topology that ``Modeller.addHydrogens`` made, the index the atom had in the
    topology it was made from, or ``None`` for a hydrogen that was added.

    ``Modeller.addHydrogens`` keeps the residues and the order of their atoms, puts a new hydrogen
    after its parent, and (for a residue with a variant given) leaves out the hydrogens the variant
    does not have. A residue whose atoms are the same before and after is followed atom by atom. In
    a residue that changed an atom is followed by its name, which therefore has to be there once:
    a hydrogen that is added never has a name that was taken off, and one that is added under a
    name the residue had already is there twice.
    """
    origins: List[Optional[int]] = []
    for old, new in zip(before.residues(), after.residues(), strict=True):
        old_atoms, new_atoms = list(old.atoms()), list(new.atoms())
        if [(a.name, a.element) for a in old_atoms] == [(a.name, a.element) for a in new_atoms]:
            origins.extend(a.index for a in old_atoms)
            continue
        twice = sorted(n for n, k in Counter(a.name for a in old_atoms).items() if k > 1)
        if twice:
            raise ValueError(
                f"Residue {_label(old)} holds the atom names {twice} more than once, so the hydrogens "
                f"added to it cannot be told from the atoms it had. Give each atom of it a name of its own.")
        twice = sorted(n for n, k in Counter(a.name for a in new_atoms).items() if k > 1)
        if twice:
            raise ValueError(
                f"Residue {_label(old)} was given hydrogens under names it already holds ({twice}). Either "
                f"the topology does not bond those hydrogens to the atoms that carry them (bond the "
                f"residue's atoms: CONECT records in a PDB file, or Topology.addBond), or a hydrogen of the "
                f"residue has one of these names on another atom than the one it names (rename it).")
        by_name = {a.name: a.index for a in old_atoms}
        origins.extend(by_name.get(a.name) for a in new_atoms)
    return origins


def _carboxylProtonsToClear(topology: app.Topology, indices: Sequence[int], termini: Sequence[Tuple[int, str]],
                            neighbors: Dict[int, List[app.Atom]]
                            ) -> Tuple[List[app.Atom], List[app.Residue], List[app.Residue]]:
    """
    The protons to take off before the hydrogens are added; the residues that carry a titratable C
    terminus's dummies without their terminus being selected; and the residues that are named AS4 or
    GL4 without their side chain being selected.

    - On a selected side-chain carboxylate (AS4, GL4), every proton on a carboxyl oxygen that is not
      one of its four dummies: the acid proton of a residue that arrives protonated (HD2 of ASH, as
      ``Modeller.addHydrogens`` itself gives an aspartate at low pH). The dummies take its place.
    - On a selected C terminus without its dummies, the protons on its carboxyl oxygens (an acid
      proton HXT, as a neutral C terminus may arrive): no template matches such a residue.
    - The dummies of a C terminus that is not selected: with them the residue would take the
      four-placement template and not its force field's own (a structure that Protonica wrote).
    - Every proton on the carboxyl oxygens of a side chain that is not selected and has the name it
      would titrate under (such a structure again): with its dummies it would be the
      deprotonated residue at every pH.
    """
    residues = list(topology.residues())
    removals: List[app.Atom] = []

    def protonsOn(oxygens: Set[int], residue: app.Residue, keep: Sequence[str] = ()) -> List[app.Atom]:
        return [a for a in residue.atoms() if _isHydrogen(a) and a.name not in keep
                and any(p.index in oxygens for p in neighbors.get(a.index, ()))]

    side_chains = set(indices)
    untitrated = [r for r in residues if r.name in CARBOXYL_GEOMETRY and r.index not in side_chains]
    for residue in [residues[i] for i in indices] + untitrated:
        geometry = CARBOXYL_GEOMETRY.get(TITRATABLE_NAME_MAP.get(residue.name, ""))    # renamed yet or not
        if geometry is None:
            continue
        dummies = [h for _, pair in geometry["oxygens"] for h in pair]
        oxygens = {a.index for a in residue.atoms() if a.name in [o for o, _ in geometry["oxygens"]]}
        removals += protonsOn(oxygens, residue, keep=dummies if residue.index in side_chains else ())
    for index, terminus in termini:
        residue = residues[index]
        if terminus != "C" or _hasCTerminalDummies(residue):
            continue
        carbon = next(a for a in residue.atoms() if a.name == "C")
        oxygens = {p.index for p in neighbors.get(carbon.index, ())          # O and OXT, whatever their names
                   if p.residue.index == residue.index and p.element is not None and p.element.symbol == "O"}
        removals += protonsOn(oxygens, residue)
    selected = {i for i, terminus in termini if terminus == "C"}
    unselected = [r for r in residues if r.index not in selected and _hasCTerminalDummies(r)]
    removals += [a for r in unselected for a in r.atoms() if a.name in _C_TERMINAL_DUMMIES]
    return removals, unselected, untitrated


def _orientCarboxylProtons(topology: app.Topology, positions: List[Vec3], fix: bool = True,
                           threshold_deg: float = 90.0) -> Dict[int, Dict[str, Any]]:
    """
    Check the orientation of the carboxyl dummy protons (AS4, GL4 and the C termini's) and, with
    ``fix``, turn each one that is in the wrong basin into the AMBER cis/trans convention.

    Each carboxyl oxygen carries two dummy protons. Using the ``C-C-O-H`` dihedral (see
    :data:`CARBOXYL_GEOMETRY`), the AMBER/tleap reference structures place one proton of each pair
    near ``0`` deg ("cis") and the other near ``180`` deg ("trans")::

        AS4:  OD1 -> (HD12 ~0deg, HD11 ~180deg),  OD2 -> (HD22 ~0deg, HD21 ~180deg)
        GL4:  OE1 -> (HE12 ~0deg, HE11 ~180deg),  OE2 -> (HE22 ~0deg, HE21 ~180deg)
        C terminus (CA-C-O-H):  O -> (HO2 ~0deg, HO1 ~180deg),  OXT -> (HXT2 ~0deg, HXT1 ~180deg)

    ``Modeller.addHydrogens`` places the two geminal protons stochastically, so a named proton can
    come out in the wrong basin -- either the pair is *inverted* (cis/trans labels swapped) or, less
    obviously, BOTH land in the same basin. Each proton found in the wrong basin is rotated 180 deg
    about the C-O bond axis, which flips its dihedral to the correct basin while preserving its O-H
    bond length and C-O-H angle (the oxygen lies on the axis). Handling each proton on its own
    corrects both failure modes -- a plain position swap cannot fix the same-basin case. The two
    basins are energetically degenerate in the dummy-proton model, so this only reproduces the AMBER
    reference placement; it does not change the energy.

    It is applied before the hydrogens are relaxed, which (a local minimizer) then keeps the
    corrected opposite-basin arrangement.

    Parameters
    ----------
    topology : openmm.app.Topology
    positions : list of openmm.Vec3
        Plain numbers in nanometers; with ``fix`` the turned protons are written into it.
    fix : bool
        Whether to turn the protons that are in the wrong basin.
    threshold_deg : float
        A proton is "trans" if the magnitude of its dihedral exceeds this, else "cis".

    Returns
    -------
    dict
        ``residue index -> report``, where a report has either ``{'name', 'missing'}`` (atoms of
        the carboxyl group absent) or ``{'name', 'angles_deg', 'orientation', 'target',
        'incorrect', 'reoriented'}`` (``reoriented`` lists the protons that were turned).
    """
    report: Dict[int, Dict[str, Any]] = {}
    for res in topology.residues():
        geom = CARBOXYL_GEOMETRY.get(res.name)
        if geom is None and _hasCTerminalDummies(res):
            geom = C_TERMINAL_GEOMETRY
        if geom is None:
            continue

        atoms = {a.name: a for a in res.atoms()}
        c1, c2 = geom["carbons"]
        required = [c1, c2]
        for o_name, protons in geom["oxygens"]:
            required.append(o_name)
            required.extend(protons)
        missing = [name for name in required if name not in atoms]
        if missing:
            report[res.index] = {"name": res.name, "missing": missing}
            continue

        p1 = positions[atoms[c1].index]
        p2 = positions[atoms[c2].index]

        def dihedral(oxygen: str, hydrogen: str) -> float:
            """The C-C-O-H dihedral (deg, wrapped to (-180, 180]) for one O-H."""
            return _norm180(_dihedral_deg(p1, p2, positions[atoms[oxygen].index], positions[atoms[hydrogen].index]))

        angles: Dict[str, float] = {}
        orientation: Dict[str, str] = {}
        target: Dict[str, str] = {}
        reoriented: List[str] = []
        for o_name, (h_cis, h_trans) in geom["oxygens"]:
            target[h_cis] = "cis"
            target[h_trans] = "trans"
            for h_name, want in ((h_cis, "cis"), (h_trans, "trans")):
                a = dihedral(o_name, h_name)
                basin = "trans" if _near_trans(a, threshold_deg) else "cis"
                if fix and basin != want:
                    idx = atoms[h_name].index
                    positions[idx] = _rotate_about_axis(positions[idx], p2, positions[atoms[o_name].index], 180.0)
                    reoriented.append(h_name)
                    a = dihedral(o_name, h_name)
                    basin = "trans" if _near_trans(a, threshold_deg) else "cis"
                angles[h_name] = a
                orientation[h_name] = basin

        report[res.index] = {
            "name": res.name,
            "angles_deg": angles,
            "orientation": orientation,
            "target": target,
            "incorrect": [name for name in orientation if orientation[name] != target[name]],
            "reoriented": reoriented,
        }
    return report


def _templateNames(residue: app.Residue, template, matches: Sequence[int],
                   bonded: Sequence[Sequence[int]]) -> List[str]:
    """
    The names that the atoms of a residue take from the residue template that matches it.

    ``matches`` (the template's atom for each atom of the residue) is one way to lay the residue
    on the template, and where atoms are equivalent (HB2 and HB3, O and OXT) there are others. To
    name the atoms by it would exchange the names of such atoms where the residue has them in
    another order than the template, as it does when a hydrogen was added in front of one that
    was there. So an atom that has a name of the template's keeps it, and the others take the
    names that are left (an N-terminal proton read as H becomes H1), if that is a way to lay the
    residue on the template as well: the same elements, the same bonds between the names and to
    other residues. If it is not (the template's names, on other atoms than the template has
    them), the atoms are named by ``matches``.

    Of the names that are left an atom takes the one that ``matches`` has for it, if that is
    free. Otherwise it takes the first that the template has on an atom of its element which is
    bonded to the names its own neighbors have by then (a hydrogen of CB takes a name the
    template has on CB), else the first of its element, else the first.

    ``bonded`` holds, for each atom of the topology, the indices of the atoms bonded to it.
    """
    atoms = list(residue.atoms())
    by_match = [template.atoms[k].name for k in matches]
    own = Counter(a.name for a in atoms)
    names: List[Optional[str]] = [a.name if a.name in by_match and own[a.name] == 1 else None for a in atoms]
    left = [name for name in by_match if name not in names]          # in the order of the residue's atoms
    for k, name in enumerate(by_match):                               # first what the match gives, if it is free
        if names[k] is None and name in left:
            names[k] = name
            left.remove(name)
    of = {a.name: a for a in template.atoms}
    if None in names:
        partners: Dict[str, set] = {name: set() for name in of}
        for i, j in template.bonds:
            partners[template.atoms[i].name].add(template.atoms[j].name)
            partners[template.atoms[j].name].add(template.atoms[i].name)
        place = {a.index: k for k, a in enumerate(atoms)}
        for k, atom in enumerate(atoms):
            if names[k] is None:
                near = {names[place[other]] for other in bonded[atom.index] if other in place} - {None}
                alike = [name for name in left if of[name].element == atom.element]
                names[k] = next((name for name in alike if near <= partners[name]), (alike or left)[0])
                left.remove(names[k])
    if names == by_match:
        return by_match

    inside = {a.index: name for a, name in zip(atoms, names)}
    bonds = {frozenset((name, inside[other])) for a, name in zip(atoms, names)
             for other in bonded[a.index] if other in inside}
    outside = Counter({name: sum(1 for other in bonded[a.index] if other not in inside)
                       for a, name in zip(atoms, names)})
    fits = (all(of[name].element == a.element for a, name in zip(atoms, names))
            and bonds == {frozenset((template.atoms[i].name, template.atoms[j].name)) for i, j in template.bonds}
            and +outside == Counter(template.atoms[i].name for i in template.externalBonds))
    return names if fits else by_match


def _nameTermini(topology: app.Topology, positions: Sequence[Vec3], forcefield: CpHForceField,
                 termini: Sequence[Tuple[int, str]], hydrogensAdded: bool
                 ) -> Tuple[Dict[int, str], Dict[int, List[Tuple[str, str, np.ndarray]]]]:
    """
    Name each selected terminus's atoms as the template OpenMM matches it to (in place) and return
    ``{residue index: titratable template}``, with the dummy carboxyl protons that the C termini
    without them are to be given, ``{residue index: [(name, oxygen, position in nm)]}``: those of
    the four-placement template, on each oxygen the first-numbered one trans and the second cis.
    """
    templates: Dict[int, str] = {}
    additions: Dict[int, List[Tuple[str, str, np.ndarray]]] = {}
    if not termini:
        return templates, additions
    bonded = forcefield._buildBondedToAtomList(topology)
    residues = list(topology.residues())
    bound = _boundCysteines(topology)
    for index, terminus in termini:
        residue = residues[index]
        candidates = _terminalTemplates(forcefield, residue, terminus, bound)
        template, matches = forcefield._getResidueTemplateMatches(residue, bonded)
        if matches is None:
            raise ValueError(
                f"Residue {_label(residue)}: no residue template of the force field matches it as a chain "
                f"terminus" + ("." if hydrogensAdded else "; its hydrogens were not added."))
        if template.name in forcefield.protonationStates:
            site_template = template.name           # NX, or a C terminus that has its dummies
        else:
            site_template = template.name + "4"     # CX: its four-placement template
        if site_template not in candidates:
            raise ValueError(
                f"Residue {_label(residue)} matches the residue template {template.name}, which has no "
                f"titratable {terminus} terminus (expected one of {candidates}).")
        for atom, name in zip(residue.atoms(), _templateNames(residue, template, matches, bonded)):
            atom.name = name
        templates[index] = site_template
        if site_template != template.name:
            atoms = {a.name: a.index for a in residue.atoms()}
            ca, c = (_as_array(positions[atoms[n]]) for n in ("CA", "C"))
            for oxygen, (cis, trans) in C_TERMINAL_GEOMETRY["oxygens"]:
                o = _as_array(positions[atoms[oxygen]])
                for name, torsion in ((trans, 180.0), (cis, 0.0)):
                    xyz = _place_atom(ca, c, o, _HYDROXYL_BOND_NM, _HYDROXYL_ANGLE_DEG, torsion)
                    # whole micrometres of a nm: round-off below zero on a flat structure (z = -1e-17)
                    # would put the proton on the box edge in single precision, where OpenMM's CPU
                    # platform loses some of its neighbors
                    xyz = np.round(xyz, 6) + 0.0
                    additions.setdefault(index, []).append((name, oxygen, xyz))
    return templates, additions


#: The force on a hydrogen, in kJ/mol/nm, from which on it is strained: it stretches the bond of a thiol by 0.01 A. A
#: minimization that converged leaves less than 1, and one that gave up was seen to leave 250 to 13 000.
_STRAINED = 200.0
#: How many minimizations that give up are made before a hydrogen is left strained, with a warning.
_MINIMIZATIONS = 5


class _Iterations(MinimizationReporter):
    """Counts the iterations of a minimization."""

    def __init__(self):
        super().__init__()
        self.made = 0

    def report(self, iteration, x, grad, args):
        self.made += 1
        return False                                       # (True would stop it)


def _relaxHydrogens(topology: app.Topology, positions: List[Vec3], forcefield: CpHForceField,
                    mobile: Sequence[int], platform: Optional[Platform] = None,
                    tolerance: float = 0.1, max_iterations: int = 200,
                    residueTemplates: Optional[Dict[app.Residue, str]] = None) -> Optional[str]:
    """
    Energy-minimize the atoms ``mobile`` with every other atom fixed, and write their new positions
    into ``positions`` (plain ``Vec3`` in nm). No other entry of ``positions`` is touched. What is
    returned is the warning to give if a hydrogen stays strained, and ``None`` otherwise.

    ``Modeller.addHydrogens`` places hydrogens at random initial positions and then performs only a
    brief internal minimization, which occasionally leaves a soft, freely-rotatable proton (a thiol
    S-H or phenol O-H) at a slightly strained bond length. Here the constant-pH system is built,
    every atom that is not in ``mobile`` is fixed (its mass set to zero), and the rest is minimized
    to the force field's geometry.

    The whole structure has to be parameterizable by the force field (``createSystem`` must
    succeed, with ``residueTemplates`` for the residues that more than one template matches), and
    the minimization runs on ``platform``, by default the Reference platform, which keeps a loop
    over many structures off the GPU.

    Water is built flexible, as ``Modeller.addHydrogens`` builds it: a rigid water is held by
    constraints, and a constraint cannot hold an atom that is fixed. With rigid water in the System
    the hydrogens added to a water whose oxygen came with the structure stopped the relaxation, and
    beside water that was complete the minimizer moved nothing at all.
    """
    chosen = set(mobile)
    system = forcefield.createSystem(topology, rigidWater=False, residueTemplates=residueTemplates or {})
    for index in range(system.getNumParticles()):
        if index not in chosen:
            system.setParticleMass(index, 0.0)  # fix everything else
    # The time step is irrelevant (we only minimize, never integrate); 0.001 ps = 1 fs.
    integrator = VerletIntegrator(0.001)
    context = Context(system, integrator, platform if platform is not None else Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    # A minimization can give up on the way, without a word. Where a hydrogen has to come down from a
    # pass between two wells, next to no force acts on it at first. OpenMM's line search wants to end
    # where it is as flat as that, goes past the bottom of the well time and again with steps half or
    # twice as long as the last, and after 40 of them leaves the hydrogen at the last one, strained
    # (OpenMM's issue 5119 is about the same). The forces tell, and from there the next minimization
    # gets on. One that used up its iterations has not given up, and is not repeated.
    moved = sorted(chosen)
    largest, worst, relaxed, gaveUp = math.inf, moved[0], None, True
    for made in range(1, _MINIMIZATIONS + 1):
        iterations = _Iterations()
        try:
            LocalEnergyMinimizer.minimize(context, tolerance, max_iterations, iterations)
            state = context.getState(getPositions=True, getForces=True)
        except OpenMMException:                            # no numbers any more: two atoms that are too close
            if relaxed is None:
                raise
            break
        forces = np.linalg.norm(
            state.getForces(asNumpy=True).value_in_unit(kilojoule_per_mole / nanometer)[moved], axis=1)
        forces[~np.isfinite(forces)] = math.inf
        if relaxed is None or forces.max() < largest:      # the best of them is kept
            largest, worst = float(forces.max()), moved[int(np.argmax(forces))]
            relaxed = state.getPositions().value_in_unit(nanometer)
        if largest <= _STRAINED or iterations.made >= max_iterations:
            gaveUp = False
            break
    for index in moved:
        positions[index] = Vec3(*(float(v) for v in relaxed[index]))
    del context, integrator
    if not gaveUp:
        return None
    atom = list(topology.atoms())[worst]
    return (f"The hydrogens that were added are still strained after {made} minimizations: the force on {atom.name} of "
            f"{_label(atom.residue)} is {largest:.4g} kJ/mol/nm. If another atom is too close to it, correct the structure; "
            f"otherwise minimize the energy of the simulation before it runs (minimizeEnergy()).")


#: the names that a residue titrates under and has another name without, with that plain name
_PLAIN_NAMES: Dict[str, str] = {"AS4": "ASP", "GL4": "GLU", HISTIDINE_CPH_NAME: "HIS"}


def _plainChainEnds(topology: app.Topology, positions: List[Vec3]
                    ) -> Tuple[app.Topology, List[Vec3], Dict[int, str]]:
    """
    A structure whose residues at chain ends that are named AS4, GL4 or HIP have their plain names
    (ASP, GLU, HIS), the first two without the hydrogens on their side-chain carboxyl oxygens; and
    ``{residue index: the residue as a message names it, under the name it had}`` of those residues.

    The side chain of a chain-terminal residue does not titrate, and the residue cannot be prepared
    under the name it would titrate by: no terminal residue template has a side chain's dummy
    protons, and OpenMM has no hydrogen definitions under the name HIP, so that the hydrogens of
    the terminus would not be added. (A histidine keeps the ring protons it has.) The residues keep
    their places: an index into the structure given is one into the structure returned. The
    topology given is changed (the names), and is not the one returned when atoms were taken off.
    """
    graph = _bondGraph(topology)
    ends = _chainEnds(topology, positions, graph)
    found = [r for r in topology.residues() if r.index in ends and r.name in _PLAIN_NAMES]
    renamed = {r.index: _label(r) for r in found}
    removals: List[app.Atom] = []
    for residue in found:
        geometry = CARBOXYL_GEOMETRY.get(residue.name)
        if geometry is not None:
            oxygens = {a.index for a in residue.atoms() if a.name in [o for o, _ in geometry["oxygens"]]}
            removals += [a for a in residue.atoms() if _isHydrogen(a)
                         and any(p.index in oxygens for p in graph[0].get(a.index, ()))]
        residue.name = _PLAIN_NAMES[residue.name]
    if removals:
        count = topology.getNumResidues()
        scratch = app.Modeller(topology, positions * nanometer)
        scratch.delete(removals)
        topology, positions = scratch.topology, _inNanometers(scratch.positions)
        if topology.getNumResidues() != count:          # a residue of protons only
            raise ValueError("Taking the carboxyl protons off a residue at a chain end left it without atoms.")
    return topology, positions, renamed


def _formsWithoutTemplate(topology: app.Topology, positions: Sequence[Vec3], forcefield: CpHForceField,
                          pH: float) -> List[app.Residue]:
    """
    The residues at chain ends that ``Modeller.addHydrogens`` gives a form at this pH which the force
    field has no residue template of there, so that it stops at them ("No template found"): with
    AMBER's force fields an aspartate and a glutamate up to pH 4.4, a cysteine above 8.5 and a
    lysine above 10.

    A residue that has the hydrogen already keeps it at every pH and is not among them, nor is a
    cysteine whose sulfur is bonded to another residue, which has no form to choose.
    """
    graph = _bondGraph(topology)
    ends = _chainEnds(topology, positions, graph)
    templates = getattr(forcefield, "_templates", {})
    found = []
    for residue in topology.residues():
        if residue.index not in ends or residue.name not in _FORMS_BY_PH:
            continue
        hydrogen, highest, form = _FORMS_BY_PH[residue.name]
        if (pH <= highest) == (7.0 <= highest) or any(end + form in templates for end in ends[residue.index]):
            continue
        atoms = {a.name: a.index for a in residue.atoms()}
        if hydrogen not in atoms and atoms.get("SG") not in graph[1]:
            found.append(residue)
    return found


class _Prepared(NamedTuple):
    """A residue that was made titratable."""
    #: the residue, in the modeller's topology as it is now
    residue: app.Residue
    #: the residue's name as it was left
    name: str
    #: the residue template its site takes its states from, if not the residue's name (a terminus)
    template: Optional[str]
    #: the names of the atoms it was left with
    atoms: frozenset
    #: the index of the protonation state its site starts in
    state: int = 0


def _key(residue: app.Residue) -> Tuple[Any, Any, Any]:
    """What every method of ``Modeller`` copies of a residue into the topology it builds."""
    return residue.chain.id, residue.id, residue.insertionCode


def _inPlace(residues: Sequence[app.Residue], residue: app.Residue) -> bool:
    """Whether ``residue`` is the one that ``residues``, the residues of a topology in their order,
    hold at its index: a residue of that topology, whose index is its place."""
    return 0 <= residue.index < len(residues) and residues[residue.index] is residue


def _checkedSelection(topology: app.Topology, positions: Sequence[Vec3], forcefield: CpHForceField,
                      indices: Sequence[int], termini: Sequence[Tuple[int, str]]
                      ) -> Tuple[List[int], List[Tuple[int, str]]]:
    """
    The selection of :func:`_prepared` as lists, or the reason it cannot be made titratable: an
    index that is none, twice or of a residue that does not titrate (not a titratable residue, one
    the force field has no states for, a cysteine whose sulfur is bonded to another residue, a
    residue at a chain end), a terminus that the force field does not titrate or that is given
    twice, and two sites on one residue.
    """
    residues = list(topology.residues())
    count = len(residues)
    indices = list(indices)

    # (a) integers in range: a bad index would otherwise raise a cryptic IndexError or, if
    #     negative, select the wrong residue through Python's wrap-around.
    bad = [i for i in indices
           if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or i < 0 or i >= count]
    if bad:
        raise ValueError(
            f"Residue indices out of range for a topology with {count} residues: {bad}. "
            f"Indices must be integers in [0, {count - 1}].")
    indices = [int(i) for i in indices]
    # (b) each once: a duplicate would build two sites for one residue.
    duplicates = sorted({i for i in indices if indices.count(i) > 1})
    if duplicates:
        raise ValueError(f"Duplicate residue indices requested: {duplicates}.")

    # (c) residues that titrate
    graph = _bondGraph(topology)
    ends = _chainEnds(topology, positions, graph)
    bound = _boundCysteines(topology)
    names = _titratableNames(forcefield)
    unknown = [(i, residues[i].name) for i in indices if residues[i].name not in names]
    if unknown:
        raise ValueError(
            f"Cannot titrate the residues {unknown}: the side chains that titrate are those of "
            f"{sorted(names)}.")
    at_ends = [(i, residues[i].name) for i in indices if i in ends]
    if at_ends:
        raise ValueError(
            f"Cannot titrate the side chains of chain-terminal residues: {at_ends}. A residue at a "
            f"chain end has no side-chain states yet; titrate its terminus instead (termini=).")
    locked = [(i, residues[i].name) for i in indices
              if names[residues[i].name] == "CYS" and i in bound]
    if locked:
        raise ValueError(f"Cannot titrate the cysteines {locked}: their sulfur is bonded to another residue "
                         f"(a disulfide bond, or a ligand).")
    stateless = sorted({names[residues[i].name] for i in indices} - set(forcefield.protonationStates))
    if stateless:
        raise ValueError(
            f"The force field has no protonation states for {stateless}, the residue templates on which "
            f"{[(i, residues[i].name) for i in indices if names[residues[i].name] in stateless]} "
            f"titrate. Is it a constant-pH force field (CpHForceField('ff19SB-constph.xml', ...))?")

    # (d) termini: titratable ones, each once, and one site per residue
    termini = [tuple(t) for t in termini]
    available = _candidateTermini(topology, forcefield, ends, graph[0], bound)
    unknown = [t for t in termini if t not in available]
    if unknown:
        no_oxt = [t for t in unknown if len(t) == 2 and t[1] == "C" and isinstance(t[0], (int, np.integer))
                  and 0 <= t[0] < count and "C" in ends.get(t[0], ())
                  and not _hasCarboxylate(residues[t[0]], graph[0])]
        raise ValueError(
            f"Cannot titrate the termini {unknown}: not chain termini the force field titrates"
            + (f" ({no_oxt} lack the C terminus's second oxygen, OXT)" if no_oxt else "")
            + f". Titratable termini, as (residue index, terminus): {available}.")
    termini = [(int(i), terminus) for i, terminus in termini]
    repeated = sorted({t for t in termini if termini.count(t) > 1})
    if repeated:
        raise ValueError(f"Duplicate termini requested: {repeated}.")
    # (a terminal residue's side chain is refused above, so only a one-residue chain can crowd)
    crowded = sorted({i for i, _ in termini if [j for j, _ in termini].count(i) > 1})
    if crowded:
        raise ValueError(
            f"Residues {crowded} would carry two titration sites, both their termini; a residue "
            f"carries at most one site.")
    return indices, termini


def _checkedAtoms(topology: app.Topology, forcefield: CpHForceField, indices: Sequence[int],
                  termini: Sequence[Tuple[int, str]]) -> None:
    """
    Refuse, before anything is added, a selected residue that cannot be completed: one that holds an
    atom name twice, one whose atoms the topology does not bond, and one that lacks a heavy atom of
    its protonation states (a hydrogen can be added, a heavy atom cannot; OpenMM's "No template
    found" would otherwise come first).

    A terminus's heavy atoms are compared by name with the first template it may take (all of a
    residue's have the same ones), and only if the residue's heavy atoms also differ from the
    template's in number: its second carboxyl oxygen may be named other than OXT, and takes the
    template's name when the residue is matched.
    """
    residues, names = list(topology.residues()), _titratableNames(forcefield)
    internal = {a.residue.index for a, b in topology.bonds() if a.residue.index == b.residue.index}
    bound = _boundCysteines(topology)
    selected = [(i, None) for i in indices] + list(termini)
    for index, terminus in selected:
        residue = residues[index]
        atoms = list(residue.atoms())
        twice = sorted(n for n, k in Counter(a.name for a in atoms).items() if k > 1)
        if twice:
            raise ValueError(
                f"Residue {_label(residue)} holds the atom names {twice} more than once; a titration site "
                f"finds its atoms by their names.")
        if len(atoms) > 1 and index not in internal:
            raise ValueError(
                f"Residue {_label(residue)} has no bond between two of its atoms, so the hydrogens it has "
                f"cannot be told from missing ones. PDBFile bonds the atoms of the residues whose names it "
                f"knows, and those of CONECT records: give the residue a name it knows or its CONECT records "
                f"in the file, or add its bonds to the topology (Topology.addBond).")
        if terminus is None:
            template = names[residue.name]
        else:
            template = _terminalTemplates(forcefield, residue, terminus, bound)[0]
        heavy = _heavyStateAtoms(forcefield, template)
        missing = sorted(set(heavy) - {a.name for a in atoms})
        if not missing:
            continue
        if terminus is not None:
            held = Counter(a.element.symbol for a in atoms if a.element is not None and a.element.symbol != "H")
            if held == Counter(heavy.values()):
                continue
        raise ValueError(
            f"Residue {_label(residue)} lacks heavy atoms that its protonation states name: {missing}. "
            f"Hydrogens can be added, heavy atoms cannot; supply a complete structure for this residue.")


def _prepared(topology: app.Topology, positions: List[Vec3], forcefield: CpHForceField,
              indices: Sequence[int], termini: Sequence[Tuple[int, str]], *,
              platform: Optional[Platform] = None, addHydrogens: bool = True, fixOrientation: bool = True,
              relax: bool = True, variants: Optional[Sequence[Optional[str]]] = None,
              residueTemplates: Optional[Dict[int, str]] = None, pH: float = 7.0
              ) -> Tuple[app.Topology, List[Vec3], List[_Prepared]]:
    """
    A structure with the selected residues and termini made titratable.

    ``topology`` and ``positions`` (plain ``Vec3`` in nm) are a working copy that this function is
    free to change; what it returns is the new topology, its positions and one :class:`_Prepared`
    per selected residue, in the order of the residues. The stages are those of
    :meth:`CpHModeller.addTitratableHydrogens`, whose description they follow. Nothing here keeps a
    reference to the caller's structure, so a failure leaves that as it was.

    ``variants`` holds one entry for each residue, as ``Modeller.addHydrogens`` takes it: the
    variant of a residue that is not selected as a side chain, or ``None``. ``residueTemplates`` is
    ``{residue index: template name}`` for residues that are not selected. Both are taken as
    checked (:meth:`CpHModeller._given`). ``pH`` is the one that ``Modeller.addHydrogens`` chooses
    by where no variant is given: every selected side chain is given one, or has none to choose.
    """
    indices, termini = _checkedSelection(topology, positions, forcefield, indices, termini)
    _checkedAtoms(topology, forcefield, indices, termini)
    residues, names = list(topology.residues()), _titratableNames(forcefield)
    count = len(residues)

    # 1) Take off the protons that the dummies replace, and the dummies of the C termini and of the
    #    side chains that are not selected. The latter take their plain names.
    removals, unselected, untitrated = _carboxylProtonsToClear(topology, indices, termini, _bondGraph(topology)[0])
    if untitrated:
        _warn(
            f"The residues {[_label(r) for r in untitrated]} have the name that they titrate under, but are not "
            f"selected: they are prepared as {' and '.join(sorted({_PLAIN_NAMES[r.name] for r in untitrated}))}, "
            f"without their dummy protons and with the hydrogens of the pH.")
        for residue in untitrated:
            residue.name = _PLAIN_NAMES[residue.name]
    if unselected:
        _warn(
            f"The residues {[_label(r) for r in unselected]} carry a titratable C terminus's dummy "
            f"protons, but their termini are not selected; the dummies are removed, so that the residues "
            f"take their force field's own C-terminal templates.")
    scratch = app.Modeller(topology, positions * nanometer)
    if removals:
        scratch.delete(removals)
        topology, positions = scratch.topology, _inNanometers(scratch.positions)
        residues = list(topology.residues())
        if len(residues) != count:                      # a residue of protons only: nothing that titrates
            raise ValueError("Taking the carboxyl protons off left a residue without atoms.")

    # 2) A selected side chain may hold no hydrogen that its states do not name. A residue with a
    #    variant loses every hydrogen whose name the variant does not have, and gets none in its
    #    place (OpenMM counts the hydrogens on an atom, whatever they are called), after which no
    #    template matches it; and without a variant such a hydrogen stands where a named one is
    #    then missing.
    for i in indices:
        named = _stateAtomNames(forcefield, names[residues[i].name])
        strangers = sorted(a.name for a in residues[i].atoms() if _isHydrogen(a) and a.name not in named)
        if strangers:
            raise ValueError(
                f"Residue {_label(residues[i])} holds hydrogens that its protonation states do not name: "
                f"{strangers}. Its states name {sorted(n for n in named if n.startswith('H'))}; rename the "
                f"hydrogens, or take them out of the structure so that they are added.")

    # 3) Rename the selected residues to the names they titrate under (_titratableNames; a
    #    residue that has its name already is left as it is), and choose their variants.
    #
    #    Histidine is the exception (see HISTIDINE_CPH_NAME): renaming it to "HIP" up front would
    #    leave addHydrogens with no matching definition, so a titratable His is named "HIS" here,
    #    its variant is forced to "HIP", and it is renamed to "HIP" only once its ring protons are
    #    in place. This recovers the second ring proton for a neutral or hydrogen-free input (e.g.
    #    straight from x-ray).
    variants: List[Optional[str]] = list(variants) if variants is not None else [None] * count
    histidines: List[int] = []
    for i in indices:
        name = names[residues[i].name]
        variants[i] = _FORCED_VARIANTS.get(name)
        if name == HISTIDINE_CPH_NAME:
            residues[i].name = "HIS"                    # the name the hydrogen definitions are keyed on
            histidines.append(i)
        else:
            residues[i].name = name

    # 4) Add the hydrogens. Modeller.addHydrogens builds a new topology; the atoms that were there
    #    are followed into it, and get back the positions they had: it holds them fixed, but a
    #    platform that works in single precision hands them back rounded.
    was = [True] * len(positions)
    given = residueTemplates or {}
    if addHydrogens:
        before = topology
        _defineHydrogens(forcefield, {residue.name for residue in residues} & (set(names) - set(TITRATABLE_NAME_MAP)))
        named = {"residueTemplates": {residues[i]: name for i, name in given.items()}} if given else {}
        used = scratch.addHydrogens(forcefield, pH=pH, variants=variants, platform=platform, **named)
        # Modeller.addHydrogens passes over a residue that it has no hydrogen definitions for, and
        # with it over the residue's variant, without a word: it reports no variant for it.
        unused = [i for i, variant in enumerate(variants) if variant is not None and used[i] is None]
        if unused:
            raise ValueError(
                "variants= gives a variant for "
                + "; ".join(f"the residue {_label(residues[i])} ({variants[i]!r})" for i in unused)
                + ", and Modeller.addHydrogens has no hydrogen definitions under "
                + ("that name" if len({residues[i].name for i in unused}) == 1 else "those names")
                + ": it neither adds a hydrogen to such a residue nor takes one off, so the residue would "
                  "stay as it is. A variant belongs to the residue it is a form of (\"HID\", \"HIE\" and "
                  "\"HIP\" to one named HIS, \"ASH\" to ASP, \"GLH\" to GLU, \"LYN\" to LYS, \"CYX\" to CYS): "
                  "give the residue that name first, or give None for it and it is kept as it is.")
        topology = scratch.topology
        origins = _origins(before, topology)
        placed = _inNanometers(scratch.positions)
        was = [origin is not None for origin in origins]
        positions = [positions[origin] if origin is not None else placed[k] for k, origin in enumerate(origins)]
        residues = list(topology.residues())

    # 5) The histidines take their constant-pH name, now that their ring protons are there.
    for i in histidines:
        residues[i].name = HISTIDINE_CPH_NAME

    # 6) Termini: the atoms take their template's names, and a C terminus gets its four dummy
    #    carboxyl protons (which makes another topology; residues are addressed by index).
    templates, additions = _nameTermini(topology, positions, forcefield, termini, addHydrogens)
    if additions:
        topology, positions, was = _rebuilt(topology, positions, additions, was)
        residues = list(topology.residues())

    # 7) Turn the carboxyl dummies into the AMBER cis/trans convention.
    if fixOrientation:
        _orientCarboxylProtons(topology, positions, fix=True)

    # 8) Each selected residue must now hold every atom its protonation states name.
    for i in list(indices) + [i for i, _ in termini]:
        missing = _missingStateAtoms(forcefield, residues[i], templates.get(i))
        if missing:
            raise ValueError(
                f"Residue {_label(residues[i])} lacks atoms that its protonation states name: {missing}."
                + (" Modeller.addHydrogens did not add them: check the hydrogen definitions loaded for "
                   "the residue (Modeller.loadHydrogenDefinitions)." if addHydrogens
                   else " Its hydrogens were not added."))

    # 9) Relax the atoms that were added, with every other atom fixed, to take the strain out of
    #    the bonds that the stochastic placement can leave. The atoms that were there do not move.
    if addHydrogens and relax:
        added = [k for k, there in enumerate(was) if not there]
        if added:
            try:
                strained = _relaxHydrogens(topology, positions, forcefield, added, platform=platform,
                                           residueTemplates={residues[i]: name for i, name in given.items()})
            except Exception as exc:  # pragma: no cover - depends on force-field coverage
                _warn(f"Hydrogen relaxation was skipped ({type(exc).__name__}: {exc}); "
                      f"using Modeller's placement unchanged.")
            else:
                if strained:
                    _warn(strained)

    # 10) What was prepared, in the order of the residues.
    selected = {i: None for i in indices}
    selected.update(templates)
    entries = [_Prepared(residue, residue.name, selected[residue.index], frozenset(a.name for a in residue.atoms()))
               for residue in residues if residue.index in selected]
    return topology, positions, entries


class CpHModeller(app.Modeller):
    """
    An OpenMM ``Modeller`` that prepares a structure for constant-pH molecular dynamics.

    It is used as ``Modeller`` is, with two methods of its own: :meth:`addTitratableHydrogens`
    makes the residues and chain termini that are to titrate titratable, and
    :meth:`getTitrationSites` hands out their titration sites for the structure as it is then::

        from openmm.app import PDBFile, PME, HBonds
        from openmm.unit import nanometer, molar
        from protonica.cphforcefield import CpHForceField
        from protonica.modeller import CpHModeller

        pdb = PDBFile("protein.pdb")
        forcefield = CpHForceField("ff19SB-constph.xml", "amber19/opc.xml")
        modeller = CpHModeller(pdb.topology, pdb.positions)
        modeller.addTitratableHydrogens(forcefield, residues=["ASP", "GLU", "HIS"],
                                        termini=True, pH=7.0)
        modeller.addSolvent(forcefield, model="opc", padding=1.0*nanometer,
                            ionicStrength=0.15*molar)
        system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                         constraints=HBonds)
        sites = modeller.getTitrationSites()

    Take the sites after the last change to the structure: a site holds the indices of its atoms,
    and adding solvent, hydrogens or a membrane, or deleting atoms, moves them. The modeller follows
    the residues it prepared through its own methods (``add``, ``delete``, ``deleteWater``,
    ``convertWater``, ``addSolvent``, ``addHydrogens``, ``addExtraParticles``, ``addMembrane``) and
    builds the sites anew at each call. It knows a prepared residue as the residue it is, not by
    its number: a residue's id or insertion code, or its chain's id, may be changed in place
    afterwards. A topology that is assigned to ``modeller.topology`` from outside cannot be
    followed: the modeller then forgets what it prepared, and :meth:`getTitrationSites` says so.

    A site describes its residue as it was prepared. A prepared residue that is given atoms
    afterwards is another residue for a System, and :meth:`getTitrationSites` refuses it: a residue
    that came to a chain end because the one beside it was deleted, and then got the hydrogens of
    a chain end; a histidine whose terminus titrates, given its second ring proton.

    Parameters
    ----------
    topology : openmm.app.Topology
        The structure's topology. What ``PDBFile`` leaves unbonded in a structure for constant pH is
        bonded in this topology, in place: the atoms of a residue named AS4 or GL4 that has no bond
        at all (a PDB file from tleap), with its peptide bond to the residue before it, and the
        dummy carboxyl protons of a C terminus (a structure that Protonica wrote). A structure with
        its bonds is not changed.
    positions : list
        The positions of its atoms.

    Notes
    -----
    Importing this module loads the hydrogen definitions of AS4 and GL4 into ``Modeller``
    (``data/carboxylprotons.xml``), so that ``Modeller.addHydrogens`` knows their dummy protons.
    """

    def __init__(self, topology: app.Topology, positions) -> None:
        self._inside = 0                                 # how many of the modeller's own methods are running
        self._kept: Optional[List[app.Residue]] = None   # inside delete(): the residues it keeps, in order
        self._entries: Optional[List[_Prepared]] = None  # what was prepared, once it has been
        self._forgotten: Optional[str] = None            # why what was prepared is no longer known
        self._called = False                             # whether addTitratableHydrogens() has succeeded
        self._forcefield: Optional[CpHForceField] = None
        super().__init__(topology, positions)
        _restoreBonds(self.topology, self.positions)

    # ------------------------------------------------------------------ the topology
    @property
    def topology(self) -> app.Topology:
        """
        The structure's topology.

        The modeller's own methods put a new topology here and follow the residues that were made
        titratable into it. Assigning one from outside is allowed, but after
        :meth:`addTitratableHydrogens` it makes the modeller forget what it prepared: the
        residues of another topology cannot be told to be the ones that were prepared.
        """
        return self._topology

    @topology.setter
    def topology(self, topology: app.Topology) -> None:
        if topology is getattr(self, "_topology", None):
            return
        if self._entries is not None:
            if self._inside == 0:
                self._forget("a topology was assigned to modeller.topology after addTitratableHydrogens()")
            else:                                        # one of the modeller's own methods assigns it
                self._follow(topology)
        self._topology = topology

    def _follow(self, new: app.Topology) -> None:
        """
        Find the prepared residues in the topology that one of the modeller's own methods has built
        and is assigning, or forget them.

        :meth:`delete` says which residues it keeps (``_kept``): they are the residues of the new
        topology, one for one. Every other method keeps the residues that were there at their
        places and adds after them: a prepared residue is the residue at its place in the new
        topology, which has to have its chain id, residue id and insertion code, to be as many-th
        among the residues with those as it was, and to have its name.
        """
        if not self._entries:
            return
        after = list(new.residues())
        found: Dict[app.Residue, app.Residue] = {}
        if self._kept is not None:
            if len(after) != len(self._kept):
                return self._forget("Modeller.delete() kept other residues than this modeller expected")
            pairs = dict(zip(self._kept, after))
            for entry in self._entries:
                residue = pairs.get(entry.residue)
                if residue is None:                      # deleted: it has no site any more
                    continue
                if _key(residue) != _key(entry.residue) or residue.name != entry.residue.name:
                    return self._forget("Modeller.delete() kept other residues than this modeller expected")
                found[entry.residue] = residue
            self._entries = [entry._replace(residue=found[entry.residue])
                             for entry in self._entries if entry.residue in found]
            return
        wanted = {entry.residue for entry in self._entries}
        marks: Dict[int, Tuple[app.Residue, Any, int]] = {}
        seen: Counter = Counter()
        for place, residue in enumerate(self._topology.residues()):
            key = _key(residue)
            if residue in wanted:
                marks[place] = (residue, key, seen[key])
            seen[key] += 1
        seen = Counter()
        for place, residue in enumerate(after):
            key = _key(residue)
            mark = marks.get(place)
            if mark is not None and mark[1:] == (key, seen[key]) and residue.name == mark[0].name:
                found[mark[0]] = residue
            seen[key] += 1
        if len(found) != len(self._entries):
            return self._forget("a residue that was made titratable was not found again at its place in the "
                                "topology that one of the modeller's methods built")
        self._entries = [entry._replace(residue=found[entry.residue]) for entry in self._entries]

    def _forget(self, reason: str) -> None:
        self._entries = None
        self._forgotten = reason

    def _refuseIfCalled(self) -> None:
        if self._forgotten is not None:
            raise RuntimeError(
                f"This modeller no longer knows what it made titratable: {self._forgotten}. Prepare the "
                f"structure in a new one: CpHModeller(modeller.topology, modeller.positions).")
        if self._called:
            raise RuntimeError(
                "addTitratableHydrogens() has already been called on this modeller. One call selects "
                "everything that is to titrate: a second one would take the dummy protons off the C "
                "termini it does not select. To select differently, start from the structure again.")

    # ------------------------------------------------------------------ making it titratable
    def addTitratableHydrogens(self, forcefield: CpHForceField, residues=None, termini=False,
                               pH: Optional[float] = 7.0, platform: Optional[Platform] = None, variants=None,
                               residueTemplates=None) -> None:
        """
        Make residues and chain termini titratable, and add the hydrogens of the whole structure.

        The selected residues take the names they titrate under (ASP becomes AS4, GLU GL4, every
        histidine HIP) and all the protons that their protonation states name: an aspartate its
        four dummy carboxyl protons, a histidine both ring protons, a C terminus two dummies on each
        carboxyl oxygen. Every other residue gets the hydrogens that ``Modeller.addHydrogens`` gives
        it at ``pH``. Afterwards :meth:`getTitrationSites` hands out the sites.

        It may be called once on a modeller. A call that raises leaves the modeller as it was, and
        may be made again.

        Parameters
        ----------
        forcefield : CpHForceField
            The constant-pH force field. It has to describe the whole structure as it is when this
            is called, because ``Modeller.addHydrogens`` builds a System of it: a ligand, or solvent
            whose XML file is not loaded, stops the call with OpenMM's "No template found".
        residues : list, optional
            The side chains to titrate.

            - ``None`` (the default): every residue that the force field has protonation states for,
              those of a name that only it knows (a residue of your own) among them. The nucleotides
              are left out, whose states are in ``amber10-constph.xml`` and whose pKa Protonica does not
              have: they titrate if they are named (``"DG"``).
            - A list of residue names and ``Residue`` objects of ``modeller.topology``. A name
              (``"ASP"``, ``"GLU"``, ``"HIS"``, ``"CYS"``, ``"TYR"``, ``"LYS"``) selects every
              residue that titrates as that one does, whatever the topology calls it: ``"ASP"`` also
              a residue named AS4 or ASH, ``"GLU"`` GL4 and GLH, ``"HIS"`` HID, HIE, HIP, HSD, HSE
              and HSP, ``"LYS"`` LYN, ``"CYS"`` CYM. Each of those other names may be given as well
              and selects the same residues: ``"HID"`` is every histidine, as ``"HIS"`` is, and not
              the ones a file calls HID. A residue of your own goes by the name of its template. An object
              selects that residue.
            - An empty list: no side chain.

            The side chain of a residue at a chain end does not titrate (Protonica has no states
            for it; its terminus may titrate, see ``termini``), and neither does a cysteine whose
            sulfur is bonded to another residue: one in a disulfide bond, or with a ligand on it.
            Among the residues of ``None`` or of a name they are left out with a warning; given as
            objects they are refused. A warning also says so if nothing of the structure is
            selected, and why.
        termini : bool or list, default=False
            The chain termini to titrate: ``False`` for none, ``True`` for every terminus that the
            force field titrates (``ff19SB-constph.xml`` does, ``amber10-constph.xml`` does not), or
            a list of ``(residue, "N" or "C")`` with ``Residue`` objects of ``modeller.topology``. A
            C terminus needs its second carboxyl oxygen (OXT). A residue carries one site, so the
            two termini of a one-residue chain cannot both titrate: ``True`` leaves them out with a
            warning, and warns if it finds no terminus that titrates.
        pH : float or None, default=7.0
            The pH that the structure is prepared for. The residues that do not titrate get the
            hydrogens that ``Modeller.addHydrogens`` gives them at it, and each titration site
            starts in the protonation state that its model pKa favors at it
            (``protonica/data/pKa.json``): at pH 7 an aspartate and a glutamate deprotonated, a
            lysine, a cysteine and a tyrosine protonated, a histidine as HIE. The structure holds
            every proton of a site's states whatever the pH is. This is where a run starts and not
            the pH it runs at, which is the ``pH=`` of
            :class:`~protonica.cphsimulation.CpHSimulation`.

            ``None`` asks no pKa. The residues that do not titrate get the hydrogens of pH 7, and
            each site starts in the first state that the force field lists for it, which for the
            bundled force fields is that of pH 7 but for a histidine: it starts doubly protonated.
            A force field of your own whose sites have no model pKa needs it.
        platform : openmm.Platform, optional
            The platform on which the hydrogens are placed. ``Modeller.addHydrogens`` makes a
            Context on it (on the fastest one there is, if none is given) and the relaxation of the
            added hydrogens another (on the Reference platform, if none is given). Give a CPU
            platform when many structures are prepared in a loop: thousands of short-lived GPU
            contexts can exhaust the driver on some systems. The relaxation computes every pair of
            atoms (no cutoff), which on the Reference platform takes a few seconds for two thousand
            atoms and four times as long for twice as many: prepare a structure before it is
            solvated, or give a platform for one that is large. ``Modeller.addHydrogens`` puts
            each hydrogen at a random place beside its atom before it minimizes, with Python's
            ``random`` module: two calls give hydrogens in different places, unless
            ``random.seed(n)`` stands before each and both work on the Reference platform (the CPU
            platform, with its threads, repeats itself to a few digits only).
        variants : list, optional
            The forms of the residues that do not titrate, as ``Modeller.addHydrogens`` takes them:
            one entry for each residue of ``modeller.topology``, the name of a variant (``"HID"``,
            ``"HIE"``, ``"HIP"``, ``"ASP"``, ``"ASH"``, ``"GLU"``, ``"GLH"``, ``"LYS"``, ``"LYN"``,
            ``"CYS"``, ``"CYX"``) or ``None`` where the pH is to choose. A residue whose side chain
            is selected is given all its protons: its entry has to be ``None``, or the variant that
            says the same (``"HIP"``, ``"LYS"``, ``"CYS"``). The entry of a residue whose terminus is
            selected chooses the form of its side chain and with it the residue template of the
            site: an N-terminal histidine titrates as ``"NHID"``, ``"NHIE"`` or ``"NHIP"``.
        residueTemplates : dict, optional
            ``{residue: name of a residue template}`` for the residues that more than one template
            of the force field matches, as ``Modeller.addHydrogens`` and ``ForceField.createSystem``
            take it, with ``Residue`` objects of ``modeller.topology``. A residue that is made
            titratable is given none: the modeller chooses its template. The residues are those of
            the topology before the call, which makes a new one: for ``addSolvent`` or
            ``createSystem`` afterwards, take them from ``modeller.topology`` again.

        Raises
        ------
        TypeError
            If ``forcefield`` is no :class:`~protonica.cphforcefield.CpHForceField`, or ``residues``,
            ``termini``, ``pH``, ``variants`` or ``residueTemplates`` is not of the forms above (a
            single name or residue is not a list; a residue index is not a residue).
        ValueError
            If a name is none that titrates, or the force field has no states for it; if a residue
            is not of this modeller's topology, does not titrate, is at a chain end or has its
            sulfur bonded to another residue; if a terminus is none that the force field titrates;
            if a selected residue lacks a heavy atom of its states, holds a hydrogen they do not
            name, holds an atom name twice or has no bonds; if an aspartate or glutamate that does
            not titrate would hold its proton and the force field gives that proton no charge (see
            the notes); if ``variants`` has not one entry for each residue,
            another form for a residue whose side chain is selected than the one with all its
            protons, or a form for a residue under a name that ``Modeller.addHydrogens`` has no
            hydrogen definitions for; if ``residueTemplates`` names a residue that is made
            titratable, or a template that the force field does not have.
        RuntimeError
            If it has been called on this modeller before.

        Notes
        -----
        What it does, in order. Everything is done on a copy, which becomes the modeller's
        structure when the call has succeeded: the topology that the modeller was made with, and
        the ``Residue`` objects taken from it, are not changed, and the modeller's topology is a new
        one afterwards.

        1. The selection is checked.
        2. Protons that the dummies replace are taken off: on a selected aspartate or glutamate,
           and on a selected C terminus, the protons on the carboxyl oxygens (the acid proton of a
           residue that arrives protonated). An aspartate, a glutamate or a C terminus that carries
           dummies (a structure that was prepared before) and is not selected loses them, with a
           warning: a residue named AS4 or GL4 is then ASP or GLU, in its form at ``pH``.
        3. The selected residues are renamed, and ``Modeller.addHydrogens(forcefield)`` adds the
           hydrogens. A selected histidine, lysine and cysteine is given the variant with all its
           protons.
        4. The atoms of a selected terminus take the names of its residue template (an N-terminal
           proton read as H becomes H1), and a selected C terminus gets its four dummies.
        5. The carboxyl dummies are turned into the AMBER convention: on each oxygen the
           first-numbered proton trans in the C-C-O-H dihedral and the second cis.
        6. The atoms that were added are energy-minimized with every other atom fixed. A warning
           names one that stays strained.

        No atom that the structure came with is moved, to the last bit: the hydrogens that are
        added are placed around them. The one exception is a carboxyl dummy that the structure
        came with in the wrong basin, which is turned (5). A structure that has all its hydrogens
        therefore passes through unchanged.

        A residue that is not selected takes the form of its entry in ``variants``. Without one it
        keeps the hydrogens it has and gets those of the pH that it lacks. So at pH 7 a histidine
        that arrives as HID or HIE is kept, and so is a protonated aspartate or glutamate, but a
        form that lacks a proton of that pH is not (a neutral lysine gets its third proton, a
        thiolate its HG: give ``"LYN"`` or ``"CYX"`` for it). OpenMM's rules are: an aspartate and a
        glutamate are protonated up to pH 4.4, a histidine doubly up to 6.5, a cysteine up to 8.5 and
        a lysine up to 10. The force field needs a residue template for each form that comes of it. At a
        chain end the bundled ones have none of a protonated aspartate or glutamate, a thiolate or a
        neutral lysine: such a residue gets its form of pH 7 there, and a warning names it. Inside a
        chain, ``amber10-constph.xml`` has templates of the protonated aspartate and glutamate in
        which the proton has no charge, and a call that would use one is refused: at a pH up to 4.4
        let every aspartate and glutamate titrate, hold one deprotonated with ``"ASP"`` or
        ``"GLU"`` in ``variants``, or take ``ff19SB-constph.xml``. A histidine above pH 6.5 that
        does not titrate and arrives with both ring protons keeps them and the charge +1 (one that
        titrated in a structure prepared before comes so), and a warning names it.

        A variant is a form of the residue it is given for, under that residue's plain name:
        ``"HID"``, ``"HIE"`` and ``"HIP"`` of a residue named HIS. A residue that is itself named
        for a form (HID, HIE, HIP, ASH, GLH, LYN, CYM, CYX: a topology of ``AmberPrmtopFile``, or a
        structure that was prepared before) and does not titrate is one that
        ``Modeller.addHydrogens`` has no hydrogen definitions for: it is kept as it is, no hydrogen
        is added to it or taken off, and an entry in ``variants`` for it is refused. If such a
        residue lacks hydrogens, a System cannot be built of the structure until the residue has its
        plain name and is given its hydrogens. (``PDBFile`` reads HID, HIE, HIP, HSD and HSP as HIS,
        ASH as ASP, GLH as GLU and CYX as CYS. HSE, LYN and CYM it does not know, and leaves the
        atoms of such a residue without bonds: name it HIS, LYS or CYS in the file.)
        Likewise a C terminus that is not selected and arrives protonated (with HXT) is left as
        it is, and no residue template of the force field matches it.

        A residue at a chain end that is named AS4, GL4 or HIP (a structure that was prepared
        before, and then cut) cannot keep that name: the side chain of a chain-terminal residue
        does not titrate, no residue template of a chain end has a side chain's dummy protons, and
        OpenMM adds no hydrogens to a residue named HIP. It is prepared as ASP, GLU or HIS, an
        aspartate or glutamate without its dummies, and a warning names it; a histidine keeps the
        ring protons it has.

        Two residues that are bonded, the C of one to the N of the other, over more than a bond
        spans are warned of: residues are missing between them (``PDBFile`` bonds each residue of
        a chain to the one that follows it in the file).

        Water that the structure came with (crystal water) needs the particles of the force
        field's water model, as ``Modeller.addHydrogens`` needs them of every residue but the
        hydrogens: under a model with a virtual site (OPC, TIP4P-Ew) it stops at a water without
        one ("missing 1 extra site"). Give such waters their hydrogens and their sites before the
        call, ``modeller.addHydrogens()`` and ``modeller.addExtraParticles(forcefield)``, or take
        them out (``modeller.deleteWater()``).

        :meth:`addSolvent` and ``addMembrane`` afterwards count each site in the state it starts in
        when they neutralize the structure: at pH 2 an aspartate that starts protonated is given no
        counterion.
        """
        if not isinstance(forcefield, CpHForceField):
            raise TypeError(
                f"forcefield has to be a protonica CpHForceField, which holds the protonation states; "
                f"got {type(forcefield).__name__}.")
        pH = checkedPH(pH)
        self._refuseIfCalled()
        topology, positions, plain = self._workingCopy()
        indices, ends, notes = self._selection(topology, positions, forcefield, residues, termini, plain)
        variants, templates = self._given(topology, forcefield, indices, ends, variants, residueTemplates)
        prepared_for = 7.0 if pH is None else pH
        without = [r for r in _formsWithoutTemplate(topology, positions, forcefield, prepared_for)
                   if variants is None or variants[r.index] is None]
        if without:
            variants = [None] * topology.getNumResidues() if variants is None else variants
            for residue in without:
                variants[residue.index] = residue.name
            notes.append(
                f"The residues {[_label(r) for r in without]} are at chain ends, where the force field has no "
                f"residue template for the form that pH {prepared_for:g} gives them: they are prepared in the "
                f"form of pH 7 ({' and '.join(sorted({r.name for r in without}))}).")
        side_chains = set(indices)
        charged = [r for r in topology.residues()
                   if TITRATABLE_NAME_MAP.get(r.name) == HISTIDINE_CPH_NAME and r.index not in side_chains
                   and {"HD1", "HE2"} <= {a.name for a in r.atoms()}
                   and (variants is None or variants[r.index] is None)]
        if charged and prepared_for > _HISTIDINE_PROTONATED_TO:
            notes.append(
                f"The side chains of the histidines {[_label(r) for r in charged]} do not titrate and come with "
                f"both ring protons, which they keep: each has the charge +1, at pH {prepared_for:g} as well. For a "
                f"neutral one give \"HID\" or \"HIE\" in variants=, which takes it for a residue that is named HIS "
                f"(residue.name = \"HIS\").")
        gaps = _gaps(topology, positions)
        if gaps:
            notes.append(
                "These residues are bonded, C to N, over a distance that no bond spans: "
                + "; ".join(f"{_label(first)} and {_label(second)}, {distance:.2f} nm" for first, second, distance in gaps)
                + ". Residues are missing from the structure between them (PDBFile bonds each residue of a "
                  "chain to the one that follows it in the file). They are prepared as residues inside a "
                  "chain; complete the structure before it is simulated.")
        for note in notes:                               # a call that is refused above has warned of nothing
            _warn(note)
        self._commit(*_prepared(topology, positions, forcefield, indices, ends, platform=platform,
                                variants=variants, residueTemplates=templates, pH=prepared_for),
                     forcefield, pH)

    def _addTitratableHydrogens(self, forcefield: CpHForceField, indices: Sequence[int],
                                termini: Sequence[Tuple[int, str]] = (), *,
                                platform: Optional[Platform] = None, addHydrogens: bool = True,
                                fixOrientation: bool = True, relax: bool = True) -> None:
        """
        :meth:`addTitratableHydrogens` for a selection by residue index, with stages that can be left
        out. It is what the public method calls once it has resolved its selection, and what a test
        calls that needs the structure of a stage in between.

        Parameters
        ----------
        forcefield : CpHForceField
        indices : sequence of int
            The indices of the residues whose side chains are to titrate. One that does not (a
            chain end, a cysteine whose sulfur is bonded to another residue, a residue that is not
            titratable) is refused.
        termini : sequence of (int, str)
            The termini to titrate, as ``(residue index, "N" or "C")``.
        platform : openmm.Platform, optional
        addHydrogens : bool, default=True
            Whether ``Modeller.addHydrogens`` is called. Without it no System of the whole structure
            is built before the sites are, so a structure that the force field cannot type as a
            whole can be prepared if it has its hydrogens; and nothing is relaxed.
        fixOrientation : bool, default=True
            Whether the carboxyl dummies are turned into the AMBER convention.
        relax : bool, default=True
            Whether the atoms that were added are energy-minimized.
        """
        self._refuseIfCalled()
        topology, positions, plain = self._workingCopy()
        if plain:
            _warn(self._plainNote(topology, plain))
        self._commit(*_prepared(topology, positions, forcefield, indices, termini, platform=platform,
                                addHydrogens=addHydrogens, fixOrientation=fixOrientation, relax=relax), forcefield)

    def _workingCopy(self) -> Tuple[app.Topology, List[Vec3], Dict[int, str]]:
        """
        A copy of the modeller's structure for a call to work on: with its bonds restored, and with
        the residues at chain ends that are named for constant pH under their plain names
        (:func:`_plainChainEnds`, whose account of those residues is returned with it). Its residues
        are those of the modeller's topology, in their order.
        """
        positions = _inNanometers(self.positions)
        if len(positions) != self.topology.getNumAtoms():
            raise ValueError(
                f"The modeller holds {len(positions)} positions for a topology of "
                f"{self.topology.getNumAtoms()} atoms.")
        topology, positions, _ = _rebuilt(self.topology, positions)
        _restoreBonds(topology, positions)
        return _plainChainEnds(topology, positions)

    @staticmethod
    def _plainNote(topology: app.Topology, plain: Dict[int, str]) -> str:
        """The warning of the residues at chain ends that were given their plain names."""
        residues = list(topology.residues())
        names = sorted({residues[i].name for i in plain})
        return (
            f"The residues {list(plain.values())} are at chain ends, and the side chain of a chain-terminal "
            f"residue does not titrate (Protonica has no protonation states for it): they are prepared as "
            f"{' and '.join(names)}"
            + (", without the dummy protons of their carboxyl groups." if set(names) & {"ASP", "GLU"} else "."))

    def _given(self, topology: app.Topology, forcefield: CpHForceField, indices: Sequence[int],
               termini: Sequence[Tuple[int, str]], variants, residueTemplates
               ) -> Tuple[Optional[List[Optional[str]]], Dict[int, str]]:
        """
        ``variants=`` and ``residueTemplates=`` of :meth:`addTitratableHydrogens`, checked against
        the selection: the variants as a list (or ``None``), the templates by residue index.
        ``topology`` is the working copy.
        """
        own = list(self.topology.residues())
        copies = list(topology.residues())
        side_chains = set(indices)
        selected = side_chains | {i for i, _ in termini}
        if variants is not None:
            if isinstance(variants, (str, bytes, dict)) or not hasattr(variants, "__len__") \
                    or not hasattr(variants, "__getitem__"):
                raise TypeError(
                    f"variants= takes a list with one entry for each residue of modeller.topology, the name "
                    f"of a variant or None; got {type(variants).__name__}.")
            if len(variants) != len(own):
                raise ValueError(
                    f"variants= holds {len(variants)} entries for a topology of {len(own)} residues: it takes "
                    f"one for each residue, None where Modeller.addHydrogens is to choose.")
            variants = list(variants)
            for i, variant in enumerate(variants):
                if variant is None:
                    continue
                if not isinstance(variant, str):
                    raise TypeError(
                        f"variants= takes the name of a variant or None for each residue; got {variant!r} for "
                        f"the residue {_label(own[i])}.")
                if i in side_chains:
                    forced = _FORCED_VARIANTS.get(_titratableNames(forcefield)[copies[i].name])
                    if variant != forced:
                        raise ValueError(
                            f"variants= gives the variant {variant!r} for the residue {_label(own[i])}, whose "
                            f"side chain is made titratable: such a residue is given all the protons that its "
                            f"protonation states name" + (f" (the variant {forced!r})" if forced else "")
                            + ". Give None for it.")
        templates: Dict[int, str] = {}
        if residueTemplates is not None:
            if not isinstance(residueTemplates, dict):
                raise TypeError(
                    f"residueTemplates= takes a dictionary of residues of modeller.topology and the names of "
                    f"their residue templates; got {type(residueTemplates).__name__}.")
            known = getattr(forcefield, "_templates", None)
            for residue, name in residueTemplates.items():
                if not isinstance(residue, app.Residue) or not isinstance(name, str):
                    raise TypeError(
                        f"residueTemplates= takes residues of modeller.topology and the names of their "
                        f"residue templates; got {residue!r}: {name!r}"
                        + (" (to pick a residue by its index, pass list(modeller.topology.residues())[index])."
                           if _isIndex(residue) else "."))
                if not _inPlace(own, residue):
                    raise ValueError(
                        f"residueTemplates= names the residue {_label(residue)}, which is not a residue of this "
                        f"modeller's topology. Take it from modeller.topology (a method that changes the "
                        f"structure makes a new topology, with new residues).")
                if known is not None and name not in known:
                    raise ValueError(
                        f"residueTemplates= gives the residue {_label(residue)} the residue template {name!r}, "
                        f"which the force field does not have.")
                if residue.index in selected:
                    raise ValueError(
                        f"residueTemplates= gives the residue template {name!r} for the residue "
                        f"{_label(residue)}, which is made titratable: the modeller chooses the template of "
                        f"such a residue.")
                templates[residue.index] = name
        return variants, templates

    def _commit(self, topology: app.Topology, positions: List[Vec3], entries: List[_Prepared],
                forcefield: CpHForceField, pH: Optional[float] = None) -> None:
        """Take over a prepared structure. The sites are built once here, so a call that returns has
        them; nothing of the modeller is changed before they are. With a pH, each starts in the state
        that its model pKa favors at it."""
        sites = [_buildTitrationSite(forcefield, entry.residue, entry.template) for entry in entries]
        if pH is not None:
            pKas = modelPKas()
            entries = [entry._replace(state=favoredState(site, pKas, pH)) for entry, site in zip(entries, sites)]
        self._inside += 1
        try:
            self.topology = topology
            self.positions = positions * nanometer
        finally:
            self._inside -= 1
        self._entries = entries
        self._forcefield = forcefield
        self._called = True

    def _selection(self, topology: app.Topology, positions: Sequence[Vec3], forcefield: CpHForceField,
                   residues, termini, plain: Optional[Dict[int, str]] = None
                   ) -> Tuple[List[int], List[Tuple[int, str]], List[str]]:
        """
        ``residues=`` and ``termini=`` of :meth:`addTitratableHydrogens` as residue indices and
        ``(residue index, terminus)`` pairs, with the warnings of what was left out, which the
        caller gives once nothing more can refuse the call. ``topology`` is the working copy, whose
        residues are those of the modeller's topology in the same order, and ``plain`` what
        :meth:`_workingCopy` says of the chain ends it renamed.
        """
        own = list(self.topology.residues())
        copies = list(topology.residues())
        plain = plain or {}
        hint = "to pick a residue by its index, pass list(modeller.topology.residues())[index]"

        def indexOf(residue: app.Residue) -> int:
            if not _inPlace(own, residue):
                raise ValueError(
                    f"The residue {_label(residue)} is not a residue of this modeller's topology. Take it "
                    f"from modeller.topology (a method that changes the structure makes a new topology, "
                    f"with new residues).")
            return residue.index

        graph = _bondGraph(topology)
        chain_ends = _chainEnds(topology, positions, graph)
        bound = _boundCysteines(topology)
        with_states, names = set(forcefield.protonationStates), _titratableNames(forcefield)

        # -- the side chains
        if residues is not None and not isinstance(residues, (list, tuple, set, frozenset)):
            if isinstance(residues, (str, app.Residue)):
                one = repr(residues) if isinstance(residues, str) else "residue"
                raise TypeError(f"residues= takes a list: residues=[{one}] for that one alone.")
            raise TypeError(
                f"residues= takes None, or a list of residue names and Residue objects; got "
                f"{type(residues).__name__}" + (f" ({hint})." if _isIndex(residues) else "."))
        chosen: Set[int] = set()
        by_name: Set[int] = set()
        if residues is None:
            by_name = {r.index for r in copies if names.get(r.name) in with_states and not _isNucleotide(r.atoms())}
        else:
            for item in residues:
                if isinstance(item, app.Residue):
                    index = indexOf(item)
                    name = copies[index].name
                    if name not in names:
                        raise ValueError(
                            f"The residue {_label(item)} does not titrate: the side chains that titrate "
                            f"are those of {sorted(names)}.")
                    if names[name] not in with_states:
                        raise ValueError(
                            f"The force field has no protonation states for {names[name]}, "
                            f"the residue template on which the residue {_label(item)} titrates.")
                    if index in chain_ends:
                        raise ValueError(
                            f"The residue {_label(item)} is at a chain end, and the side chain of a "
                            f"chain-terminal residue does not titrate (Protonica has no protonation states "
                            f"for it). Its terminus may: termini=.")
                    if names[name] == "CYS" and index in bound:
                        raise ValueError(
                            f"The residue {_label(item)} cannot titrate: its sulfur is bonded to another residue "
                            f"(a disulfide bond, or a ligand).")
                    chosen.add(index)
                elif isinstance(item, str):
                    if item not in names:
                        raise ValueError(
                            f"residues= names {item!r}, which is no residue that titrates: the names are "
                            f"{sorted(names)}.")
                    template = names[item]
                    if template not in with_states:
                        raise ValueError(
                            f"The force field has no protonation states for {template}, the residue "
                            f"template on which {item} titrates.")
                    by_name |= {r.index for r in copies if names.get(r.name) == template}
                else:
                    raise TypeError(
                        f"residues= takes residue names and Residue objects; got {item!r}"
                        + (f" ({hint})." if _isIndex(item) else "."))
        at_ends = sorted(i for i in by_name - chosen if i in chain_ends)
        locked = sorted(i for i in by_name - chosen
                        if i not in chain_ends and names[copies[i].name] == "CYS" and i in bound)
        indices = sorted(chosen | (by_name - set(at_ends) - set(locked)))

        # -- the termini
        available = _candidateTermini(topology, forcefield, chain_ends, graph[0], bound)
        both: List[int] = []
        if isinstance(termini, (bool, np.bool_)):
            ends: List[Tuple[int, str]] = []
            if termini:
                both = sorted({i for i, _ in available if [j for j, _ in available].count(i) > 1})
                ends = [t for t in available if t[0] not in both]
        elif not isinstance(termini, (list, tuple, set, frozenset)):
            raise TypeError(
                "termini= takes False (no terminus), True (every terminus that the force field titrates) "
                f"or a list of (residue, 'N' or 'C'); got {termini!r}.")
        else:
            ends = []
            for item in termini:
                if not (isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], app.Residue)
                        and isinstance(item[1], str)):
                    whole = _isIndex(item) or isinstance(item, (app.Residue, str))
                    first = isinstance(item, (tuple, list)) and len(item) == 2 and _isIndex(item[0])
                    raise TypeError(
                        f"termini= takes a list of (residue, 'N' or 'C') pairs; got {item!r}"
                        + (" where a pair belongs: termini=[(residue, 'N')]." if whole
                           else f" ({hint})." if first else "."))
                if item[1] not in ("N", "C"):
                    raise ValueError(f"A terminus is 'N' or 'C'; got {item[1]!r} for the residue {_label(item[0])}.")
                pair = (indexOf(item[0]), item[1])
                if pair not in ends:
                    ends.append(pair)
            ends.sort()
            # What cannot titrate is refused here, in the words of the call: by residue, where
            # _checkedSelection, which works on indices, would name it by its index.
            for index, terminus in ends:
                if (index, terminus) in available:
                    continue
                if terminus not in chain_ends.get(index, ()):
                    reason = f"the residue is not at the {terminus} end of a chain"
                elif terminus == "C" and not _hasCarboxylate(copies[index], graph[0]):
                    reason = "it lacks the C terminus's second oxygen (OXT)"
                else:
                    reason = "the force field has no protonation states for it"
                what = _terminusLabel(copies[index], terminus)
                raise ValueError(
                    f"{what[0].upper()}{what[1:]} cannot titrate: {reason}. "
                    + ("The termini that can: "
                       + ", ".join(_terminusLabel(copies[i], t) for i, t in available) + "."
                       if available else "The force field titrates no terminus of this structure."))
            crowded = sorted({i for i, _ in ends if [j for j, _ in ends].count(i) > 1})
            if crowded:
                raise ValueError(
                    f"The residue {_label(copies[crowded[0]])} would carry two titration sites, both its "
                    f"termini; a residue carries at most one site.")

        # -- what was left out, for the caller to say once everything is read (a call that is refused
        #    has warned of nothing). A chain end that was given its plain name is named once, by that.
        notes: List[str] = []
        if not (chosen or by_name or ends) and (residues is None or len(residues)):
            named = {template: name for name, template in reversed(names.items())}  # (its first name)
            titrated = sorted(name for template, name in named.items() if template in with_states
                              and not _isNucleotide(forcefield._templates[template].atoms))
            notes.append(
                "No residue of this structure titrates: "
                + (f"it has none of those that residues= names ({', '.join(sorted(set(residues)))})." if residues
                   else f"it has none of those that the force field titrates ({', '.join(titrated)})." if titrated
                   else "the force field has no protonation states. Load a file that has them among the others, "
                        "as in CpHForceField('amber10-constph.xml', 'tip3p.xml')."))
        if isinstance(termini, (bool, np.bool_)) and termini and not available:
            notes.append(
                "termini=True selects no terminus: the force field has "
                + ("protonation states for none of the chain ends of this structure (a C terminus needs its "
                   "second oxygen, OXT)." if any(re.fullmatch("N[A-Z]{3}|C[A-Z]{3}4", name) for name in with_states)
                   else "no protonation states for termini (ff19SB-constph.xml has them, amber10-constph.xml "
                        "has not)."))
        if plain:
            notes.append(self._plainNote(topology, plain))
        at_ends = [i for i in at_ends if i not in plain]
        if at_ends:
            selected = set(ends)
            free = [i for i in at_ends if any(j == i and (j, t) not in selected for j, t in available)]
            notes.append(
                f"The side chains of {[_label(copies[i]) for i in at_ends]} are left out: they are at "
                f"chain ends, and Protonica has no protonation states for the side chain of a "
                f"chain-terminal residue." + (" Their termini may titrate (termini=)." if free else ""))
        if locked:
            notes.append(
                f"The cysteines {[_label(copies[i]) for i in locked]} are left out: their sulfur is bonded to "
                f"another residue (a disulfide bond, or a ligand), and they cannot titrate.")
        if both:
            notes.append(
                f"The termini of {[_label(copies[i]) for i in both]} are left out: they are "
                f"one-residue chains, whose two termini cannot both titrate (a residue carries at "
                f"most one site).")
        return indices, ends, notes

    # ------------------------------------------------------------------ the sites
    def getTitrationSites(self) -> List[TitrationSite]:
        """
        The titration sites of the residues and termini that were made titratable, for the
        structure as it is now.

        Returns
        -------
        list of TitrationSite
            One per selected residue, in the order of the residues in the topology, each holding
            the indices that its atoms have in ``modeller.topology`` now and the state it starts in
            (``currentState``; see ``pH`` of :meth:`addTitratableHydrogens`). The side chain of a
            residue is named by the residue (``"AS4"``, ``"HIP"``), a terminus by its residue
            template (``"NALA"``, ``"CALA4"``). The list is built anew at each call, so the sites of
            one call are not those of another.

        Raises
        ------
        RuntimeError
            If :meth:`addTitratableHydrogens` has not been called; if a topology was assigned to
            the modeller after it; or if a prepared residue is no longer at its place in the
            topology, or no longer has its name (the topology was changed in place).
        ValueError
            If a prepared residue no longer holds an atom of its states (it was deleted), or holds
            atoms that it did not have when it was prepared (hydrogens were added to it, or an atom
            under a name it holds already): the site's states do not name them, and a System may
            take another residue template for the residue than the one the states are from, or none.

        Notes
        -----
        Call it after the last change to the structure, and give the simulation the topology of the
        same moment: ``CpHSimulation(modeller.topology, system, integrator,
        modeller.getTitrationSites(), ...)``. Sites taken before ``addSolvent()`` are still right
        afterwards, because the solute stays first; sites taken before a ``delete()`` or an
        ``addHydrogens()`` that changes an earlier residue are not.

        A prepared side chain keeps its site when the residue beside it in the chain is deleted,
        and OpenMM builds no System of that structure ("No template found": the chain end lacks
        its hydrogens). Once the inherited ``addHydrogens()`` has given it those, the residue is a
        chain-terminal one, whose side chain does not titrate, and its site is refused here. The
        structure is then prepared again, in a new modeller: ``CpHModeller(modeller.topology,
        modeller.positions)``.
        """
        if self._entries is None:
            if self._forgotten is not None:
                raise RuntimeError(
                    f"This modeller no longer knows what it made titratable: {self._forgotten}. Prepare "
                    f"the structure in a new one: CpHModeller(modeller.topology, modeller.positions), and "
                    f"addTitratableHydrogens() on that with the same selection (a structure that has its "
                    f"hydrogens is then not changed).")
            raise RuntimeError(
                "There are no titration sites yet: call addTitratableHydrogens(forcefield, ...) first.")
        own = list(self.topology.residues())
        for entry in self._entries:
            residue = entry.residue
            there = _inPlace(own, residue)
            if not there or residue.name != entry.name:
                chain, number, code = _key(residue)
                raise RuntimeError(
                    f"The residue {entry.name} {number}{str(code).strip()}"
                    + (f" of chain {str(chain).strip()}" if str(chain).strip() else "")
                    + " that was made titratable is "
                    + (f"now {_label(residue)}" if there else "no longer in the topology at its place")
                    + ": the topology was changed in a way the modeller did not follow. Prepare the "
                      "structure again, in a new CpHModeller.")
            held = Counter(a.name for a in residue.atoms())
            gained = sorted(name for name, count in held.items() if name not in entry.atoms or count > 1)
            if gained:
                raise ValueError(
                    f"The residue {_label(residue)} holds atoms that it did not have when it was made "
                    f"titratable: {gained}. The protonation states of its site, those of the residue template "
                    f"'{entry.template or entry.name}', do not name them, and a System may take another "
                    f"template for the residue, or none (a residue that has come to a chain end and was "
                    f"given the hydrogens of one; a histidine that was given its second ring proton; a "
                    f"proton that was taken off and added again under another name). Prepare the structure "
                    f"again, in a new one: CpHModeller(modeller.topology, modeller.positions).")
        sites = [_buildTitrationSite(self._forcefield, entry.residue, entry.template, entry.state)
                 for entry in self._entries]
        return sorted(sites, key=lambda site: site.residueIndex)

    # ------------------------------------------------------------------ Modeller's methods
    def delete(self, toDelete) -> None:
        """
        Delete chains, residues, atoms or bonds, as ``Modeller.delete`` does.

        A residue that was made titratable and is deleted has no site any more; the others keep
        theirs. (A residue is deleted when it, its chain or every atom of it is.) A prepared residue
        that loses only some of its atoms keeps its site, which :meth:`getTitrationSites` then
        cannot build if the atom is one its states name. Deleting the residue beside a prepared
        one in its chain makes that one a chain end: see the notes of :meth:`getTitrationSites`.
        """
        toDelete = list(toDelete)                        # deleteWater() passes a generator: read it once
        if self._entries:
            own = list(self.topology.residues())
            if not all(_inPlace(own, entry.residue) for entry in self._entries):
                self._forget("a residue that was made titratable was no longer in the topology at its place "
                             "when delete() was called")
        if self._entries:
            doomed = set(toDelete)
            self._kept = [residue for chain in self.topology.chains() if chain not in doomed
                          for residue in chain.residues()
                          if residue not in doomed and any(atom not in doomed for atom in residue.atoms())]
        self._inside += 1
        try:
            super().delete(toDelete)                     # assigns the new topology: _follow() takes it from there
        finally:
            self._inside -= 1
            self._kept = None

    def _counting(self, forcefield):
        """The force field for a method that counts the structure's charge to neutralize it: the one
        given, unless a site starts in another state than its first, whose charge its residue template
        has (:class:`_StartStates`)."""
        return _StartStates(forcefield, self) if any(entry.state for entry in self._entries or ()) else forcefield

    @functools.wraps(app.Modeller.addSolvent)
    def addSolvent(self, forcefield, model="tip3p", *args, **kwargs):
        self._inside += 1
        try:
            return super().addSolvent(self._counting(forcefield), _WATER_BOXES.get(model, model), *args, **kwargs)
        finally:
            self._inside -= 1

    # (inspect.cleandoc: Python strips a docstring's indentation at compile time from 3.13 on only)
    addSolvent.__doc__ = inspect.cleandoc(app.Modeller.addSolvent.__doc__ or "") + "\n\n" + inspect.cleandoc("""
        Notes
        -----
        This is ``Modeller.addSolvent`` with two water models more: ``model`` also takes ``'opc'``
        and ``'opc3'``, for which OpenMM has no box of its own. The water is then placed as
        ``'tip4pew'`` (with its virtual site) and as ``'tip3p'``, and its molecules take the model's
        own geometry when the simulation applies the constraints of the force field (rigid water,
        which is the default of ``createSystem``). The titration sites of a structure that was made
        titratable are kept (see :meth:`getTitrationSites`), and ``neutralize=True`` counts each of
        them in the protonation state it starts in (``pH`` of :meth:`addTitratableHydrogens`).
        """) + "\n"


class _StartStates:
    """
    A force field for the methods of ``Modeller`` that count the charge of the structure: a System
    that it makes of the modeller's topology holds each titration site in the state it starts in,
    where a residue template has the charge of the first. All else is the force field's own.
    """

    def __init__(self, forcefield, modeller: CpHModeller) -> None:
        self._forcefield = forcefield
        self._modeller = modeller

    def __getattr__(self, name: str):
        return getattr(self._forcefield, name)

    def createSystem(self, topology: app.Topology, *args, **kwargs):
        system = self._forcefield.createSystem(topology, *args, **kwargs)
        if topology is self._modeller.topology:
            for force in system.getForces():
                if not isinstance(force, NonbondedForce):
                    continue
                for site in self._modeller.getTitrationSites():
                    for atom in site.getCurrentState().atoms:
                        _, sigma, epsilon = force.getParticleParameters(atom.index)
                        force.setParticleParameters(atom.index, atom.nonbondedParams.charge, sigma, epsilon)
        return system


def _followed(name: str, neutralizes: bool = False):
    """A method of ``Modeller`` that builds a new topology, wrapped so that the modeller knows the
    topology it assigns is its own and keeps what it prepared. One that ``neutralizes`` takes the
    force field first, and is given one that counts the charge of the sites as they start."""
    @functools.wraps(getattr(app.Modeller, name))
    def method(self, *args, **kwargs):
        if neutralizes and args:
            args = (self._counting(args[0]),) + args[1:]
        elif neutralizes and "forcefield" in kwargs:
            kwargs["forcefield"] = self._counting(kwargs["forcefield"])
        self._inside += 1
        try:
            return getattr(super(CpHModeller, self), name)(*args, **kwargs)
        finally:
            self._inside -= 1
    return method


# (convertWater is deprecated in OpenMM: a later version without it still imports this module)
for _name in ("add", "deleteWater", "convertWater", "addHydrogens", "addExtraParticles", "addMembrane"):
    if hasattr(app.Modeller, _name):
        setattr(CpHModeller, _name, _followed(_name, neutralizes=_name == "addMembrane"))
del _name

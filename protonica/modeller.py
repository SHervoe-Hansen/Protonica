"""
modeller.py: Provides the CpHModeller class, an OpenMM Modeller for constant-pH molecular dynamics.

The class makes the residues and termini of a structure titratable and returns their titration
sites.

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
# openmm.unit defines its units dynamically, so static analysis cannot see these names.
# noinspection PyUnresolvedReferences
from openmm.unit import Quantity, kilojoule_per_mole, nanometer

from ._quantities import checkedPH
from ._warnings import warnTheScript as _warn
from .cphforcefield import CpHForceField
from .titration_data import ProtonationState, TitrationSite, favoredState, modelPKas

__all__ = ["CpHModeller", "TITRATABLE_NAME_MAP"]

# ---------------------------------------------------------------------------
# Residue names and their titratable templates. This mapping is defined only here.
#
# The keys are all residue names that are recognized. They include the standard names (ASP, GLU,
# HIS) and the constant-pH names (AS4, GL4, HIP). The value is the name of the titratable template
# in the constant-pH force field, which is the residue with the <Protons> block. A structure can
# therefore come from an ordinary PDB file with standard names, or from Amber/tleap with constant-pH
# names, as in the reference structures ``*_leap.pdb``.
#
# ``CpHModeller.addTitratableHydrogens`` renames a selected residue to this value. A name that maps
# to itself, such as AS4 or CYS, does not change, because the residue already has its titratable
# name. The keys are also the names that the argument ``residues=`` of this method accepts.
# ---------------------------------------------------------------------------
TITRATABLE_NAME_MAP: Dict[str, str] = {
    # Aspartate and glutamate, with five states and dummy protons in the syn and anti positions. The
    # names of the protonated acids, ASH and GLH, are included, and their proton is replaced by the
    # four dummies. The PDBFile class of OpenMM reads these two names as ASP and GLU, but the
    # topology of an AmberPrmtopFile keeps them.
    "ASP": "AS4", "AS4": "AS4", "ASH": "AS4",
    "GLU": "GL4", "GL4": "GL4", "GLH": "GL4",
    # Histidine. The Amber names (HIS, HID, HIE) and the CHARMM names (HSD, HSE, HSP, as written by
    # CHARMM-GUI) all map to the fully protonated HIP.
    "HIS": "HIP", "HID": "HIP", "HIE": "HIP", "HIP": "HIP",
    "HSD": "HIP", "HSE": "HIP", "HSP": "HIP",
    # Cysteine as thiol (CYS) and thiolate (CYM). CYX is left out on purpose, because a cysteine in
    # a disulfide bond cannot titrate. The PDBFile class of OpenMM renames CYX to CYS (see
    # pdbNames.xml), so a cysteine in a disulfide bond can also have the name CYS. Every cysteine
    # whose SG is bonded to another residue is therefore left out as well (see
    # :func:`_boundCysteines`).
    "CYS": "CYS", "CYM": "CYS",
    # Tyrosine.
    "TYR": "TYR",
    # Lysine, protonated (LYS) and neutral (LYN).
    "LYS": "LYS", "LYN": "LYS",
}


def _titratableNames(forcefield: CpHForceField) -> Dict[str, str]:
    """
    Return the names of the residues with a titratable side chain, each with its template.

    These are the names in :data:`TITRATABLE_NAME_MAP`. Every other residue for which the force
    field has protonation states is included under its own name. The templates of the chain ends
    also have states, but they belong to a family and are left out.
    """
    known = {*TITRATABLE_NAME_MAP, *TITRATABLE_NAME_MAP.values(), *forcefield.protonationFamilies}
    return {**TITRATABLE_NAME_MAP, **{name: name for name in forcefield.protonationStates if name not in known}}


def _isNucleotide(atoms: Iterable[Any]) -> bool:
    """Return whether the atoms are those of a nucleotide.

    The bundled amber10 force field has states for some nucleotides, but Protonica has no pKa for
    them. They titrate only if the user selects them by name."""
    return any(atom.name == "C4'" for atom in atoms)


# The hydrogen definitions that Modeller received from the template of a force field and not from a
# file, by residue name. They are stored here so that they can be replaced if another force field
# has other hydrogens.
_KNOWN_FROM_TEMPLATES: Dict[str, Any] = {}


@functools.lru_cache(maxsize=None)
def _knownToOpenMM() -> FrozenSet[str]:
    """Return the names of the residues for which OpenMM has hydrogen definitions.

    They are read from OpenMM's data file, because ``Modeller`` loads the definitions only at the
    first call of ``addHydrogens()``."""
    root = ElementTree.parse(os.path.join(os.path.dirname(app.__file__), "data", "hydrogens.xml")).getroot()
    return frozenset(residue.get("name", "") for residue in root.findall("Residue"))


def _defineHydrogens(forcefield: CpHForceField, names: Iterable[str]) -> None:
    """Define the hydrogens of residues that ``Modeller.addHydrogens`` does not know.

    The definitions are taken from the residue templates of the force field."""
    for name in sorted(set(names) - _knownToOpenMM()):
        if name in app.Modeller._residueHydrogens and app.Modeller._residueHydrogens[name] is not _KNOWN_FROM_TEMPLATES.get(name):
            continue
        atoms = forcefield._templates[name].atoms
        hydrogens = "".join(f"<H name={quoteattr(atom.name)} parent={quoteattr(atoms[atom.bondedTo[0]].name)}/>"
                            for atom in atoms if atom.element is not None and atom.element.symbol == "H" and atom.bondedTo)
        app.Modeller.loadHydrogenDefinitions(StringIO(f"<Residues><Residue name={quoteattr(name)}>{hydrogens}</Residue></Residues>"))
        _KNOWN_FROM_TEMPLATES[name] = app.Modeller._residueHydrogens[name]

# The constant-pH name of every histidine, which is the name of the doubly protonated form.
# Histidine needs special handling when its hydrogens are added. OpenMM defines these hydrogens
# under the name "HIS", and HID, HIE and HIP are variants of it. The residue is therefore called
# "HIS" while its hydrogens are added, and its variant is set to this name. It is renamed only
# afterwards. In this way, a histidine that is neutral or has no hydrogens, for example from an
# X-ray structure, gets both ring protons, which the constant-pH model needs.
HISTIDINE_CPH_NAME = "HIP"

#: The variant that a selected residue gets in ``Modeller.addHydrogens``, by its titratable name. It
#: is the variant with all protons, because a site needs every proton of its states. Without a
#: variant, ``Modeller.addHydrogens`` chooses the form by the pH. A lysine above pH 10 then gets
#: only two of its three protons, and a cysteine above pH 8.5 gets no HG. Tyrosine has no variants.
#: AS4 and GL4 have separate hydrogen definitions (``data/carboxylprotons.xml``).
_FORCED_VARIANTS: Dict[str, str] = {HISTIDINE_CPH_NAME: "HIP", "LYS": "LYS", "CYS": "CYS"}

#: The residues whose form ``Modeller.addHydrogens`` chooses by the pH alone. Each entry contains
#: the hydrogen that makes the difference, the highest pH at which it is added, and the Amber name
#: of the form that does not occur at pH 7. The force fields of Amber have residue templates for
#: these four forms inside a chain, but not at a chain end (see :func:`_formsWithoutTemplate`).
_FORMS_BY_PH: Dict[str, Tuple[str, float, str]] = {
    "ASP": ("HD2", 4.4, "ASH"), "GLU": ("HE2", 4.4, "GLH"), "CYS": ("HG", 8.5, "CYM"), "LYS": ("HZ3", 10.0, "LYN"),
}

#: The highest pH at which ``Modeller.addHydrogens`` gives a histidine both ring protons.
_HISTIDINE_PROTONATED_TO = 6.5


# ---------------------------------------------------------------------------
# Geometry of the carboxyl dummy protons for each constant-pH residue.
#
# The orientation of a carboxyl proton is given by its C-C-O-H dihedral. For each residue, the table
# contains the two carbons of this dihedral. It also contains the two protons of each carboxyl
# oxygen as an ordered pair ``(h_cis, h_trans)``. The dihedral should be about 0 deg for ``h_cis``
# and about 180 deg for ``h_trans``. It is calculated by :func:`_dihedral_deg`, in the same
# convention as the CustomTorsionForce of OpenMM.
#
# The assignment follows the reference structures from Amber/tleap (``tests/amber/*_leap.pdb``). In
# these structures, the second proton on each oxygen (HD12/HD22, HE12/HE22) is near 0 deg, and the
# first one (HD11/HD21, HE11/HE21) is near 180 deg. :func:`_orientCarboxylProtons` restores this
# assignment, so a structure that gets its hydrogens here has its dummy protons in the same places
# as in Amber. Both positions have the same energy in this model. The choice is therefore only a
# convention, and the one of Amber is used.
#
# The words "cis" and "trans" must not be confused with syn and anti. Here, they describe the
# C-C-O-H dihedral. For a carboxylic acid, syn and anti describe the H-O-C=O dihedral. The carboxyl
# group is planar, so the two dihedrals differ by exactly 180 deg. The "trans" protons of this table
# (the first ones, HD11/HD21 and HE11/HE21) are therefore syn (Z) in the usual chemical sense, and
# the "cis" protons are anti (E). Syn is the rotamer that is more stable in water, by about 2
# kcal/mol, and it makes up about 95 % of the protonated macrostate.
# calibration.carboxylateSymmetryReport uses the chemical terms. If the two conventions are mixed,
# its labels are swapped.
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
# Titratable termini, as in ff19SB-constph.xml.
#
# An N terminus titrates on the N-terminal template of its residue (NALA, NGLY, ...). The <Protons>
# block of this template contains the charged amine and the neutral amine, in which H3 is a dummy.
#
# A C terminus titrates on a template CX4 (CALA4, ...), which has four places for the proton. It is
# the C-terminal template with two dummy protons on each carboxyl oxygen, HO1/HO2 on O and HXT1/HXT2
# on OXT. The preparation adds these protons. As for AS4/GL4, the first one on each oxygen is trans
# in the CA-C-O-H dihedral (syn in the chemical sense), and the second one is cis.
#
# A terminal residue keeps its name. Its atoms get the names of the template that OpenMM assigns to
# it, because its protonation states use these names. For example, an N-terminal proton that was
# read as "H" becomes "H1".
# ---------------------------------------------------------------------------
C_TERMINAL_GEOMETRY: Dict[str, Any] = {
    "carbons": ("CA", "C"),
    "oxygens": (
        ("O", ("HO2", "HO1")),       # HO2 ~0 deg (cis), HO1 ~180 deg (trans)
        ("OXT", ("HXT2", "HXT1")),
    ),
}
#: The OH-HO bond length and the C-OH-HO angle of ff19SB, used to place a new carboxyl dummy proton.
_HYDROXYL_BOND_NM = 0.096
_HYDROXYL_ANGLE_DEG = 113.0
#: The residue types (names of ff19SB) that a residue can have at a chain end, by its residue name.
#: A residue that is not listed has its own name as the type.
_TERMINAL_RESIDUE_TYPES: Dict[str, Tuple[str, ...]] = {
    "HIS": ("HID", "HIE", "HIP"), "HID": ("HID",), "HIE": ("HIE",), "HIP": ("HIP",),
    "HSD": ("HID",), "HSE": ("HIE",), "HSP": ("HIP",),
}
#: The names of the four dummy carboxyl protons of a C terminus.
_C_TERMINAL_DUMMIES = ("HO1", "HO2", "HXT1", "HXT2")


#: The maximum length of a peptide bond in nm. Two residues without this bond in the topology count
#: as linked if their C and N are closer than this.
_PEPTIDE_BOND_NM = 0.2

# ---------------------------------------------------------------------------
# Bonds of AS4 and GL4, for a structure that does not contain them.
#
# PDBFile creates the bonds of the residues that it knows by name, and it does not know AS4 and GL4.
# A PDB file from tleap has no CONECT records for them, so these two residues have no bonds after
# reading. Protonica does not register the names with ``Topology.loadBondDefinitions``. PDBFile
# would then bond the C of such a residue to the N of the next one at any distance, even across a
# chain break. The tables contain the bonds of the two residue templates in the constant-pH force
# fields. The bonds of a chain end are added if its atoms are present.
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

#: The water boxes of ``Modeller.addSolvent`` that are used for the two models without a box in
#: OpenMM. The molecules get the geometry of their own model when the constraints of the force field
#: are applied.
_WATER_BOXES: Dict[str, str] = {"opc": "tip4pew", "opc3": "tip3p"}

#: The file with the hydrogen definitions of AS4 and GL4, which ``Modeller.addHydrogens`` needs.
_HYDROGEN_DEFINITIONS = str(Path(__file__).resolve().parent / "data" / "carboxylprotons.xml")
app.Modeller.loadHydrogenDefinitions(_HYDROGEN_DEFINITIONS)


def _norm180(angle: float) -> float:
    """Wrap an angle in degrees to the half-open interval [-180, 180)."""
    return ((angle + 180.0) % 360.0) - 180.0


def _near_trans(angle: float, threshold_deg: float = 90.0) -> bool:
    """Return True if the (wrapped) dihedral is closer to 180 deg than to 0 deg."""
    return abs(_norm180(angle)) > threshold_deg


# -------------------------
# Internal helper functions
# -------------------------
def _as_array(point) -> np.ndarray:
    """Return a point as an array in nanometers.

    The point is a ``Vec3`` or a row of a positions array, with or without a length unit."""
    if isinstance(point, Quantity):
        point = point.value_in_unit(nanometer)
    return np.asarray(point, dtype=float)


def _vec(a: Vec3, b: Vec3) -> np.ndarray:
    """
    Return the vector from point `a` to point `b` as a NumPy array.

    Parameters
    ----------
    a : openmm.Vec3 or array_like
        The starting point (a ``Vec3`` or a row of a positions array).
    b : openmm.Vec3 or array_like
        The end point.

    Returns
    -------
    numpy.ndarray, shape (3,)
        The Cartesian vector `b - a` in nanometers.
    """
    return _as_array(b) - _as_array(a)


def _dihedral_deg(p1: Vec3, p2: Vec3, p3: Vec3, p4: Vec3) -> float:
    """
    Calculate the dihedral angle of four points in degrees.

    This is the torsion around the bond between the points `p2` and `p3`.

    Parameters
    ----------
    p1, p2, p3, p4 : openmm.Vec3 or array_like
        The four points that define the dihedral angle. Each is a ``Vec3`` or a row of a positions
        array, in nanometers or with a length unit.

    Returns
    -------
    float
        The dihedral angle in degrees, between -180 and 180.

    Notes
    -----
    The central bond vector is normalized, and the two other bond vectors are projected onto the
    plane perpendicular to it. `atan2` then gives the angle with the correct sign. The result
    follows the IUPAC convention, like ``theta`` in the ``CustomTorsionForce`` of OpenMM. The last
    bond vector must be ``p4 - p3``. With ``p3 - p4``, every result would differ by 180 deg from the
    torsions of OpenMM, and no error would show it.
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
    Rotate `point` by `angle_deg` degrees about the line from `axis_start` to `axis_end`.

    This function moves a carboxyl dummy proton between the cis (~0 deg) and the trans (~180 deg)
    orientation. The proton is rotated by 180 deg about the C-O bond. Because the oxygen lies on the
    axis of rotation, only the ``C-C-O-H`` dihedral changes, while the O-H bond length and the C-O-H
    angle stay exactly the same.

    Parameters
    ----------
    point : openmm.Vec3 or array_like
        The point to rotate. It is a ``Vec3`` or a row of a positions array, in nanometers or with a
        length unit.
    axis_start, axis_end : openmm.Vec3 or array_like
        Two points that define the axis of rotation. For a carboxyl proton these are the second
        carbon and the oxygen (``C(2)`` and ``O``).
    angle_deg : float
        The angle of rotation in degrees.

    Returns
    -------
    openmm.Vec3
        The rotated point as plain numbers in nanometers. An input with a length unit is converted
        to nanometers first.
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
    """Return the position of an atom D, given the atoms A, B and C before it.

    ``bond`` is the distance C-D in nm. The angle is B-C-D and the dihedral is A-B-C-D, both in
    degrees."""
    angle, torsion = np.radians(angle_deg), np.radians(torsion_deg)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d = np.array([-bond * np.cos(angle), bond * np.sin(angle) * np.cos(torsion),
                  bond * np.sin(angle) * np.sin(torsion)])
    return c + d[0] * bc + d[1] * m + d[2] * n


# ---------------------------------------------------------------------------
# Reading a structure (all positions are plain numbers in nanometers)
# ---------------------------------------------------------------------------
def _inNanometers(positions) -> List[Vec3]:
    """Return the positions as a new list of plain ``Vec3`` in nanometers. A quantity is converted."""
    if isinstance(positions, Quantity):
        positions = positions.value_in_unit(nanometer)
    return [Vec3(float(p[0]), float(p[1]), float(p[2])) for p in positions]


def _label(residue: app.Residue) -> str:
    """Return the name of a residue for messages, such as ``"ASP 52 of chain A (index 51)"``."""
    chain = str(residue.chain.id).strip()
    code = str(residue.insertionCode).strip()
    return f"{residue.name} {residue.id}{code}" + (f" of chain {chain}" if chain else "") + f" (index {residue.index})"


def _terminusLabel(residue: app.Residue, terminus: str) -> str:
    """Return the name of a terminus for messages.

    An example is ``"the N terminus of ALA 1 of chain A (index 0)"``."""
    return f"the {terminus} terminus of {_label(residue)}"


def _isIndex(value: Any) -> bool:
    """Return whether a value is a whole number (``True`` and ``False`` do not count).

    This is checked where a residue is expected. A whole number is then most likely meant as the
    index of the residue."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _isHydrogen(atom: app.Atom) -> bool:
    return atom.element is not None and atom.element.symbol == "H"


def _bondGraph(topology: app.Topology) -> Tuple[Dict[int, List[app.Atom]], Set[int]]:
    """Return the neighbors of the atoms, and the atoms that are bonded to another residue.

    The first result is ``{atom index: the atoms bonded to it}``. The second is the set of the
    indices of all atoms with a bond to an atom of another residue."""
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
    Return the indices of the residues whose ``SG`` is bonded to an atom of another residue.

    These are the two cysteines of a disulfide bond, and a cysteine with a ligand on its sulfur.
    Such a sulfur has no proton, so the cysteine cannot titrate. ``Modeller.addHydrogens`` uses the
    same rule and adds no proton to it. The bonds are checked and not the residue name, because the
    ``PDBFile`` class of OpenMM renames ``CYX`` to ``CYS`` when it reads a file.
    """
    found: Set[int] = set()
    for first, second in topology.bonds():
        if first.residue.index != second.residue.index:
            found.update(atom.residue.index for atom in (first, second) if atom.name == "SG")
    return found


def _chainEnds(topology: app.Topology, positions: Sequence[Vec3],
               graph: Optional[Tuple[Dict[int, List[app.Atom]], Set[int]]] = None) -> Dict[int, Tuple[str, ...]]:
    """
    Return the chain ends of a structure as ``{residue index: ("N",), ("C",) or ("N", "C")}``.

    Only amino-acid residues are considered. These are the residues with the atoms N, CA and C. The
    backbone N or C of such a residue is a chain end if it is not bonded to an atom of another
    residue and if one of these conditions is met:

    - It has the atoms of a terminus. These are a second oxygen on C, or two or more protons on N.
    - It is not within a bond length of the C of the residue before it, or of the N of the residue
      after it in the chain.

    The second condition is for a topology in which the bond between two residues is missing. This
    happens if PDBFile does not know the names of the residues and the file has no CONECT records.
    The first condition also recognizes two chain ends that follow each other in one chain without a
    bond. AmberPrmtopFile, for example, puts all residues into one chain.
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
    Return the pairs of residues whose C-N bond is too long to be real, each with its length in nm.

    A bond is too long if it is longer than :data:`_PEPTIDE_BOND_NM`. ``PDBFile`` bonds every
    residue of a chain to the next one in the file, even if the residues between them are missing
    from the structure.

    In a periodic box, the distance to the nearest image is used. A chain that is written across the
    edge of its box therefore has no gap. The box is ignored if one of its sides is shorter than
    twice the maximum length, because it is then not the box of the structure. An example is the
    unit cube ``CRYST1 1.000 1.000 1.000`` in a file without a cell, which ``PDBFile`` reads as a
    box of 0.1 nm. In such a box, every atom would have an image within a bond length of every other
    atom.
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
    """Return whether the backbone C of a residue has the second oxygen of a C terminus.

    This oxygen is normally called OXT, but it can have any name."""
    c = next((a for a in residue.atoms() if a.name == "C"), None)
    if c is None:
        return False
    return sum(1 for p in neighbors.get(c.index, ())
               if p.residue.index == residue.index and p.element is not None and p.element.symbol == "O") >= 2


def _hasCTerminalDummies(residue: app.Residue) -> bool:
    """Return whether a residue has the four dummy carboxyl protons of a C terminus."""
    names = {a.name for a in residue.atoms()}
    return set(_C_TERMINAL_DUMMIES) <= names and {"CA", "C", "O", "OXT"} <= names


def _terminalTemplates(forcefield: CpHForceField, residue: app.Residue, terminus: str,
                       bound: Set[int]) -> List[str]:
    """Return the titratable templates of the force field that a residue can have at this chain end."""
    types = _TERMINAL_RESIDUE_TYPES.get(residue.name, (residue.name,))
    if residue.name in ("CYS", "CYX") and residue.index in bound:
        types = ("CYX",)
    names = [("N" + t) if terminus == "N" else ("C" + t + "4") for t in types]
    return [n for n in names if n in forcefield.protonationStates]


def _candidateTermini(topology: app.Topology, forcefield: CpHForceField, ends: Dict[int, Tuple[str, ...]],
                      neighbors: Dict[int, List[app.Atom]], bound: Set[int]) -> List[Tuple[int, str]]:
    """Return every chain terminus that the force field can titrate.

    The termini are given as ``(residue index, "N" or "C")``, in the order of the topology. A C
    terminus must have its second oxygen. If a chain has only one residue, both of its termini are
    included."""
    found: List[Tuple[int, str]] = []
    for residue in topology.residues():
        for terminus in ends.get(residue.index, ()):
            if terminus == "C" and not _hasCarboxylate(residue, neighbors):
                continue
            if _terminalTemplates(forcefield, residue, terminus, bound):
                found.append((residue.index, terminus))
    return found


def _stateAtomNames(forcefield: CpHForceField, template: str) -> Set[str]:
    """Return the names of all atoms in the protonation states of a residue template."""
    return {atom.name for state in forcefield.protonationStates.get(template, ()) for atom in state.atoms}


def _heavyStateAtoms(forcefield: CpHForceField, template: str) -> Dict[str, str]:
    """Return the heavy atoms in the states of a residue template, as ``{name: element symbol}``.

    The element is taken from the residue template of the force field. If the template does not
    contain the atom, the first letter of its name decides whether it is a hydrogen."""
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
    Return the names of the atoms that a residue lacks for its protonation states.

    For a terminus, the states are those of ``template``. Otherwise they are those of the template
    that belongs to the name of the residue (:func:`_titratableNames`). The result is therefore the
    same before and after the residue is renamed. For a residue that does not titrate, the list is
    empty.
    """
    required = _stateAtomNames(forcefield, template or _titratableNames(forcefield).get(residue.name, ""))
    return sorted(required - {a.name for a in residue.atoms()})


def _buildTitrationSite(forcefield: CpHForceField, residue: app.Residue,
                        template: Optional[str] = None, currentState: int = 0) -> TitrationSite:
    """
    Create the :class:`~protonica.titration_data.TitrationSite` of a residue in a topology.

    The states of the site are those of the force field, with the indices that their atoms have in
    the topology. Each site has its own copies, so two sites of the same type do not share any
    states.

    Parameters
    ----------
    forcefield : CpHForceField
        The force field that contains the protonation states.
    residue : openmm.app.Residue
        The titratable residue. It must already have its titratable name.
    template : str, optional
        The residue template with the states of a terminus (``"NALA"``, ``"CALA4"``, ...). The site
        gets the name and the family of this template. By default, the name of the residue is used.
    currentState : int, default=0
        The index of the state in which the site starts.

    Raises
    ------
    ValueError
        If the force field has no protonation states under this name, or if a state contains an atom
        that the residue lacks.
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
                    f"Residue {_label(residue)} lacks the atom '{atom.name}', which is in the protonation states "
                    f"of '{name}'. Was the residue changed after its hydrogens were added?"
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
    Add, in place, the bonds that ``PDBFile`` does not create in a constant-pH structure.

    - A residue named AS4 or GL4 that has no bond between its own atoms gets the bonds of its
      residue template, by the names of its atoms. A PDB file from tleap contains such residues,
      because ``PDBFile`` only bonds the atoms of the residues that it knows. The N of the residue
      is also bonded to the C of the residue before it in the chain. This is done only if the two
      are within a bond length and neither of them is a chain end. To rule out a chain end, the N
      must have fewer than two hydrogens and the C fewer than two oxygens. The bond to the residue
      after it is created by ``PDBFile``, if it knows that residue.
    - The four dummy carboxyl protons of each C terminus are bonded to their oxygens. A structure
      that was written by Protonica needs this when it is read again, because ``PDBFile`` writes no
      CONECT records for a standard residue.

    Existing bonds are kept, so a structure that has all its bonds is not changed.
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
    Return a copy of a structure, with hydrogens inserted into some of its residues.

    ``additions`` is ``{residue index: [(name, name of the parent atom, position in nm)]}``. Each
    hydrogen is placed directly after its parent in the residue and is bonded to it.

    The copy keeps the ids of the chains, the residues and the atoms. It also keeps the insertion
    codes of the residues, the formal charges of the atoms, the types and orders of the bonds, and
    the box. An inserted hydrogen gets an id above the highest one in the structure. The default id
    of ``Topology.addAtom`` is the position of the atom in the topology, and a later atom already
    has this id. A PDB file that is written with ``keepIds`` would then contain two atoms with the
    same number.

    The function returns the new topology, its positions (plain ``Vec3`` in nm) and a list with one
    entry for each atom. The entry is False for an inserted hydrogen. For an atom of the given
    structure it is the entry in ``was``, or True if ``was`` is not given.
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
    Return the original index of each atom after a call of ``Modeller.addHydrogens``.

    The index refers to the topology ``before``. For a hydrogen that was added, the entry is
    ``None``.

    ``Modeller.addHydrogens`` keeps the residues and the order of their atoms, and it puts a new
    hydrogen after its parent. If a residue has a variant, the hydrogens that the variant does not
    have are removed. If the atoms of a residue are the same before and after, they are matched one
    by one. Otherwise they are matched by their names, so each name must occur only once in the
    residue. A hydrogen that is added never has a name that was removed. If its name already existed
    in the residue, the name occurs twice, and an error is raised.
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
                f"Residue {_label(old)} has the atom names {twice} more than once, so the added hydrogens cannot "
                "be distinguished from the existing atoms. Give each atom a unique name.")
        twice = sorted(n for n, k in Counter(a.name for a in new_atoms).items() if k > 1)
        if twice:
            raise ValueError(
                f"Residue {_label(old)} was given hydrogens with names that it already has ({twice}). There are "
                "two possible reasons. If the existing hydrogens have no bonds in the topology, add the bonds "
                "with CONECT records in the PDB file or with Topology.addBond. If a hydrogen with one of these "
                "names is bonded to a different atom than its name indicates, rename it.")
        by_name = {a.name: a.index for a in old_atoms}
        origins.extend(by_name.get(a.name) for a in new_atoms)
    return origins


def _carboxylProtonsToClear(topology: app.Topology, indices: Sequence[int], termini: Sequence[Tuple[int, str]],
                            neighbors: Dict[int, List[app.Atom]]
                            ) -> Tuple[List[app.Atom], List[app.Residue], List[app.Residue]]:
    """
    Find the carboxyl protons that must be removed before the hydrogens are added.

    The function returns three lists:

    - the protons to remove
    - the residues that have the dummies of a titratable C terminus although the terminus is not
      selected
    - the residues that are named AS4 or GL4 although their side chain is not selected

    The following protons are removed:

    - On a selected side-chain carboxylate (AS4, GL4), every proton on a carboxyl oxygen that is not
      one of the four dummies. This is the acid proton of a residue that is protonated in the input,
      such as HD2 of ASH. ``Modeller.addHydrogens`` also adds this proton to an aspartate at low pH.
      The dummies replace it.
    - On a selected C terminus without dummies, the protons on its carboxyl oxygens. A neutral C
      terminus can have such an acid proton (HXT), and no template matches a residue with it.
    - The dummies of a C terminus that is not selected. They occur in a structure that was written
      by Protonica. With them, the residue would match the template with four placements and not the
      normal template of the force field.
    - Every proton on the carboxyl oxygens of a side chain that has its titratable name but is not
      selected. This also occurs in a structure that was written by Protonica. With its dummies, the
      residue would be deprotonated at every pH.
    """
    residues = list(topology.residues())
    removals: List[app.Atom] = []

    def protonsOn(oxygens: Set[int], residue: app.Residue, keep: Sequence[str] = ()) -> List[app.Atom]:
        return [a for a in residue.atoms() if _isHydrogen(a) and a.name not in keep
                and any(p.index in oxygens for p in neighbors.get(a.index, ()))]

    side_chains = set(indices)
    untitrated = [r for r in residues if r.name in CARBOXYL_GEOMETRY and r.index not in side_chains]
    for residue in [residues[i] for i in indices] + untitrated:
        geometry = CARBOXYL_GEOMETRY.get(TITRATABLE_NAME_MAP.get(residue.name, ""))    # before or after the renaming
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
    Check the orientation of the carboxyl dummy protons and correct it if ``fix`` is set.

    The protons of AS4, GL4 and the C termini are checked. Each carboxyl oxygen has two dummy
    protons, which must have the cis/trans arrangement of Amber. In the reference structures from
    Amber/tleap, the ``C-C-O-H`` dihedral (see :data:`CARBOXYL_GEOMETRY`) of one proton is near
    ``0`` deg ("cis"), and that of the other is near ``180`` deg ("trans")::

        AS4:  OD1 -> (HD12 ~0deg, HD11 ~180deg),  OD2 -> (HD22 ~0deg, HD21 ~180deg)
        GL4:  OE1 -> (HE12 ~0deg, HE11 ~180deg),  OE2 -> (HE22 ~0deg, HE21 ~180deg)
        C terminus (CA-C-O-H):  O -> (HO2 ~0deg, HO1 ~180deg),  OXT -> (HXT2 ~0deg, HXT1 ~180deg)

    ``Modeller.addHydrogens`` places the two protons of an oxygen at random, so a proton can end up
    in the wrong orientation. The two protons can be exchanged, or both can have the same
    orientation. An exchange of the two positions would not correct the second case. Each proton is
    therefore checked separately. If its orientation is wrong, it is rotated by 180 deg about the
    C-O bond. This corrects the dihedral and keeps the O-H bond length and the C-O-H angle, because
    the oxygen lies on the axis. Both orientations have the same energy in the dummy-proton model.
    The rotation therefore only reproduces the placement of Amber and does not change the energy.

    The correction is made before the hydrogens are relaxed. The relaxation is a local minimization,
    so it keeps the corrected arrangement.

    Parameters
    ----------
    topology : openmm.app.Topology
    positions : list of openmm.Vec3
        The positions as plain numbers in nanometers. With ``fix``, the new positions of the rotated
        protons are written into this list.
    fix : bool
        Whether to rotate the protons that have the wrong orientation.
    threshold_deg : float
        A proton is "trans" if the absolute value of its dihedral is larger than this, and "cis"
        otherwise.

    Returns
    -------
    dict
        One report for each residue index. If atoms of the carboxyl group are missing, the report is
        ``{'name', 'missing'}``. Otherwise it is ``{'name', 'angles_deg', 'orientation', 'target',
        'incorrect', 'reoriented'}``, where ``reoriented`` lists the protons that were rotated.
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
            """Return the C-C-O-H dihedral of one O-H group in degrees, wrapped to [-180, 180)."""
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
    Return the names that the atoms of a residue get from the residue template that matches it.

    ``matches`` contains the atom of the template for each atom of the residue. This is only one of
    several possible assignments if some atoms are equivalent, such as HB2 and HB3, or O and OXT. If
    the atoms were named by it directly, equivalent atoms could exchange their names. This happens
    if the residue has these atoms in a different order than the template, for example because a
    hydrogen was added in front of an existing one.

    An atom therefore keeps its name if the template has this name. The other atoms get the names
    that are left. For example, an N-terminal proton that was read as H becomes H1. This assignment
    is used only if it also fits the template. The elements must be the same, and so must the bonds
    between the names and the bonds to other residues. It does not fit if the residue uses the names
    of the template for other atoms. In this case all atoms are named by ``matches``.

    An atom that needs a new name gets the one from ``matches`` if it is still free. Otherwise it
    gets the first free name that has the same element in the template and is bonded there to the
    names of its neighbors. A hydrogen on CB, for example, gets a name that the template has on CB.
    If there is no such name, the atom gets the first free name of its element, or else the first
    free name.

    ``bonded`` contains the indices of the bonded atoms for each atom of the topology.
    """
    atoms = list(residue.atoms())
    by_match = [template.atoms[k].name for k in matches]
    own = Counter(a.name for a in atoms)
    names: List[Optional[str]] = [a.name if a.name in by_match and own[a.name] == 1 else None for a in atoms]
    left = [name for name in by_match if name not in names]          # in the order of the residue's atoms
    for k, name in enumerate(by_match):                               # first the name from the match, if it is free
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
    Rename the atoms of the selected termini, and find their templates and missing dummy protons.

    The atoms get the names of the template that OpenMM assigns to the residue, in place. The
    function returns two dictionaries. The first is ``{residue index: titratable template}``. The
    second contains the dummy carboxyl protons that must be added to the C termini without them, as
    ``{residue index: [(name, oxygen, position in nm)]}``. These are the dummies of the template
    with four placements. On each oxygen, the first one is trans and the second one is cis.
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
                f"Residue {_label(residue)}: no residue template of the force field matches it as a chain terminus"
                + ("." if hydrogensAdded else ", and its hydrogens were not added."))
        if template.name in forcefield.protonationStates:
            site_template = template.name           # NX, or a C terminus that already has its dummies
        else:
            site_template = template.name + "4"     # CX, which gets the template with four placements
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
                    # The position is rounded to 1e-6 nm. In a flat structure, a rounding error can
                    # put a coordinate slightly below zero (z = -1e-17). In single precision the
                    # proton would then be on the edge of the box, where the CPU platform of OpenMM
                    # misses some of its neighbors.
                    xyz = np.round(xyz, 6) + 0.0
                    additions.setdefault(index, []).append((name, oxygen, xyz))
    return templates, additions


#: A hydrogen counts as strained if the force on it is larger than this, in kJ/mol/nm. Such a force
#: stretches the bond of a thiol by 0.01 A. The force is below 1 after a minimization that
#: converged. After minimizations that gave up, forces from 250 to 13,000 were found.
_STRAINED = 200.0
#: The maximum number of minimizations. If all of them give up, the hydrogen stays strained and a
#: warning is given.
_MINIMIZATIONS = 5


class _Iterations(MinimizationReporter):
    """Counts the iterations of a minimization."""

    def __init__(self):
        super().__init__()
        self.made = 0

    def report(self, iteration, x, grad, args):
        self.made += 1
        return False                                       # True would stop the minimization


def _relaxHydrogens(topology: app.Topology, positions: List[Vec3], forcefield: CpHForceField,
                    mobile: Sequence[int], platform: Optional[Platform] = None,
                    tolerance: float = 0.1, max_iterations: int = 200,
                    residueTemplates: Optional[Dict[app.Residue, str]] = None) -> Optional[str]:
    """
    Minimize the energy of the atoms ``mobile`` while all other atoms are fixed.

    The new positions are written into ``positions`` (plain ``Vec3`` in nm). The other entries of
    this list do not change. If a hydrogen stays strained, the function returns the text of a
    warning. Otherwise it returns ``None``.

    ``Modeller.addHydrogens`` places the hydrogens at random positions and then makes only a short
    minimization. This sometimes leaves a slightly strained bond at a proton that can rotate freely,
    such as that of a thiol (S-H) or a phenol (O-H). This function creates the constant-pH System,
    fixes every atom that is not in ``mobile`` by setting its mass to zero, and minimizes the energy
    of the others with the force field.

    The force field must describe the whole structure, because ``createSystem`` is called for it.
    ``residueTemplates`` is needed for residues that match more than one template. The minimization
    runs on ``platform``. The default is the Reference platform, so that a loop over many structures
    does not use the GPU.

    The water is flexible, as in ``Modeller.addHydrogens``. A rigid water is held by constraints,
    and a constraint does not work with a fixed atom. With rigid water, the relaxation would stop if
    hydrogens were added to a water whose oxygen was already in the structure. If the structure
    contained complete water molecules, the minimizer would not move any atom at all.
    """
    chosen = set(mobile)
    system = forcefield.createSystem(topology, rigidWater=False, residueTemplates=residueTemplates or {})
    for index in range(system.getNumParticles()):
        if index not in chosen:
            system.setParticleMass(index, 0.0)  # fix everything else
    # The time step (0.001 ps = 1 fs) has no effect, because the energy is only minimized and
    # nothing is integrated.
    integrator = VerletIntegrator(0.001)
    context = Context(system, integrator, platform if platform is not None else Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    # A minimization can give up before it converges, and OpenMM does not report this. It happens if
    # a hydrogen starts near the top of a barrier between two minima, where almost no force acts on
    # it. The line search of OpenMM then looks for a point where the energy is as flat as at the
    # start. It steps past the minimum again and again, with steps that are half or twice as long as
    # the last one. After 40 of these steps it stops and leaves the hydrogen at a strained position
    # (issue 5119 of OpenMM describes the same problem). The forces show that this has happened, and
    # the next minimization gets further from there. A minimization that has used all its iterations
    # has not given up and is not repeated.
    moved = sorted(chosen)
    largest, worst, relaxed, gaveUp = math.inf, moved[0], None, True
    for made in range(1, _MINIMIZATIONS + 1):
        iterations = _Iterations()
        try:
            LocalEnergyMinimizer.minimize(context, tolerance, max_iterations, iterations)
            state = context.getState(getPositions=True, getForces=True)
        except OpenMMException:                            # the values are not finite, because two atoms are too close
            if relaxed is None:
                raise
            break
        forces = np.linalg.norm(
            state.getForces(asNumpy=True).value_in_unit(kilojoule_per_mole / nanometer)[moved], axis=1)
        forces[~np.isfinite(forces)] = math.inf
        if relaxed is None or forces.max() < largest:      # keep the best result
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
    return (f"The added hydrogens are still under strain after {made} minimizations. The force on {atom.name} of "
            f"{_label(atom.residue)} is {largest:.4g} kJ/mol/nm. If another atom is too close to it, correct the "
            "structure. Otherwise minimize the energy of the simulation before you run it (minimizeEnergy()).")


#: The plain name of each residue that has another name when it titrates.
_PLAIN_NAMES: Dict[str, str] = {"AS4": "ASP", "GL4": "GLU", HISTIDINE_CPH_NAME: "HIS"}


def _plainChainEnds(topology: app.Topology, positions: List[Vec3]
                    ) -> Tuple[app.Topology, List[Vec3], Dict[int, str]]:
    """
    Give the residues AS4, GL4 and HIP at chain ends their plain names (ASP, GLU, HIS).

    ASP and GLU also lose the hydrogens on their side-chain carboxyl oxygens. A histidine keeps the
    ring protons that it has. The function returns the topology, the positions and a dictionary of
    the renamed residues, ``{residue index: label for messages, with the old name}``.

    The side chain of a residue at a chain end does not titrate, and the residue cannot be prepared
    under its titratable name. No template of a terminal residue contains the dummy protons of a
    side chain. OpenMM has no hydrogen definitions for the name HIP, so the hydrogens of the
    terminus would not be added.

    The order of the residues does not change, so an index is valid in both structures. The residues
    are renamed in the topology that was given. If atoms are removed, the returned topology is a new
    one.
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
        if topology.getNumResidues() != count:          # a residue that consisted only of protons
            raise ValueError("Removing the carboxyl protons left a residue at a chain end without atoms.")
    return topology, positions, renamed


def _formsWithoutTemplate(topology: app.Topology, positions: Sequence[Vec3], forcefield: CpHForceField,
                          pH: float) -> List[app.Residue]:
    """
    Return the residues at chain ends for which the form at this pH has no residue template.

    ``Modeller.addHydrogens`` chooses the form of a residue by the pH. If the force field has no
    template for this form at a chain end, the method stops with "No template found". With the force
    fields of Amber, this happens for an aspartate and a glutamate up to pH 4.4, for a cysteine
    above pH 8.5 and for a lysine above pH 10.

    A residue that already has the hydrogen keeps it at every pH and is not included. A cysteine
    whose sulfur is bonded to another residue is not included either, because it has only one form.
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
    #: The residue in the current topology of the modeller.
    residue: app.Residue
    #: The name of the residue after the preparation.
    name: str
    #: The residue template with the states of the site. It is only set for a terminus. A side chain
    #: takes its states from the template with the name of the residue.
    template: Optional[str]
    #: The names of the atoms of the residue after the preparation.
    atoms: frozenset
    #: The index of the protonation state in which the site starts.
    state: int = 0


def _key(residue: app.Residue) -> Tuple[Any, Any, Any]:
    """Return the chain id, the residue id and the insertion code of a residue.

    Every method of ``Modeller`` copies these three values into the topology that it creates."""
    return residue.chain.id, residue.id, residue.insertionCode


def _inPlace(residues: Sequence[app.Residue], residue: app.Residue) -> bool:
    """Return whether ``residue`` belongs to the topology that has the residues ``residues``.

    ``residues`` must be in the order of the topology. A residue of this topology is then at the
    position that its index gives."""
    return 0 <= residue.index < len(residues) and residues[residue.index] is residue


def _checkedSelection(topology: app.Topology, positions: Sequence[Vec3], forcefield: CpHForceField,
                      indices: Sequence[int], termini: Sequence[Tuple[int, str]]
                      ) -> Tuple[List[int], List[Tuple[int, str]]]:
    """
    Check the selection for :func:`_prepared` and return it as two lists.

    An error that gives the reason is raised in these cases:

    - An index is not valid, or it occurs twice.
    - A residue does not titrate. This includes a residue without states in the force field, a
      cysteine whose sulfur is bonded to another residue, and a residue at a chain end.
    - The force field does not titrate a terminus, or the terminus occurs twice.
    - One residue would have two sites.
    """
    residues = list(topology.residues())
    count = len(residues)
    indices = list(indices)

    # (a) The indices must be integers in the valid range. An index that is too large would
    # otherwise raise an IndexError that explains nothing. A negative index would select the wrong
    # residue, because Python counts it from the end.
    bad = [i for i in indices
           if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or i < 0 or i >= count]
    if bad:
        raise ValueError(
            f"Residue indices out of range for a topology with {count} residues: {bad}. "
            f"Indices must be integers in [0, {count - 1}].")
    indices = [int(i) for i in indices]
    # (b) Each index must occur only once. A duplicate would create two sites for one residue.
    duplicates = sorted({i for i in indices if indices.count(i) > 1})
    if duplicates:
        raise ValueError(f"The residue indices {duplicates} were requested more than once.")

    # (c) The residues must be titratable.
    graph = _bondGraph(topology)
    ends = _chainEnds(topology, positions, graph)
    bound = _boundCysteines(topology)
    names = _titratableNames(forcefield)
    unknown = [(i, residues[i].name) for i in indices if residues[i].name not in names]
    if unknown:
        raise ValueError(
            f"Cannot titrate the residues {unknown}. The titratable side chains are those of {sorted(names)}.")
    at_ends = [(i, residues[i].name) for i in indices if i in ends]
    if at_ends:
        raise ValueError(
            f"Cannot titrate the side chains of the chain-terminal residues {at_ends}. There are no side-chain "
            "states for a residue at a chain end yet. Titrate its terminus instead (termini=).")
    locked = [(i, residues[i].name) for i in indices
              if names[residues[i].name] == "CYS" and i in bound]
    if locked:
        raise ValueError(f"Cannot titrate the cysteines {locked}, because their sulfur is bonded to another "
                         "residue (a disulfide bond or a ligand).")
    stateless = sorted({names[residues[i].name] for i in indices} - set(forcefield.protonationStates))
    if stateless:
        raise ValueError(
            f"The force field has no protonation states for {stateless}, which are the residue templates for the "
            f"titration of {[(i, residues[i].name) for i in indices if names[residues[i].name] in stateless]}. Is "
            "it a constant-pH force field, such as CpHForceField('ff19SB-constph.xml', ...)?")

    # (d) The termini must be titratable. Each of them must occur only once, and a residue can have
    # only one site.
    termini = [tuple(t) for t in termini]
    available = _candidateTermini(topology, forcefield, ends, graph[0], bound)
    unknown = [t for t in termini if t not in available]
    if unknown:
        no_oxt = [t for t in unknown if len(t) == 2 and t[1] == "C" and isinstance(t[0], (int, np.integer))
                  and 0 <= t[0] < count and "C" in ends.get(t[0], ())
                  and not _hasCarboxylate(residues[t[0]], graph[0])]
        raise ValueError(
            f"Cannot titrate the termini {unknown}, because they are not chain ends for which the force field has "
            "protonation states" + (f" ({no_oxt} lack OXT, the second oxygen of the C terminus)" if no_oxt else "")
            + f". The titratable termini are {available}, as (residue index, terminus).")
    termini = [(int(i), terminus) for i, terminus in termini]
    repeated = sorted({t for t in termini if termini.count(t) > 1})
    if repeated:
        raise ValueError(f"The termini {repeated} were requested more than once.")
    # The side chain of a terminal residue was already refused above. Two sites on one residue are
    # therefore only possible in a chain with a single residue.
    crowded = sorted({i for i, _ in termini if [j for j, _ in termini].count(i) > 1})
    if crowded:
        raise ValueError(
            f"Both termini of the residues {crowded} would titrate, but a residue can only have one titration "
            "site.")
    return indices, termini


def _checkedAtoms(topology: app.Topology, forcefield: CpHForceField, indices: Sequence[int],
                  termini: Sequence[Tuple[int, str]]) -> None:
    """
    Check that the selected residues can be completed, before any hydrogens are added.

    A residue is refused if it contains an atom name twice, if the topology has no bonds between its
    atoms, or if it lacks a heavy atom of its protonation states. A missing hydrogen can be added,
    but a missing heavy atom cannot. Without this check, OpenMM would stop first with "No template
    found".

    The heavy atoms of a terminus are compared by name with the first template that the residue can
    have, because all its templates have the same heavy atoms. If names are missing, the terminus is
    refused only if the number of its heavy atoms is also different. The second carboxyl oxygen can
    have a name other than OXT, and it gets its name from the template when the residue is matched.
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
                f"Residue {_label(residue)} has the atom names {twice} more than once, but a titration site finds "
                "its atoms by their names.")
        if len(atoms) > 1 and index not in internal:
            raise ValueError(
                f"Residue {_label(residue)} has no bonds between its atoms, so it is not possible to find out "
                "which hydrogens are missing. PDBFile only adds the bonds of residues whose names it knows, and "
                "those of CONECT records. Give the residue a known name, add CONECT records to the file, or add "
                "the bonds to the topology (Topology.addBond).")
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
            f"Residue {_label(residue)} lacks heavy atoms of its protonation states: {missing}. Only hydrogens "
            "can be added, so provide a complete structure for this residue.")


def _prepared(topology: app.Topology, positions: List[Vec3], forcefield: CpHForceField,
              indices: Sequence[int], termini: Sequence[Tuple[int, str]], *,
              platform: Optional[Platform] = None, addHydrogens: bool = True, fixOrientation: bool = True,
              relax: bool = True, variants: Optional[Sequence[Optional[str]]] = None,
              residueTemplates: Optional[Dict[int, str]] = None, pH: float = 7.0
              ) -> Tuple[app.Topology, List[Vec3], List[_Prepared]]:
    """
    Make the selected residues and termini of a structure titratable.

    ``topology`` and ``positions`` (plain ``Vec3`` in nm) are a working copy, which this function
    may change. It returns the new topology, its positions and one :class:`_Prepared` for each
    selected residue, in the order of the residues. The steps are described in
    :meth:`CpHModeller.addTitratableHydrogens`. The function has no reference to the structure of
    the caller, so an error leaves that structure as it was.

    ``variants`` contains one entry for each residue, as in ``Modeller.addHydrogens``. The entry is
    the variant of a residue whose side chain is not selected, or ``None``. ``residueTemplates`` is
    ``{residue index: template name}`` for residues that are not selected. Both must have been
    checked before (:meth:`CpHModeller._given`). ``Modeller.addHydrogens`` uses ``pH`` to choose the
    form of a residue without a variant. This does not affect the selected side chains, because each
    of them has a variant or only one form.
    """
    indices, termini = _checkedSelection(topology, positions, forcefield, indices, termini)
    _checkedAtoms(topology, forcefield, indices, termini)
    residues, names = list(topology.residues()), _titratableNames(forcefield)
    count = len(residues)

    # 1) Remove the protons that the dummies replace. Also remove the dummies of the C termini and
    #    the side chains that are not selected. These side chains get their plain names.
    removals, unselected, untitrated = _carboxylProtonsToClear(topology, indices, termini, _bondGraph(topology)[0])
    if untitrated:
        _warn(
            f"The residues {[_label(r) for r in untitrated]} have the name of a titratable residue, but they are "
            "not selected. They are prepared as "
            f"{' and '.join(sorted({_PLAIN_NAMES[r.name] for r in untitrated}))}, without their dummy protons and "
            "with the hydrogens for the given pH.")
        for residue in untitrated:
            residue.name = _PLAIN_NAMES[residue.name]
    if unselected:
        _warn(
            f"The residues {[_label(r) for r in unselected]} have the dummy protons of a titratable C terminus, "
            "but their termini are not selected. The dummy protons are removed, so that the residues match the "
            "normal C-terminal templates of the force field.")
    scratch = app.Modeller(topology, positions * nanometer)
    if removals:
        scratch.delete(removals)
        topology, positions = scratch.topology, _inNanometers(scratch.positions)
        residues = list(topology.residues())
        if len(residues) != count:                      # a residue that consisted only of protons, which cannot titrate
            raise ValueError("Removing the carboxyl protons left a residue without atoms.")

    # 2) A selected side chain must not contain a hydrogen that is not in its states. If the residue
    #    has a variant, OpenMM removes every hydrogen whose name the variant does not have. It adds
    #    no other hydrogen in its place, because it counts the hydrogens on an atom and ignores
    #    their names. No template then matches the residue. Without a variant, such a hydrogen
    #    stays, and a hydrogen with the right name is missing.
    for i in indices:
        named = _stateAtomNames(forcefield, names[residues[i].name])
        strangers = sorted(a.name for a in residues[i].atoms() if _isHydrogen(a) and a.name not in named)
        if strangers:
            raise ValueError(
                f"Residue {_label(residues[i])} has hydrogens that are not in its protonation states: "
                f"{strangers}. The hydrogens of its states are {sorted(n for n in named if n.startswith('H'))}. "
                "Rename the hydrogens, or remove them from the structure so that they are added again.")

    # 3) Give the selected residues their titratable names (_titratableNames) and choose their
    #    variants. A residue that already has this name is not changed.
    #
    #    Histidine is an exception (see HISTIDINE_CPH_NAME), because addHydrogens has no definition
    #    for the name "HIP". A titratable histidine is called "HIS" here, and its variant is set to
    #    "HIP". It is renamed to "HIP" when its ring protons are present. In this way, a histidine
    #    that is neutral or has no hydrogens, for example from an X-ray structure, also gets its
    #    second ring proton.
    variants: List[Optional[str]] = list(variants) if variants is not None else [None] * count
    histidines: List[int] = []
    for i in indices:
        name = names[residues[i].name]
        variants[i] = _FORCED_VARIANTS.get(name)
        if name == HISTIDINE_CPH_NAME:
            residues[i].name = "HIS"                    # the name in the hydrogen definitions
            histidines.append(i)
        else:
            residues[i].name = name

    # 4) Add the hydrogens. Modeller.addHydrogens creates a new topology. The existing atoms are
    #    found in it and get their original positions back. The method keeps them fixed, but a
    #    platform that works in single precision returns rounded positions.
    was = [True] * len(positions)
    given = residueTemplates or {}
    if addHydrogens:
        before = topology
        _defineHydrogens(forcefield, {residue.name for residue in residues} & (set(names) - set(TITRATABLE_NAME_MAP)))
        named = {"residueTemplates": {residues[i]: name for i, name in given.items()}} if given else {}
        used = scratch.addHydrogens(forcefield, pH=pH, variants=variants, platform=platform, **named)
        # If Modeller.addHydrogens has no hydrogen definitions for a residue, it skips the residue
        # and its variant without a message. It then returns no variant for this residue.
        unused = [i for i, variant in enumerate(variants) if variant is not None and used[i] is None]
        if unused:
            raise ValueError(
                "variants= gives a variant for "
                + ", ".join(f"the residue {_label(residues[i])} ({variants[i]!r})" for i in unused)
                + ", but Modeller.addHydrogens has no hydrogen definitions for "
                + ("this name" if len({residues[i].name for i in unused}) == 1 else "these names")
                + ". It would neither add nor remove a hydrogen, so the residue would not change. A variant "
                'belongs to the standard name of its residue: "HID", "HIE" and "HIP" to HIS, "ASH" to ASP, "GLH" '
                'to GLU, "LYN" to LYS and "CYX" to CYS. Give the residue this name first, or use None to keep it '
                "as it is.")
        topology = scratch.topology
        origins = _origins(before, topology)
        placed = _inNanometers(scratch.positions)
        was = [origin is not None for origin in origins]
        positions = [positions[origin] if origin is not None else placed[k] for k, origin in enumerate(origins)]
        residues = list(topology.residues())

    # 5) Give the histidines their constant-pH name, because their ring protons are present now.
    for i in histidines:
        residues[i].name = HISTIDINE_CPH_NAME

    # 6) Give the atoms of the termini the names in their template, and add the four dummy carboxyl
    #    protons to each C terminus. This creates another topology, so the residues are addressed by
    #    index.
    templates, additions = _nameTermini(topology, positions, forcefield, termini, addHydrogens)
    if additions:
        topology, positions, was = _rebuilt(topology, positions, additions, was)
        residues = list(topology.residues())

    # 7) Rotate the carboxyl dummies into the cis/trans convention of Amber.
    if fixOrientation:
        _orientCarboxylProtons(topology, positions, fix=True)

    # 8) Check that each selected residue now has every atom of its protonation states.
    for i in list(indices) + [i for i, _ in termini]:
        missing = _missingStateAtoms(forcefield, residues[i], templates.get(i))
        if missing:
            raise ValueError(
                f"Residue {_label(residues[i])} lacks atoms of its protonation states: {missing}."
                + (" Modeller.addHydrogens did not add them. Check the hydrogen definitions for the residue "
                   "(Modeller.loadHydrogenDefinitions)." if addHydrogens else
                   " Its hydrogens were not added."))

    # 9) Relax the added atoms while all other atoms are fixed. The random placement can leave
    #    strained bonds, and the relaxation removes this strain. The existing atoms do not move.
    if addHydrogens and relax:
        added = [k for k, there in enumerate(was) if not there]
        if added:
            try:
                strained = _relaxHydrogens(topology, positions, forcefield, added, platform=platform,
                                           residueTemplates={residues[i]: name for i, name in given.items()})
            except Exception as exc:  # pragma: no cover - depends on force-field coverage
                _warn(f"The added hydrogens were not relaxed ({type(exc).__name__}: {exc}). They keep the "
                      "positions from Modeller.")
            else:
                if strained:
                    _warn(strained)

    # 10) Collect the prepared residues, in the order of the residues.
    selected = {i: None for i in indices}
    selected.update(templates)
    entries = [_Prepared(residue, residue.name, selected[residue.index], frozenset(a.name for a in residue.atoms()))
               for residue in residues if residue.index in selected]
    return topology, positions, entries


class CpHModeller(app.Modeller):
    """
    An OpenMM ``Modeller`` that prepares a structure for constant-pH molecular dynamics.

    It is used in the same way as ``Modeller`` and has two more methods.
    :meth:`addTitratableHydrogens` makes the selected residues and chain termini titratable.
    :meth:`getTitrationSites` returns their titration sites for the current structure::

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

    Get the sites after the last change to the structure. A site contains the indices of its atoms,
    and these indices change if solvent, hydrogens or a membrane are added or if atoms are deleted.
    The modeller keeps track of the prepared residues in all its methods (``add``, ``delete``,
    ``deleteWater``, ``convertWater``, ``addSolvent``, ``addHydrogens``, ``addExtraParticles``,
    ``addMembrane``). :meth:`getTitrationSites` creates the sites again at each call.

    The modeller identifies a prepared residue by its ``Residue`` object and not by its number. The
    id and the insertion code of the residue and the id of its chain can therefore be changed in
    place afterwards. If the user assigns another topology to ``modeller.topology``, the modeller
    cannot find the residues in it. It then no longer knows what it prepared, and
    :meth:`getTitrationSites` raises an error that explains this.

    A site describes its residue as it was prepared. If a prepared residue gets more atoms
    afterwards, a System treats it as another residue, and :meth:`getTitrationSites` refuses it.
    This happens if the neighbor of the residue is deleted and the residue then gets the hydrogens
    of a chain end. It also happens if a histidine whose terminus titrates gets its second ring
    proton.

    Parameters
    ----------
    topology : openmm.app.Topology
        The topology of the structure. Bonds that ``PDBFile`` does not create in a constant-pH
        structure are added to this topology in place. A residue named AS4 or GL4 that has no bonds
        at all, as in a PDB file from tleap, gets its bonds and the peptide bond to the residue
        before it. In a structure that was written by Protonica, the dummy carboxyl protons of a C
        terminus are bonded to their oxygens. A structure that has all its bonds is not changed.
    positions : list
        The positions of the atoms.

    Notes
    -----
    Importing this module loads the hydrogen definitions of AS4 and GL4 into ``Modeller``
    (``data/carboxylprotons.xml``), so that ``Modeller.addHydrogens`` knows their dummy protons.
    """

    def __init__(self, topology: app.Topology, positions) -> None:
        self._inside = 0                                 # number of the modeller's own methods that are running
        self._kept: Optional[List[app.Residue]] = None   # during delete(), the residues that it keeps, in order
        self._entries: Optional[List[_Prepared]] = None  # the prepared residues, None before the preparation
        self._forgotten: Optional[str] = None            # why the prepared residues are no longer known
        self._called = False                             # whether addTitratableHydrogens() has succeeded
        self._forcefield: Optional[CpHForceField] = None
        super().__init__(topology, positions)
        _restoreBonds(self.topology, self.positions)

    # ------------------------------------------------------------------ the topology
    @property
    def topology(self) -> app.Topology:
        """
        The topology of the structure.

        The methods of the modeller assign a new topology here and find the prepared residues in it.
        The user can also assign a topology. If this is done after :meth:`addTitratableHydrogens`,
        the modeller no longer knows what it prepared, because it cannot recognize the prepared
        residues in another topology.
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
        Find the prepared residues in a new topology that one of the modeller's own methods assigns.

        If they cannot be found, they are forgotten. :meth:`delete` stores the residues that it
        keeps in ``_kept``. They correspond one to one to the residues of the new topology. Every
        other method keeps the existing residues at their positions and adds new ones after them. A
        prepared residue must then be at the same position in the new topology, with the same chain
        id, residue id, insertion code and name. If several residues share these ids, it must also
        have the same place among them.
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
                if residue is None:                      # deleted, so it no longer has a site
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
            return self._forget("a titratable residue was not at its place in the topology that one of the "
                                "modeller's methods created")
        self._entries = [entry._replace(residue=found[entry.residue]) for entry in self._entries]

    def _forget(self, reason: str) -> None:
        self._entries = None
        self._forgotten = reason

    def _refuseIfCalled(self) -> None:
        if self._forgotten is not None:
            raise RuntimeError(
                f"This modeller no longer knows which residues are titratable, because {self._forgotten}. Prepare "
                "the structure again in a new one, CpHModeller(modeller.topology, modeller.positions).")
        if self._called:
            raise RuntimeError(
                "addTitratableHydrogens() was already called on this modeller. One call must select everything "
                "that titrates, because a second call would remove the dummy protons from the C termini that it "
                "does not select. For another selection, start again from the structure.")

    # ------------------------------------------------------------------ making it titratable
    def addTitratableHydrogens(self, forcefield: CpHForceField, residues=None, termini=False,
                               pH: Optional[float] = 7.0, platform: Optional[Platform] = None, variants=None,
                               residueTemplates=None) -> None:
        """
        Make residues and chain termini titratable and add the hydrogens of the whole structure.

        The selected residues get their titratable names. ASP becomes AS4, GLU becomes GL4, and
        every histidine becomes HIP. They also get all protons of their protonation states. An
        aspartate gets its four dummy carboxyl protons, a histidine gets both ring protons, and a C
        terminus gets two dummies on each carboxyl oxygen. Every other residue gets the hydrogens
        that ``Modeller.addHydrogens`` adds at ``pH``. Afterwards, :meth:`getTitrationSites` returns
        the titration sites.

        This method can be called only once for each modeller. A call that raises an error does not
        change the modeller, and it can be repeated.

        Parameters
        ----------
        forcefield : CpHForceField
            The constant-pH force field. It must describe the whole structure at the time of the
            call, because ``Modeller.addHydrogens`` creates a System of it. If the structure
            contains a ligand or a solvent whose XML file is not loaded, the call stops with the
            OpenMM error "No template found".
        residues : list, optional
            The side chains to titrate.

            - ``None`` (the default) selects every residue for which the force field has protonation
              states. This includes residues that only this force field knows, such as a residue
              that the user has defined. Nucleotides are left out. ``amber10-constph.xml`` has
              states for them, but Protonica does not have their pKa values. They titrate only if
              they are given by name (``"DG"``).
            - A list selects residues by name or by ``Residue`` objects of ``modeller.topology``. A
              name (``"ASP"``, ``"GLU"``, ``"HIS"``, ``"CYS"``, ``"TYR"``, ``"LYS"``) selects every
              residue of this kind, whatever its name in the topology is. ``"ASP"`` includes AS4 and
              ASH, and ``"GLU"`` includes GL4 and GLH. ``"HIS"`` includes HID, HIE, HIP, HSD, HSE
              and HSP. ``"LYS"`` includes LYN, and ``"CYS"`` includes CYM. Each of these other names
              can also be given and selects the same residues. For example, ``"HID"`` selects every
              histidine, like ``"HIS"``, and not only those that are called HID in the file. A
              residue that the user has defined is selected by the name of its template. A
              ``Residue`` object selects only this one residue.
            - An empty list selects no side chain.

            The side chain of a residue at a chain end cannot titrate, because Protonica has no
            states for it. The terminus of such a residue can titrate (see ``termini``). A cysteine
            cannot titrate if its sulfur is bonded to another residue, in a disulfide bond or to a
            ligand. With ``None`` or a name, these residues are left out with a warning. If one of
            them is given as an object, an error is raised. A warning is also given if nothing in
            the structure is selected, and it explains why.
        termini : bool or list, default=False
            The chain termini to titrate. ``False`` selects none, and ``True`` selects every
            terminus that the force field can titrate. ``ff19SB-constph.xml`` has states for
            termini, but ``amber10-constph.xml`` does not. A list of ``(residue, "N" or "C")`` pairs
            selects single termini, with ``Residue`` objects of ``modeller.topology``. A C terminus
            must have its second carboxyl oxygen (OXT). A residue can have only one site, so the two
            termini of a chain with a single residue cannot both titrate. ``True`` leaves them out
            with a warning. It also gives a warning if no terminus can titrate.
        pH : float or None, default=7.0
            The pH for which the structure is prepared. The residues that do not titrate get the
            hydrogens that ``Modeller.addHydrogens`` adds at this pH. Each titration site starts in
            the protonation state that its model pKa favors at this pH
            (``protonica/data/pKa.json``). At pH 7, aspartate and glutamate start deprotonated, and
            lysine, cysteine and tyrosine start protonated. Histidine starts as HIE. The structure
            contains the protons of all states of a site, whatever the pH is. This argument only
            decides where a run starts. The pH of the run itself is the argument ``pH=`` of
            :class:`~protonica.cphsimulation.CpHSimulation`.

            With ``None``, no pKa is used. The residues that do not titrate get the hydrogens of pH
            7, and each site starts in the first state that the force field lists for it. In the
            bundled force fields this is the state at pH 7, except for histidine, which starts
            doubly protonated. A force field that the user has written needs ``None`` if its sites
            have no model pKa.
        platform : openmm.Platform, optional
            The platform on which the hydrogens are placed. It is used for two Contexts, one in
            ``Modeller.addHydrogens`` and one for the relaxation of the added hydrogens. By default,
            the first one uses the fastest platform that is available, and the second one uses the
            Reference platform. Give a CPU platform if many structures are prepared in a loop,
            because thousands of short-lived GPU contexts can exhaust the driver on some systems.

            The relaxation calculates the interactions of all pairs of atoms, without a cutoff. On
            the Reference platform this takes a few seconds for two thousand atoms, and four times
            as long for twice as many. It is therefore better to prepare a structure before it is
            solvated. For a large structure, give a faster platform.

            ``Modeller.addHydrogens`` puts each hydrogen at a random position next to its atom
            before it minimizes the energy. It uses Python's ``random`` module, so two calls give
            different positions. To get the same positions, call ``random.seed(n)`` before each of
            them and use the Reference platform for both. The CPU platform uses several threads, and
            its results agree only to a few digits.
        variants : list, optional
            The forms of the residues that do not titrate, in the format of
            ``Modeller.addHydrogens``. The list has one entry for each residue of
            ``modeller.topology``. An entry is the name of a variant (``"HID"``, ``"HIE"``,
            ``"HIP"``, ``"ASP"``, ``"ASH"``, ``"GLU"``, ``"GLH"``, ``"LYS"``, ``"LYN"``, ``"CYS"``,
            ``"CYX"``), or ``None`` if the pH is to decide. A residue whose side chain is selected
            gets all its protons. Its entry must be ``None`` or the variant with all protons
            (``"HIP"``, ``"LYS"``, ``"CYS"``). For a residue whose terminus is selected, the entry
            sets the form of the side chain, and with it the residue template of the site. An
            N-terminal histidine, for example, titrates as ``"NHID"``, ``"NHIE"`` or ``"NHIP"``.
        residueTemplates : dict, optional
            The templates for residues that match more than one template of the force field, as
            ``{residue: name of a residue template}``. The format is the same as in
            ``Modeller.addHydrogens`` and ``ForceField.createSystem``, with ``Residue`` objects of
            ``modeller.topology``. A residue that is made titratable must not be included, because
            the modeller chooses its template. The residues must come from the topology before this
            call. The call creates a new topology, so for ``addSolvent`` or ``createSystem``
            afterwards they must be taken from ``modeller.topology`` again.

        Raises
        ------
        TypeError
            If ``forcefield`` is not a :class:`~protonica.cphforcefield.CpHForceField`, or if
            ``residues``, ``termini``, ``pH``, ``variants`` or ``residueTemplates`` does not have a
            form that is described above. A single name or residue must be given in a list. The
            index of a residue is not accepted in place of the residue.
        ValueError
            If one of the following applies:

            - A name in ``residues`` is not the name of a titratable residue, or the force field has
              no states for it.
            - A ``Residue`` object does not belong to the topology of this modeller, does not
              titrate, is at a chain end, or has its sulfur bonded to another residue.
            - The force field does not titrate one of the termini.
            - A selected residue lacks a heavy atom of its states, contains a hydrogen that its
              states do not have, contains an atom name twice, or has no bonds.
            - An aspartate or glutamate that does not titrate would be protonated, and the force
              field gives this proton no charge (see the notes).
            - ``variants`` does not have one entry for each residue.
            - ``variants`` gives a residue with a selected side chain a form other than the one with
              all its protons.
            - ``variants`` gives a form to a residue whose name has no hydrogen definitions in
              ``Modeller.addHydrogens``.
            - ``residueTemplates`` contains a residue that is made titratable, or a template that
              the force field does not have.
        RuntimeError
            If this method has been called for this modeller before.

        Notes
        -----
        The method works on a copy of the structure. When the call has succeeded, the copy becomes
        the structure of the modeller, which then has a new topology. The topology that was given to
        the modeller and the ``Residue`` objects from it are not changed. The steps are:

        1. The selection is checked.
        2. If a selected aspartate, glutamate or C terminus is protonated in the input, the acid
           proton on its carboxyl oxygen is removed, because the dummies replace it. If the
           structure was prepared before, an aspartate, glutamate or C terminus that is not selected
           can still have its dummies. They are removed with a warning. A residue named AS4 or GL4
           then becomes ASP or GLU, in its form at ``pH``.
        3. The selected residues are renamed, and ``Modeller.addHydrogens(forcefield)`` adds the
           hydrogens. A selected histidine, lysine or cysteine gets the variant with all its
           protons.
        4. The atoms of a selected terminus get the names in its residue template. For example, an
           N-terminal proton that was read as H becomes H1. A selected C terminus gets its four
           dummies.
        5. The carboxyl dummies are rotated into the Amber convention. On each oxygen, the first
           proton is trans in the C-C-O-H dihedral, and the second one is cis.
        6. The energy of the added atoms is minimized while all other atoms are fixed. If an atom
           stays strained, a warning names it.

        The atoms that are already in the structure keep exactly the same coordinates, and the added
        hydrogens are placed around them. The only exception is a carboxyl dummy that is already in
        the structure and has the wrong orientation. It is rotated in step 5. A structure that has
        all its hydrogens is therefore not changed.

        A residue that is not selected gets the form of its entry in ``variants``. Without an entry,
        it keeps the hydrogens that it has and gets those that are missing at this pH. At pH 7, a
        histidine that is HID or HIE in the input therefore stays as it is, and so does a protonated
        aspartate or glutamate. A neutral lysine gets its third proton and a thiolate gets its HG,
        because these forms lack a proton at pH 7. To keep them, give ``"LYN"`` or ``"CYX"`` in
        ``variants``.

        OpenMM chooses the missing hydrogens by these rules:

        - An aspartate or glutamate is protonated up to pH 4.4.
        - A histidine is doubly protonated up to pH 6.5.
        - A cysteine is protonated up to pH 8.5.
        - A lysine is protonated up to pH 10.

        The force field must have a residue template for each form that results. The bundled force
        fields have no templates for a protonated aspartate or glutamate, a thiolate or a neutral
        lysine at a chain end. Such a residue gets its form of pH 7 there, and a warning names it.

        Inside a chain, ``amber10-constph.xml`` has templates for the protonated aspartate and
        glutamate, but the proton in them has no charge. A call that would use such a template is
        refused. There are three ways to avoid this at a pH up to 4.4:

        - Let every aspartate and glutamate titrate.
        - Keep the residues that do not titrate deprotonated, with ``"ASP"`` or ``"GLU"`` in
          ``variants``.
        - Use ``ff19SB-constph.xml``.

        A histidine that does not titrate and has both ring protons in the input keeps them above pH
        6.5, and with them the charge +1. A warning names it. This is the case for a histidine that
        titrated when the structure was prepared before.

        A variant is a form of a residue with its plain name. For example, ``"HID"``, ``"HIE"`` and
        ``"HIP"`` are variants of a residue named HIS. A residue can also have the name of a form
        itself (HID, HIE, HIP, ASH, GLH, LYN, CYM, CYX). This is the case in a topology of
        ``AmberPrmtopFile`` and in a structure that was prepared before. ``Modeller.addHydrogens``
        has no hydrogen definitions for these names. If such a residue does not titrate, it stays as
        it is. No hydrogen is added or removed, and an entry for it in ``variants`` is refused. If
        it lacks hydrogens, no System can be created for the structure until the residue has its
        plain name and its hydrogens.

        ``PDBFile`` reads HID, HIE, HIP, HSD and HSP as HIS, ASH as ASP, GLH as GLU and CYX as CYS.
        It does not know HSE, LYN or CYM, and it leaves the atoms of such a residue without bonds.
        In the file, these residues must be named HIS, LYS or CYS.

        A C terminus that is not selected and is protonated in the input (with HXT) also stays as it
        is. No residue template of the force field matches it.

        A residue at a chain end that is named AS4, GL4 or HIP cannot keep this name. Such a residue
        occurs in a structure that was prepared before and then cut. The side chain of a residue at
        a chain end does not titrate. No residue template of a chain end contains the dummy protons
        of a side chain, and OpenMM adds no hydrogens to a residue named HIP. The residue is
        therefore prepared as ASP, GLU or HIS, and a warning names it. An aspartate or glutamate
        loses its dummies, and a histidine keeps the ring protons that it has.

        A warning is given if the C of one residue is bonded to the N of another over a distance
        that is too long for a bond. Residues are then missing between the two. They are bonded
        because ``PDBFile`` bonds each residue of a chain to the next one in the file.

        Water that is already in the structure (crystal water) must have all particles of the water
        model except the hydrogens. ``Modeller.addHydrogens`` requires this of every residue. If the
        water model has a virtual site (OPC, TIP4P-Ew), the call stops at a water without this site
        ("missing 1 extra site"). Add the hydrogens and the sites of this water before the call,
        with ``modeller.addHydrogens()`` and ``modeller.addExtraParticles(forcefield)``, or remove
        the water with ``modeller.deleteWater()``.

        If :meth:`addSolvent` or ``addMembrane`` neutralizes the structure afterwards, each site is
        counted in the state in which it starts. For example, an aspartate that starts protonated at
        pH 2 gets no counterion.
        """
        if not isinstance(forcefield, CpHForceField):
            raise TypeError(
                "forcefield must be a CpHForceField from Protonica, which contains the protonation states, not "
                f"{type(forcefield).__name__}.")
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
                f"The residues {[_label(r) for r in without]} are at chain ends. The force field has no residue "
                f"template there for the form that they have at pH {prepared_for:g}, so they are prepared in "
                f"their form at pH 7 ({' and '.join(sorted({r.name for r in without}))}).")
        side_chains = set(indices)
        charged = [r for r in topology.residues()
                   if TITRATABLE_NAME_MAP.get(r.name) == HISTIDINE_CPH_NAME and r.index not in side_chains
                   and {"HD1", "HE2"} <= {a.name for a in r.atoms()}
                   and (variants is None or variants[r.index] is None)]
        if charged and prepared_for > _HISTIDINE_PROTONATED_TO:
            notes.append(
                f"The side chains of the histidines {[_label(r) for r in charged]} do not titrate, and they keep "
                "both ring protons that they have in the structure. Each of them has the charge +1, also at pH "
                f'{prepared_for:g}. For a neutral histidine, use "HID" or "HIE" in variants=. The residue must '
                'have the name HIS for this (residue.name = "HIS").')
        gaps = _gaps(topology, positions)
        if gaps:
            notes.append(
                "These residues are connected by a peptide bond that is much too long: "
                + ", ".join(f"{_label(first)} and {_label(second)} ({distance:.2f} nm)" for first, second, distance in gaps)
                + ". Residues are missing between them, and PDBFile connects each residue of a chain to the next "
                "one in the file. They are prepared as residues inside a chain. Complete the structure before "
                "you simulate it.")
        for note in notes:                               # a call that is refused above gives no warnings
            _warn(note)
        self._commit(*_prepared(topology, positions, forcefield, indices, ends, platform=platform,
                                variants=variants, residueTemplates=templates, pH=prepared_for),
                     forcefield, pH)

    def _addTitratableHydrogens(self, forcefield: CpHForceField, indices: Sequence[int],
                                termini: Sequence[Tuple[int, str]] = (), *,
                                platform: Optional[Platform] = None, addHydrogens: bool = True,
                                fixOrientation: bool = True, relax: bool = True) -> None:
        """
        Do the same as :meth:`addTitratableHydrogens` for residue indices, with optional steps.

        Only the tests call this method. They use it to get the structure after a certain step,
        which the public method does not offer.

        Parameters
        ----------
        forcefield : CpHForceField
        indices : sequence of int
            The indices of the residues whose side chains are to titrate. A residue that cannot
            titrate is refused. This is a residue at a chain end, a cysteine whose sulfur is bonded
            to another residue, or a residue that is not titratable.
        termini : sequence of (int, str)
            The termini to titrate, as ``(residue index, "N" or "C")``.
        platform : openmm.Platform, optional
        addHydrogens : bool, default=True
            Whether to call ``Modeller.addHydrogens``. Without this call, no System of the whole
            structure is created before the sites. A structure that the force field cannot describe
            completely can then be prepared if it has its hydrogens. Nothing is relaxed in this
            case.
        fixOrientation : bool, default=True
            Whether to rotate the carboxyl dummies into the Amber convention.
        relax : bool, default=True
            Whether to minimize the energy of the atoms that were added.
        """
        self._refuseIfCalled()
        topology, positions, plain = self._workingCopy()
        if plain:
            _warn(self._plainNote(topology, plain))
        self._commit(*_prepared(topology, positions, forcefield, indices, termini, platform=platform,
                                addHydrogens=addHydrogens, fixOrientation=fixOrientation, relax=relax), forcefield)

    def _workingCopy(self) -> Tuple[app.Topology, List[Vec3], Dict[int, str]]:
        """
        Return a copy of the modeller's structure that a call can change.

        The missing bonds are added to the copy. Residues at chain ends that have constant-pH names
        get their plain names, and the dictionary of these residues is also returned
        (:func:`_plainChainEnds`). The copy has the same residues as the topology of the modeller,
        in the same order.
        """
        positions = _inNanometers(self.positions)
        if len(positions) != self.topology.getNumAtoms():
            raise ValueError(
                f"The modeller has {len(positions)} positions, but its topology has {self.topology.getNumAtoms()} "
                "atoms.")
        topology, positions, _ = _rebuilt(self.topology, positions)
        _restoreBonds(topology, positions)
        return _plainChainEnds(topology, positions)

    @staticmethod
    def _plainNote(topology: app.Topology, plain: Dict[int, str]) -> str:
        """Return the warning about the residues at chain ends that got their plain names."""
        residues = list(topology.residues())
        names = sorted({residues[i].name for i in plain})
        return (
            f"The residues {list(plain.values())} are at chain ends, and their side chains do not titrate, "
            "because Protonica has no protonation states for the side chain of a chain-terminal residue. They "
            f"are prepared as {' and '.join(names)}"
            + (", without the dummy protons of their carboxyl groups." if set(names) & {"ASP", "GLU"} else "."))

    def _given(self, topology: app.Topology, forcefield: CpHForceField, indices: Sequence[int],
               termini: Sequence[Tuple[int, str]], variants, residueTemplates
               ) -> Tuple[Optional[List[Optional[str]]], Dict[int, str]]:
        """
        Check ``variants=`` and ``residueTemplates=`` of :meth:`addTitratableHydrogens`.

        They are checked against the selection. The method returns the variants as a list (or
        ``None``) and the templates as a dictionary by residue index. ``topology`` is the working
        copy.
        """
        own = list(self.topology.residues())
        copies = list(topology.residues())
        side_chains = set(indices)
        selected = side_chains | {i for i, _ in termini}
        if variants is not None:
            if isinstance(variants, (str, bytes, dict)) or not hasattr(variants, "__len__") \
                    or not hasattr(variants, "__getitem__"):
                raise TypeError(
                    "variants= must be a list with one entry for each residue of modeller.topology, which is the "
                    f"name of a variant or None, not {type(variants).__name__}.")
            if len(variants) != len(own):
                raise ValueError(
                    f"variants= has {len(variants)} entries, but the topology has {len(own)} residues. Give one "
                    "entry for each residue, and None if Modeller.addHydrogens should choose.")
            variants = list(variants)
            for i, variant in enumerate(variants):
                if variant is None:
                    continue
                if not isinstance(variant, str):
                    raise TypeError(
                        f"variants= must contain the name of a variant or None for each residue, not {variant!r} "
                        f"(residue {_label(own[i])}).")
                if i in side_chains:
                    forced = _FORCED_VARIANTS.get(_titratableNames(forcefield)[copies[i].name])
                    if variant != forced:
                        raise ValueError(
                            f"variants= gives the variant {variant!r} for the residue {_label(own[i])}, whose "
                            "side chain titrates. Such a residue gets all protons of its protonation states"
                            + (f" (the variant {forced!r})" if forced else "") + ". Use None for it.")
        templates: Dict[int, str] = {}
        if residueTemplates is not None:
            if not isinstance(residueTemplates, dict):
                raise TypeError(
                    "residueTemplates= must be a dictionary that maps residues of modeller.topology to the names "
                    f"of their residue templates, not {type(residueTemplates).__name__}.")
            known = getattr(forcefield, "_templates", None)
            for residue, name in residueTemplates.items():
                if not isinstance(residue, app.Residue) or not isinstance(name, str):
                    raise TypeError(
                        "residueTemplates= must map residues of modeller.topology to the names of their residue "
                        f"templates, not {residue!r}: {name!r}"
                        + (" (to select a residue by its index, use list(modeller.topology.residues())[index])." if _isIndex(residue) else
                           "."))
                if not _inPlace(own, residue):
                    raise ValueError(
                        f"residueTemplates= contains the residue {_label(residue)}, which does not belong to the "
                        "topology of this modeller. Take it from modeller.topology. A method that changes the "
                        "structure creates a new topology with new residues.")
                if known is not None and name not in known:
                    raise ValueError(
                        f"residueTemplates= gives the residue {_label(residue)} the residue template {name!r}, "
                        "but the force field does not have this template.")
                if residue.index in selected:
                    raise ValueError(
                        f"residueTemplates= gives the residue template {name!r} for the residue "
                        f"{_label(residue)}, which titrates. The modeller chooses the template of a titratable "
                        "residue.")
                templates[residue.index] = name
        return variants, templates

    def _commit(self, topology: app.Topology, positions: List[Vec3], entries: List[_Prepared],
                forcefield: CpHForceField, pH: Optional[float] = None) -> None:
        """Take over a prepared structure.

        The sites are created here once, before anything in the modeller is changed. This makes sure
        that they can be created when the call has returned. If a pH is given, each site starts in
        the state that its model pKa favors at this pH."""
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
        Convert ``residues=`` and ``termini=`` of :meth:`addTitratableHydrogens` to residue indices.

        The method returns the indices of the side chains, the termini as ``(residue index,
        terminus)`` pairs, and the warnings about everything that was left out. The caller gives
        these warnings when no other check can refuse the call. ``topology`` is the working copy. It
        has the same residues as the topology of the modeller, in the same order. ``plain`` is the
        dictionary of the renamed chain ends from :meth:`_workingCopy`.
        """
        own = list(self.topology.residues())
        copies = list(topology.residues())
        plain = plain or {}
        hint = "to select a residue by its index, use list(modeller.topology.residues())[index]"

        def indexOf(residue: app.Residue) -> int:
            if not _inPlace(own, residue):
                raise ValueError(
                    f"The residue {_label(residue)} does not belong to the topology of this modeller. Take it "
                    "from modeller.topology. A method that changes the structure creates a new topology with new "
                    "residues.")
            return residue.index

        graph = _bondGraph(topology)
        chain_ends = _chainEnds(topology, positions, graph)
        bound = _boundCysteines(topology)
        with_states, names = set(forcefield.protonationStates), _titratableNames(forcefield)

        # The side chains
        if residues is not None and not isinstance(residues, (list, tuple, set, frozenset)):
            if isinstance(residues, (str, app.Residue)):
                one = repr(residues) if isinstance(residues, str) else "residue"
                raise TypeError(f"residues= must be a list. For a single residue, use residues=[{one}].")
            raise TypeError(
                "residues= must be None or a list of residue names and Residue objects, not "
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
                            f"The residue {_label(item)} does not titrate. The titratable side chains are those "
                            f"of {sorted(names)}.")
                    if names[name] not in with_states:
                        raise ValueError(
                            f"The force field has no protonation states for {names[name]}, which is the residue "
                            f"template for the titration of the residue {_label(item)}.")
                    if index in chain_ends:
                        raise ValueError(
                            f"The residue {_label(item)} is at a chain end, and Protonica has no protonation "
                            "states for the side chain of a chain-terminal residue. Its terminus can titrate "
                            "(termini=).")
                    if names[name] == "CYS" and index in bound:
                        raise ValueError(
                            f"The residue {_label(item)} cannot titrate, because its sulfur is bonded to another "
                            "residue (a disulfide bond or a ligand).")
                    chosen.add(index)
                elif isinstance(item, str):
                    if item not in names:
                        raise ValueError(
                            f"residues= contains {item!r}, which is not a titratable residue. The names of the "
                            f"titratable residues are {sorted(names)}.")
                    template = names[item]
                    if template not in with_states:
                        raise ValueError(
                            f"The force field has no protonation states for {template}, which is the residue "
                            f"template for the titration of {item}.")
                    by_name |= {r.index for r in copies if names.get(r.name) == template}
                else:
                    raise TypeError(
                        f"residues= must contain residue names and Residue objects, not {item!r}"
                        + (f" ({hint})." if _isIndex(item) else "."))
        at_ends = sorted(i for i in by_name - chosen if i in chain_ends)
        locked = sorted(i for i in by_name - chosen
                        if i not in chain_ends and names[copies[i].name] == "CYS" and i in bound)
        indices = sorted(chosen | (by_name - set(at_ends) - set(locked)))

        # The termini
        available = _candidateTermini(topology, forcefield, chain_ends, graph[0], bound)
        both: List[int] = []
        if isinstance(termini, (bool, np.bool_)):
            ends: List[Tuple[int, str]] = []
            if termini:
                both = sorted({i for i, _ in available if [j for j, _ in available].count(i) > 1})
                ends = [t for t in available if t[0] not in both]
        elif not isinstance(termini, (list, tuple, set, frozenset)):
            raise TypeError(
                "termini= must be False (no terminus), True (every terminus that the force field titrates) or a "
                f"list of (residue, 'N' or 'C'), not {termini!r}.")
        else:
            ends = []
            for item in termini:
                if not (isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], app.Residue)
                        and isinstance(item[1], str)):
                    whole = _isIndex(item) or isinstance(item, (app.Residue, str))
                    first = isinstance(item, (tuple, list)) and len(item) == 2 and _isIndex(item[0])
                    raise TypeError(
                        f"termini= must be a list of (residue, 'N' or 'C') pairs, but it contains {item!r}"
                        + (". A single pair also needs a list, termini=[(residue, 'N')]." if whole else
                           (f" ({hint})." if first else ".")))
                if item[1] not in ("N", "C"):
                    raise ValueError(f"A terminus must be 'N' or 'C', not {item[1]!r} (residue {_label(item[0])}).")
                pair = (indexOf(item[0]), item[1])
                if pair not in ends:
                    ends.append(pair)
            ends.sort()
            # A terminus that cannot titrate is refused here, so that the error message names the
            # residue. _checkedSelection works with indices and would only give the index.
            for index, terminus in ends:
                if (index, terminus) in available:
                    continue
                if terminus not in chain_ends.get(index, ()):
                    reason = f"the residue is not at the {terminus} end of a chain"
                elif terminus == "C" and not _hasCarboxylate(copies[index], graph[0]):
                    reason = "it lacks OXT, the second oxygen of the C terminus"
                else:
                    reason = "the force field has no protonation states for it"
                what = _terminusLabel(copies[index], terminus)
                raise ValueError(
                    f"{what[0].upper()}{what[1:]} cannot titrate, because {reason}. "
                    + ("The termini that can titrate are "
                       + ", ".join(_terminusLabel(copies[i], t) for i, t in available) + "." if available else
                       "The force field titrates no terminus of this structure."))
            crowded = sorted({i for i, _ in ends if [j for j, _ in ends].count(i) > 1})
            if crowded:
                raise ValueError(
                    f"Both termini of the residue {_label(copies[crowded[0]])} would titrate, but a residue can "
                    "only have one titration site.")

        # Notes about everything that was left out. The caller gives them as warnings after all
        # arguments were read, so that a call that is refused gives no warnings. A chain end that
        # got its plain name is only mentioned once, in the note about the plain names.
        notes: List[str] = []
        if not (chosen or by_name or ends) and (residues is None or len(residues)):
            named = {template: name for name, template in reversed(names.items())}  # the first name of each template
            titrated = sorted(name for template, name in named.items() if template in with_states
                              and not _isNucleotide(forcefield._templates[template].atoms))
            notes.append(
                "No residue of this structure titrates, because "
                + (f"it has none of the residues in residues= ({', '.join(sorted(set(residues)))})." if residues else
                   (f"it has none of the residues that the force field titrates ({', '.join(titrated)})." if titrated else
                      "the force field has no protonation states. Also load a file that contains them, as in "
                      "CpHForceField('amber10-constph.xml', 'tip3p.xml').")))
        if isinstance(termini, (bool, np.bool_)) and termini and not available:
            notes.append(
                "termini=True selects no terminus, because the force field has "
                + ("no protonation states for the chain ends of this structure (a C terminus needs its second "
                   "oxygen, OXT)." if any(re.fullmatch("N[A-Z]{3}|C[A-Z]{3}4", name) for name in with_states) else
                   "no protonation states for termini (ff19SB-constph.xml has them, but amber10-constph.xml does "
                   "not)."))
        if plain:
            notes.append(self._plainNote(topology, plain))
        at_ends = [i for i in at_ends if i not in plain]
        if at_ends:
            selected = set(ends)
            free = [i for i in at_ends if any(j == i and (j, t) not in selected for j, t in available)]
            notes.append(
                f"The side chains of {[_label(copies[i]) for i in at_ends]} are left out, because they are at "
                "chain ends and Protonica has no protonation states for the side chain of a chain-terminal "
                "residue." + (" Their termini can titrate (termini=)." if free else ""))
        if locked:
            notes.append(
                f"The cysteines {[_label(copies[i]) for i in locked]} are left out, because their sulfur is "
                "bonded to another residue (a disulfide bond or a ligand).")
        if both:
            notes.append(
                f"The termini of {[_label(copies[i]) for i in both]} are left out. Each of these residues is a "
                "complete chain, but a residue can only have one titration site, so its two termini cannot both "
                "titrate.")
        return indices, ends, notes

    # ------------------------------------------------------------------ the sites
    def getTitrationSites(self) -> List[TitrationSite]:
        """
        Return the titration sites of the prepared residues and termini for the current structure.

        Returns
        -------
        list of TitrationSite
            One site for each selected residue, in the order of the residues in the topology. A site
            contains the indices that its atoms have in ``modeller.topology`` at the time of the
            call. Its ``currentState`` is the state in which it starts (see ``pH`` of
            :meth:`addTitratableHydrogens`). The site of a side chain has the name of its residue
            (``"AS4"``, ``"HIP"``), and the site of a terminus has the name of its residue template
            (``"NALA"``, ``"CALA4"``). The sites are created again at each call, so two calls return
            different objects.

        Raises
        ------
        RuntimeError
            If :meth:`addTitratableHydrogens` was not called, or if a topology was assigned to the
            modeller after this call. The error is also raised if the topology was changed in place,
            so that a prepared residue is no longer at its position or has another name.
        ValueError
            If an atom of the protonation states was deleted from a prepared residue. The error is
            also raised if the residue has atoms that it did not have when it was prepared. These
            can be hydrogens that were added later, or an atom with a name that the residue already
            had. The states of the site do not contain these atoms. A System could then use a
            different residue template than the one from which the states come, or find none.

        Notes
        -----
        Call this method after the last change to the structure, and use the topology from the same
        moment for the simulation: ``CpHSimulation(modeller.topology, system, integrator,
        modeller.getTitrationSites(), ...)``. Sites that were created before ``addSolvent()`` are
        still correct afterwards, because the solute stays first in the topology. Sites that were
        created before ``delete()`` or ``addHydrogens()`` are not correct if this call changes an
        earlier residue.

        If the residue next to a prepared side chain is deleted, the side chain keeps its site.
        OpenMM cannot create a System of this structure, because the new chain end lacks its
        hydrogens ("No template found"). The inherited method ``addHydrogens()`` can add them. The
        side chain then belongs to a residue at a chain end, where it does not titrate, and its site
        is refused here. The structure must then be prepared again in a new modeller,
        ``CpHModeller(modeller.topology, modeller.positions)``.
        """
        if self._entries is None:
            if self._forgotten is not None:
                raise RuntimeError(
                    f"This modeller no longer knows which residues are titratable, because {self._forgotten}. "
                    "Prepare the structure again in a new one, CpHModeller(modeller.topology, "
                    "modeller.positions), and call addTitratableHydrogens() with the same selection. This does "
                    "not change a structure that has its hydrogens.")
            raise RuntimeError(
                "There are no titration sites yet. Call addTitratableHydrogens(forcefield, ...) first.")
        own = list(self.topology.residues())
        for entry in self._entries:
            residue = entry.residue
            there = _inPlace(own, residue)
            if not there or residue.name != entry.name:
                chain, number, code = _key(residue)
                raise RuntimeError(
                    f"The titratable residue {entry.name} {number}{str(code).strip()}"
                    + (f" of chain {str(chain).strip()}" if str(chain).strip() else "") + " is "
                    + (f"now {_label(residue)}" if there else "no longer at its place in the topology")
                    + ". The topology was changed in a way that the modeller could not follow. Prepare the "
                    "structure again in a new CpHModeller.")
            held = Counter(a.name for a in residue.atoms())
            gained = sorted(name for name, count in held.items() if name not in entry.atoms or count > 1)
            if gained:
                raise ValueError(
                    f"The residue {_label(residue)} has atoms that it did not have when it was made titratable: "
                    f"{gained}. They are not in the protonation states of its site, which are those of the "
                    f"residue template '{entry.template or entry.name}'. A System may use another template for "
                    "the residue, or find none. This happens, for example, if the residue is now at a chain end "
                    "and got the hydrogens of a chain end, or if a histidine got its second ring proton. It also "
                    "happens if a proton was removed and added again with another name. Prepare the structure "
                    "again in a new modeller, CpHModeller(modeller.topology, modeller.positions).")
        sites = [_buildTitrationSite(self._forcefield, entry.residue, entry.template, entry.state)
                 for entry in self._entries]
        return sorted(sites, key=lambda site: site.residueIndex)

    # ------------------------------------------------------------------ Modeller's methods
    def delete(self, toDelete) -> None:
        """
        Delete chains, residues, atoms or bonds, as ``Modeller.delete`` does.

        If a titratable residue is deleted, it no longer has a site. The other residues keep their
        sites. A residue counts as deleted if the residue itself, its chain or all its atoms are
        deleted. If a prepared residue loses only some of its atoms, it keeps its site. If one of
        these atoms belongs to its protonation states, :meth:`getTitrationSites` cannot create the
        site and raises an error. If the neighbor of a prepared residue in the chain is deleted, the
        prepared residue becomes a chain end (see the notes of :meth:`getTitrationSites`).
        """
        toDelete = list(toDelete)                        # deleteWater() passes a generator, which can be read only once
        if self._entries:
            own = list(self.topology.residues())
            if not all(_inPlace(own, entry.residue) for entry in self._entries):
                self._forget("a titratable residue was no longer at its place in the topology when delete() was "
                             "called")
        if self._entries:
            doomed = set(toDelete)
            self._kept = [residue for chain in self.topology.chains() if chain not in doomed
                          for residue in chain.residues()
                          if residue not in doomed and any(atom not in doomed for atom in residue.atoms())]
        self._inside += 1
        try:
            super().delete(toDelete)                     # assigns the new topology, which calls _follow()
        finally:
            self._inside -= 1
            self._kept = None

    def _counting(self, forcefield):
        """Return the force field for a method that neutralizes the charge of the structure.

        A residue template has the charge of the first state of a site. If all sites start in their
        first state, the given force field is returned. Otherwise it is wrapped in
        :class:`_StartStates`, so that each site is counted with the charge of the state in which it
        starts."""
        return _StartStates(forcefield, self) if any(entry.state for entry in self._entries or ()) else forcefield

    @functools.wraps(app.Modeller.addSolvent)
    def addSolvent(self, forcefield, model="tip3p", *args, **kwargs):
        self._inside += 1
        try:
            return super().addSolvent(self._counting(forcefield), _WATER_BOXES.get(model, model), *args, **kwargs)
        finally:
            self._inside -= 1

    # inspect.cleandoc is needed because Python removes the indentation of a docstring at compile
    # time only from version 3.13 on.
    addSolvent.__doc__ = inspect.cleandoc(app.Modeller.addSolvent.__doc__ or "") + "\n\n" + inspect.cleandoc("""
        Notes
        -----
        This is ``Modeller.addSolvent`` with two additional water models. ``model`` can also be
        ``'opc'`` or ``'opc3'``, for which OpenMM has no water box. The box is then filled with
        ``'tip4pew'`` (including its virtual site) or with ``'tip3p'``. The molecules get the
        geometry of the chosen model when the simulation applies the constraints of the force
        field. This needs rigid water, which is the default of ``createSystem``.

        The titration sites of a structure that was made titratable are kept (see
        :meth:`getTitrationSites`). With ``neutralize=True``, the charge of each site is that of the
        protonation state in which it starts (``pH`` of :meth:`addTitratableHydrogens`).
        """) + "\n"


class _StartStates:
    """
    A force field for the methods of ``Modeller`` that count the charge of the structure.

    It wraps another force field. In a System that it creates for the topology of the modeller, each
    titration site has the charges of the state in which it starts. The residue templates have the
    charges of the first state. Everything else comes from the wrapped force field.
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
    """Wrap a method of ``Modeller`` so that the prepared residues are kept in its new topology.

    The modeller then knows that this topology comes from one of its own methods. With
    ``neutralizes``, the first argument of the method is a force field. It is replaced by one that
    counts the charge of each site in the state in which it starts."""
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


# convertWater is deprecated in OpenMM. If a later version does not have it, this module can still
# be imported.
for _name in ("add", "deleteWater", "convertWater", "addHydrogens", "addExtraParticles", "addMembrane"):
    if hasattr(app.Modeller, _name):
        setattr(CpHModeller, _name, _followed(_name, neutralizes=_name == "addMembrane"))
del _name

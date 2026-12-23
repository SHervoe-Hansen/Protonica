"""
protonationbuilder.py: Provides the ProtonationBuilder class to add missing
hydrogens for titratable residues in peptides, proteins, and other molecules.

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

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Any
import numpy as np
from openmm import (
    app, Vec3, System, CustomTorsionForce,
    Context, VerletIntegrator, Platform, LocalEnergyMinimizer,
)
# openmm.unit defines its units dynamically, so static analysis cannot see these names
# noinspection PyUnresolvedReferences
from openmm.unit import nanometer, Quantity
from openmm.unit import degree as angle_degree
from math import degrees, atan2
from ._quantities import inUnit
from .cphforcefield import CpHForceField
from .titration_data import ProtonationState, TitrationSite

# ---------------------------------------------------------------------------
# Canonical residue-name mapping (single source of truth).
#
# Maps any recognized residue name -- whether a *standard* name (ASP, GLU, HIS)
# or a *constant-pH* name (AS4, GL4, HIP) -- to the titratable template name
# used by the constant-pH force field (the residue that carries the <Protons>
# block). This makes the builder robust to inputs prepared either from a plain
# PDB (standard names) or from AMBER/tleap (constant-pH names such as the
# ``*_leap.pdb`` reference structures).
#
# The value is what the residue is renamed to in ``initializeTitrationSites``;
# entries that map to themselves (e.g. AS4 -> AS4, CYS -> CYS) are therefore
# idempotent and simply mark the residue as already being in titratable form.
# ---------------------------------------------------------------------------
TITRATABLE_NAME_MAP: Dict[str, str] = {
    # aspartate / glutamate carboxylates (5-state syn/anti dummy-proton model). The
    # protonated-acid names ASH/GLH are deliberately NOT titratable: AS4/GL4 already sample
    # both oxygens x syn/anti, so a single-proton ASH/GLH model offers no advantage and
    # cannot be validated against AMBER (which only emits AS4/GL4). OpenMM's PDBFile
    # normalizes ASH->ASP and GLH->GLU on load, so structures carrying those names still
    # reach AS4/GL4 via ASP/GLU.
    "ASP": "AS4", "AS4": "AS4",
    "GLU": "GL4", "GL4": "GL4",
    # histidine: the AMBER tautomer names (HIS/HID/HIE) and the CHARMM names
    # (HSD/HSE/HSP, as written by CHARMM-GUI) all collapse onto the fully-protonated
    # HIP model.
    "HIS": "HIP", "HID": "HIP", "HIE": "HIP", "HIP": "HIP",
    "HSD": "HIP", "HSE": "HIP", "HSP": "HIP",
    # cysteine: thiol (CYS) and thiolate (CYM). CYX is deliberately EXCLUDED -- a
    # disulfide-bonded cysteine is covalently locked and cannot titrate. OpenMM's PDBFile
    # renames CYX -> CYS on load (see pdbNames.xml), so a disulfide can arrive as a plain
    # CYS; findTitratableResidues therefore also drops any cysteine whose SG is in an S-S
    # bond (see :meth:`ProtonationBuilder._isDisulfideBonded`).
    "CYS": "CYS", "CYM": "CYS",
    # tyrosine
    "TYR": "TYR",
    # lysine: protonated (LYS) and neutral (LYN)
    "LYS": "LYS", "LYN": "LYS",
}

# The constant-pH name every histidine maps to (the doubly-protonated form). Histidine needs
# special handling in initializeTitrationSites: OpenMM's hydrogen definitions are keyed on the
# base name "HIS" (HID/HIE/HIP are variants of it), so His is canonicalized to "HIS" while its
# hydrogens are added -- with the addHydrogens variant forced to this name -- and only renamed
# to it afterwards. That is what lets a neutral or hydrogen-free histidine (e.g. straight from
# x-ray) be built up to the doubly-protonated state the constant-pH model titrates.
HISTIDINE_CPH_NAME = "HIP"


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
# HE11/HE21) near 180 deg. checkAndFixCarboxylHydrogenOrientation restores exactly
# this assignment, so a structure re-protonated by this builder reproduces the AMBER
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
# which the builder adds -- HO1/HO2 on O and HXT1/HXT2 on OXT, on each oxygen the first-numbered one
# trans in the CA-C-O-H dihedral (chemistry's syn) and the second cis, as for AS4/GL4. A terminal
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
#: where the builder puts a new carboxyl dummy proton: ff19SB's OH-HO bond and C-OH-HO angle
_HYDROXYL_BOND_NM = 0.096
_HYDROXYL_ANGLE_DEG = 113.0
#: residue name -> the residue types (ff19SB names) it may be at a chain end, where they differ
_TERMINAL_RESIDUE_TYPES: Dict[str, Tuple[str, ...]] = {
    "HIS": ("HID", "HIE", "HIP"), "HID": ("HID",), "HIE": ("HIE",), "HIP": ("HIP",),
    "HSD": ("HID",), "HSE": ("HIE",), "HSP": ("HIP",),
}


#: the longest a peptide bond may be for two residues whose topology lacks it to count as linked
_PEPTIDE_BOND_NM = 0.2


def _norm180(angle: float) -> float:
    """Wrap an angle in degrees to the half-open interval (-180, 180]."""
    return ((angle + 180.0) % 360.0) - 180.0


def _thresholdInDegrees(threshold: Any) -> float:
    """
    The dihedral threshold of the carboxyl check as a number of degrees.

    A quantity is converted. A bare number is in radians, as OpenMM reads a bare angle. The
    magnitude of a dihedral lies between 0 and 180 degrees, so a threshold outside that range
    separates nothing and is refused; a bare number above pi is most likely degrees given without
    their unit.
    """
    bare = not hasattr(threshold, "value_in_unit")
    value = degrees(inUnit(threshold, "radian", "threshold")) if bare else inUnit(threshold, "degree", "threshold")
    if not 0.0 <= value <= 180.0:
        hint = (" A bare number is read in radians; for degrees pass a quantity, "
                "threshold=90*openmm.unit.degrees." if bare else "")
        raise ValueError(f"threshold={threshold!r} is not between 0 and 180 degrees, the range of a "
                         f"dihedral's magnitude.{hint}")
    return value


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


class ProtonationBuilder:
    """
    Builder utility for preparing structures for constant-pH molecular dynamics (CpHMD).

    This class inspects a PDB structure, identifies titratable residues, validates
    hydrogen placement, corrects orientations (e.g. carboxyl syn/anti flips), and
    constructs :class:`TitrationSite` objects with the metadata required for CpHMD.

    The builder operates directly on an internal ``Modeller`` instance and updates its
    topology and coordinates in place as corrections are applied.

    Parameters
    ----------
    pdb : openmm.app.PDBFile
        Input structure to be processed. Any object exposing ``.topology`` and
        ``.positions`` (e.g. an ``openmm.app.Modeller``) is also accepted.
    cphFF : CpHForceField
        Constant-pH force field that defines available protonation states and
        atom-level charge/LJ parameters.
    hydrodefXML : str, optional
        XML file providing hydrogen-addition definitions. If omitted, a bundled
        default (``carboxylprotons.xml``) is used.

    Attributes
    ----------
    forcefield : CpHForceField
        The constant-pH force field supplied at construction.
    modeller : openmm.app.Modeller
        The working structure; mutated in place as residues are renamed, hydrogens are
        added, and orientations are corrected.
    titratableResidues : list of (int, str)
        ``(residueIndex, residueName)`` pairs discovered in the input topology.

    Notes
    -----
    Chain termini titrate as sites of their own where the force field defines them (the termini of
    ``ff19SB-constph.xml``): see :meth:`findTitratableTermini` and the ``termini`` argument of
    :meth:`initializeTitrationSites`. The side chain of a chain-terminal residue is not titratable.
    """

    def __init__(self, pdb: app.PDBFile, cphFF: CpHForceField, hydrodefXML: Optional[str] = None) -> None:
        """
        Initialize a ProtonationBuilder for constant-pH preparation.

        Parameters
        ----------
        pdb : openmm.app.PDBFile
            Input structure containing a Topology and coordinate set.
        cphFF : CpHForceField
            Constant-pH force field providing residue-specific protonation data.
        hydrodefXML : str, optional
            Path to an XML file containing hydrogen-addition rules.
            If omitted, the package-bundled `carboxylprotons.xml` is used.

        Notes
        -----
        The Modeller instance is internally stored and will be modified as
        residues are renamed, hydrogen atoms are added, and orientations are fixed.
        """
        self.forcefield = cphFF
        self.modeller = app.Modeller(pdb.topology, pdb.positions)

        # Load hydrogen-definitions XML (bundled default if not provided)
        if hydrodefXML is None:
            hydrodefXML = str(Path(__file__).resolve().parent / "data" / "carboxylprotons.xml")

        app.Modeller.loadHydrogenDefinitions(hydrodefXML)
        self._restoreCTerminalDummyBonds()
        # titratableResidues is a list of (index, name) discovered in topology
        self.titratableResidues = self.findTitratableResidues()

    # -----------------------
    # Public API (camelCase)
    # -----------------------
    def findTitratableResidues(self) -> List[Tuple[int, str]]:
        """
        Identify all residues in the topology that can be titrated.

        Returns
        -------
        list of (int, str)
            List of (residueIndex, residueName) pairs for residues that
            the CpH workflow recognizes as titratable.

        Notes
        -----
        Recognizes the residue names emitted by the common preparation pipelines -- plain
        PDB (standard names), AMBER/tleap (constant-pH names) and CHARMM/CHARMM-GUI -- via
        :data:`TITRATABLE_NAME_MAP`. Currently supports:

        - ASP/AS4, GLU/GL4              (carboxylates)
        - HIS/HID/HIE/HIP, HSD/HSE/HSP  (histidine)
        - CYS/CYM, TYR                  (thiol/phenol)
        - LYS/LYN                       (lysine ammonium)

        A cysteine whose SG participates in a disulfide (S-S) bond is **excluded**: it is
        covalently locked and cannot titrate. This is detected from the actual bond graph
        (see :meth:`_isDisulfideBonded`), so it holds even when the residue arrives under a
        plain ``CYS`` name after OpenMM's ``PDBFile`` renames ``CYX`` -> ``CYS`` on load.

        A residue at a chain end (its backbone N or C linked to no other residue, see
        :meth:`_chainEnds`) is **excluded** too, with a warning: its side-chain states are those of
        the residue inside a chain, and they would overwrite the charges of its terminal amine or
        carboxylate, leaving the residue with a non-integer charge (lysozyme's N-terminal Lys1
        carried +1.43 and +0.43 instead of +2 and +1). Its terminus may titrate (see
        :meth:`findTitratableTermini`).
        """
        titratables: List[Tuple[int, str]] = []
        ends = self._chainEnds()
        for res in self.modeller.topology.residues():
            if res.name not in TITRATABLE_NAME_MAP:
                continue
            if res.index in ends:
                warnings.warn(
                    f"Residue {res.index} ({res.name}) is at a chain end, and Protonica has no "
                    f"protonation states for the side chain of a chain-terminal residue; excluding it "
                    f"from the titratable set (its terminus may titrate, see findTitratableTermini).",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            # A disulfide-bonded cysteine is covalently locked and cannot titrate; drop it.
            if TITRATABLE_NAME_MAP[res.name] == "CYS" and self._isDisulfideBonded(res):
                warnings.warn(
                    f"Residue {res.index} ({res.name}) has a disulfide (SG-SG) bond and "
                    f"cannot titrate; excluding it from the titratable set.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            titratables.append((res.index, res.name))
        return titratables

    def findTitratableTermini(self) -> List[Tuple[int, str]]:
        """
        Identify the chain termini that the force field can titrate.

        Returns
        -------
        list of (int, str)
            ``(residueIndex, terminus)`` pairs, ``terminus`` ``"N"`` or ``"C"``, in topology order:
            every amino-acid residue whose backbone N (C) has no bond to another residue and whose
            residue type has a titratable N-terminal (C-terminal) template in the force field. A C
            terminus needs its second carboxyl oxygen (OXT, whatever it is named). Pass them, or a
            selection of them, as ``termini`` to :meth:`initializeTitrationSites`.

        Notes
        -----
        ``ff19SB-constph.xml`` titrates the N terminus of every residue type on ff19SB's N-terminal
        template (NALA, ...) and the C terminus of every one but cystine and hydroxyproline on a
        four-placement template (CALA4, ...); ``amber10-constph.xml`` titrates no terminus.
        """
        found = self._candidateTermini()
        single = sorted({i for i, _ in found if [j for j, _ in found].count(i) > 1})
        if single:
            warnings.warn(
                f"Residues {single} are one-residue chains, whose two termini cannot both titrate (a residue "
                f"carries at most one site); leaving them out.",
                UserWarning,
                stacklevel=2,
            )
        return [t for t in found if t[0] not in single]

    def _candidateTermini(self) -> List[Tuple[int, str]]:
        """Every chain terminus the force field can titrate, one-residue chains' two included."""
        found: List[Tuple[int, str]] = []
        ends = self._chainEnds()
        for res in self.modeller.topology.residues():
            for terminus in ends.get(res.index, ()):
                if terminus == "C" and not self._hasCarboxylate(res):
                    continue
                if self._terminalTemplates(res, terminus):
                    found.append((res.index, terminus))
        return found

    def _hasCarboxylate(self, residue: app.Residue) -> bool:
        """Whether the residue's backbone C has the second oxygen of a C terminus (OXT, by any name)."""
        c = next((a for a in residue.atoms() if a.name == "C"), None)
        if c is None:
            return False
        oxygens = {a.index for a in residue.atoms() if a.element is not None and a.element.symbol == "O"}
        bonded = sum(1 for a, b in self.modeller.topology.bonds()
                     if (a.index == c.index and b.index in oxygens) or (b.index == c.index and a.index in oxygens))
        return bonded >= 2

    def loadCustomHydrogen(self, xmlFile: str) -> None:
        """
        Load additional hydrogen definitions for Modeller.

        Parameters
        ----------
        xmlFile : str
            Path to a hydrogen-definition XML file.

        Notes
        -----
        This allows support for non-standard residues or ligands containing
        pH-dependent hydrogens.
        """
        app.Modeller.loadHydrogenDefinitions(xmlFile)

    def addHydrogen(self, platform: Optional[Platform] = None) -> None:
        """
        Add hydrogens using the currently loaded hydrogen-definition set.

        Parameters
        ----------
        platform : openmm.Platform, optional
            Platform for the internal minimization ``Modeller.addHydrogens`` runs. If
            omitted, OpenMM auto-selects the fastest one. Force a CPU platform when adding
            hydrogens to many structures in a loop -- thousands of short-lived GPU (OpenCL)
            contexts can exhaust the driver on some systems.

        Notes
        -----
        This method delegates to OpenMM's `Modeller.addHydrogens()` using the
        CpH force field associated with the builder.
        """
        self.modeller.addHydrogens(self.forcefield, platform=platform)

    def checkMissingHydrogen(self, verbose: bool = True) -> Dict[int, Dict[str, Any]]:
        """
        Detect missing hydrogen atoms on titratable residues.

        This routine cross-references the residue definitions in the CpH force
        field with the actual atoms present in the topology. Any hydrogen atoms
        expected in at least one protonation state but missing in the structure
        are reported.

        Parameters
        ----------
        verbose : bool, optional
            If True, print a human-readable summary.

        Returns
        -------
        dict
            Mapping from residue index to a report of missing hydrogens::

                {
                    residueIndex: {
                        'name': str,
                        'missing_hydrogen': [str, ...]
                    },
                    ...
                }

            Returns an empty dictionary if all hydrogens are present.

        Notes
        -----
        The check is conservative: if any protonation state defines a hydrogen
        with a given name, the residue is expected to contain it.
        """
        residues = list(self.modeller.topology.residues())
        missing_report = {}
        ends = self._chainEnds()

        for res in residues:
            # Resolve the constant-pH template name (the residue carrying the
            # <Protons> block) regardless of whether the topology still uses the
            # standard name (e.g. ASP) or the constant-pH name (e.g. AS4). Without
            # this, a not-yet-renamed ASP/GLU/HIS would be silently skipped because
            # the force field only defines states under AS4/GL4/HIP.
            cph_name = TITRATABLE_NAME_MAP.get(res.name, "")
            if not cph_name:
                continue  # skip non-titratable residues

            # A disulfide-bonded cysteine arrives as plain CYS (OpenMM renames CYX -> CYS) but is
            # covalently locked and cannot titrate, so findTitratableResidues excludes it. Mirror
            # that here: its thiol HG is legitimately absent, not "missing".
            if cph_name == "CYS" and self._isDisulfideBonded(res):
                continue
            # Nor is a residue at a chain end titrated, so its side chain misses nothing either.
            if res.index in ends:
                continue

            # Retrieve all protonation states for this residue from the forcefield
            states = self.forcefield.getResidueStates(cph_name)
            if not states:
                continue  # no definitions for this residue type

            # Expected hydrogen names (union of all states' atom names starting with 'H')
            expected_hs = set()
            for s in states:
                for atom in s.atoms:
                    if atom.name.startswith('H'):
                        expected_hs.add(atom.name)

            # Actual hydrogen in the current topology
            actual_hs = {a.name for a in res.atoms() if a.element.symbol == 'H'}

            # Find missing ones
            missing = sorted(expected_hs - actual_hs)
            if missing:
                missing_report[res.index] = {
                    'name': res.name,
                    'missing_hydrogen': missing
                }

        if verbose:
            if not missing_report:
                print("All titratable residues have the expected hydrogen.")
            else:
                print("Missing hydrogen detected on titratable residues:")
                for idx, info in missing_report.items():
                    print(f"  Residue {idx} ({info['name']}): missing {', '.join(info['missing_hydrogen'])}")

        return missing_report

    def checkAndFixCarboxylHydrogenOrientation(
            self,
            fix: bool = False,
            threshold: Quantity = 90.0 * angle_degree,
            verbose: bool = True
    ) -> Dict[int, Dict[str, Any]]:
        """
        Check the orientation of carboxyl dummy hydrogens (AS4/GL4 and the C termini's) and,
        optionally, rotate any proton that is in the wrong basin into the AMBER cis/trans convention.

        Each carboxyl oxygen carries two dummy protons. Using the
        ``C-C-O-H`` dihedral (see :data:`CARBOXYL_GEOMETRY`), the AMBER/tleap
        reference structures place one proton of each pair near ``0`` deg ("cis")
        and the other near ``180`` deg ("trans"):

            AS4:  OD1 -> (HD12 ~0deg, HD11 ~180deg),  OD2 -> (HD22 ~0deg, HD21 ~180deg)
            GL4:  OE1 -> (HE12 ~0deg, HE11 ~180deg),  OE2 -> (HE22 ~0deg, HE21 ~180deg)
            C terminus (CA-C-O-H):  O -> (HO2 ~0deg, HO1 ~180deg),  OXT -> (HXT2 ~0deg, HXT1 ~180deg)

        ``Modeller.addHydrogens`` places the two geminal protons stochastically, so a named
        proton can come out in the wrong basin -- either the pair is *inverted* (cis/trans
        labels swapped) or, less obviously, BOTH land in the same basin. When ``fix=True``
        each proton found in the wrong basin is rotated 180 deg about the C-O bond axis,
        flipping its dihedral to the correct basin while preserving its O-H bond length and
        C-O-H angle. Handling each proton independently corrects both failure modes -- a
        plain position swap cannot fix the same-basin case. The two basins are energetically
        degenerate in the dummy-proton model, so this only reproduces the AMBER reference
        placement; it does not change the energy.

        Apply this while the protons are still free to be repositioned. The builder runs it
        before the hydrogen relaxation, which (being a local minimizer) then preserves the
        corrected opposite-basin arrangement rather than re-splitting a same-basin one.

        Parameters
        ----------
        fix : bool, optional
            If True, rotate any proton in the wrong basin 180 deg about its C-O bond axis into the
            correct (AMBER-convention) basin. This is a rotation, not a position swap (see the
            method summary, which explains why a swap cannot fix the same-basin case).
        threshold : openmm.unit.Quantity or float, default=90 degrees
            A proton is classified "trans" if ``|dihedral| > threshold``, else "cis". A bare number
            is in radians, as OpenMM reads a bare angle. A threshold outside 0 to 180 degrees is
            refused: no dihedral's magnitude is, and a bare number above pi is most likely degrees
            given without their unit.
        verbose : bool, optional
            If True, print a per-residue report.

        Returns
        -------
        dict
            ``residueIndex -> report`` where each report has either ``{'name', 'missing'}``
            (required atoms absent) or ``{'name', 'angles_deg', 'orientation', 'target',
            'incorrect', 'reoriented'}`` (``reoriented`` lists the protons flipped basins).
        """
        threshold_deg = _thresholdInDegrees(threshold)
        pos = self.modeller.positions
        report: Dict[int, Dict[str, Any]] = {}

        for res in self.modeller.topology.residues():
            geom = CARBOXYL_GEOMETRY.get(res.name)
            if geom is None and self._hasCTerminalDummies(res):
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

            p1 = pos[atoms[c1].index]
            p2 = pos[atoms[c2].index]

            def dihedral(oxygen: str, hydrogen: str) -> float:
                """Return the C-C-O-H dihedral (deg, wrapped to (-180, 180]) for one O-H."""
                # modeller.positions elements are Vec3, but the unit-carrying Quantity
                # type is opaque to static analysis.
                # noinspection PyTypeChecker
                return _norm180(_dihedral_deg(
                    p1, p2, pos[atoms[oxygen].index], pos[atoms[hydrogen].index]))

            angles: Dict[str, float] = {}
            orientation: Dict[str, str] = {}
            target: Dict[str, str] = {}
            reoriented: List[str] = []

            for o_name, (h_cis, h_trans) in geom["oxygens"]:
                target[h_cis] = "cis"
                target[h_trans] = "trans"

                # Place each geminal dummy proton independently into its target basin. If it
                # is in the wrong basin, rotate it 180 deg about the C(2)-O bond axis: this
                # flips its C-C-O-H dihedral (cis <-> trans) while leaving the O-H bond
                # length and C-O-H angle untouched (the oxygen lies on the axis). Treating
                # each proton on its own is robust to BOTH ways stochastic addHydrogens can
                # mis-place the pair. An inverted (swapped) pair AND, unlike a position
                # swap, two protons that land in the SAME basin (a swap of two same-basin
                # positions leaves them both in that basin, so the mislabel would survive).
                for h_name, want in ((h_cis, "cis"), (h_trans, "trans")):
                    a = dihedral(o_name, h_name)
                    basin = "trans" if _near_trans(a, threshold_deg) else "cis"
                    if fix and basin != want:
                        idx = atoms[h_name].index
                        # noinspection PyTypeChecker
                        # Re-attach the length unit (nanometers) that the rotation strips.
                        pos[idx] = _rotate_about_axis(
                            pos[idx], pos[atoms[c2].index],
                            pos[atoms[o_name].index], 180.0) * nanometer
                        reoriented.append(h_name)
                        a = dihedral(o_name, h_name)
                        basin = "trans" if _near_trans(a, threshold_deg) else "cis"
                    angles[h_name] = a
                    orientation[h_name] = basin

            incorrect = [name for name in orientation if orientation[name] != target[name]]
            report[res.index] = {
                "name": res.name,
                "angles_deg": angles,
                "orientation": orientation,
                "target": target,
                "incorrect": incorrect,
                "reoriented": reoriented,
            }

        if fix:
            self.modeller.positions = pos

        if verbose:
            if not report:
                print("No AS4/GL4 or C-terminal carboxyl dummy protons found.")
            else:
                print("Carboxyl hydrogen orientation report:")
                for idx, info in report.items():
                    print(f" Residue {idx} ({info['name']}):")
                    if "missing" in info:
                        print(f"   missing atoms: {info['missing']}")
                        continue
                    print(f"   angles (deg): {info['angles_deg']}")
                    print(f"   orientation: {info['orientation']}")
                    if info["reoriented"]:
                        print(f"   reoriented: {info['reoriented']}")
                    if info["incorrect"]:
                        print(f"   incorrect: {info['incorrect']}")

        return report

    def addCarboxylSynAntiRestraints(
            self,
            system: System,
            k: float = 25.0
    ) -> CustomTorsionForce:
        """
        Add periodic torsional restraints that keep dummy carboxyl hydrogens
        trapped in their assigned cis/trans basins.

        Deprecated
        ----------
        This restraint is no longer required and is **not** part of the AMBER force
        field. With the constant-pH carboxyl impropers corrected in
        ``amber10-constph.xml``, the native AMBER bonded terms already
        (a) prevent the two geminal dummy protons from colliding (a stiff H-O-H angle) and
        (b) localize each proton via the periodicity-2 C-O-H torsion double well.
        Adding this extra ``CustomTorsionForce`` makes the potential differ
        from AMBER without adding anything the native terms do not already provide.
        Prefer correct initial placement via
        :meth:`checkAndFixCarboxylHydrogenOrientation`; keep this only for
        experimentation, not for AMBER-faithful production runs.

        Parameters
        ----------
        system : openmm.System
            System to modify (a force is added to it in place).
        k : float, default=25.0
            Force constant in kJ/mol.

        Returns
        -------
        openmm.CustomTorsionForce
            The restraint force that was added to ``system``.
        """

        warnings.warn(
            "addCarboxylSynAntiRestraints is deprecated: the corrected constant-pH "
            "impropers plus the native AMBER angle/torsion terms already prevent "
            "geminal-proton collision and localize the dummy protons. Adding this "
            "restraint diverges from the AMBER force field. See method docstring.",
            DeprecationWarning,
            stacklevel=2,
        )

        force = CustomTorsionForce(
            "k*(1 - cos(theta-theta0))"
        )

        force.addPerTorsionParameter("theta0")
        force.addPerTorsionParameter("k")

        # Targets are derived from the shared CARBOXYL_GEOMETRY so they can never drift
        # from the placement/orientation convention: the "cis" proton (~0 deg) uses
        # theta0=0 and the "trans" proton (~180 deg) uses theta0=pi. theta here is
        # OpenMM's CustomTorsionForce dihedral, which matches _dihedral_deg exactly.
        n_added = 0
        for res in self.modeller.topology.residues():
            geom = CARBOXYL_GEOMETRY.get(res.name)
            if geom is None:
                continue

            atoms = {a.name: a.index for a in res.atoms()}
            c1, c2 = geom["carbons"]
            for o_name, (h_cis, h_trans) in geom["oxygens"]:
                for h_name, theta0 in ((h_cis, 0.0), (h_trans, np.pi)):
                    quartet = (c1, c2, o_name, h_name)
                    if not all(a in atoms for a in quartet):
                        continue
                    force.addTorsion(*[atoms[a] for a in quartet], [theta0, k])
                    n_added += 1

        system.addForce(force)

        print(f"Added {n_added} cis/trans carboxyl torsional restraints.")

        return force

    def initializeTitrationSites(
            self,
            indices: List[int],
            addHydrogen: bool = True,
            autoFixH: bool = True,
            relaxHydrogens: bool = True,
            verbose: bool = False,
            platform: Optional[Platform] = None,
            termini: Optional[Sequence[Tuple[int, str]]] = None,
    ) -> List[TitrationSite]:
        """
        Initialize selected titratable residues for constant-pH simulations.

        Steps:
          1. Validate indices
          2. Rename canonical residues to CpH titratable names (e.g. ASP->AS4)
          3. Optionally add missing hydrogen
          4. Name the atoms of each selected terminus as its template does, and give a C terminus
             its four dummy carboxyl protons
          5. Optionally check & fix carboxyl hydrogen orientations
          6. Optionally relax the added hydrogens (heavy atoms frozen)
          7. Build TitrationSite metadata for each selected residue and terminus

        Parameters
        ----------
        indices : list of int
            Residue indices to activate as titratable sites (their side chains).
        addHydrogen : bool, optional, default=True
            If True, hydrogen are added automatically using the loaded force field.
        autoFixH : bool, optional, default=True
            If True, automatically check and correct orientations of carboxyl hydrogen.
        relaxHydrogens : bool, optional, default=True
            If True (and ``addHydrogen`` is True), energy-minimize the hydrogen
            positions with all heavy atoms frozen, to clean up strained bonds
            occasionally left by ``Modeller.addHydrogens`` (which places hydrogens
            stochastically and only performs a brief internal minimization -- a soft,
            freely-rotatable proton such as a thiol S-H can otherwise come out slightly
            over-stretched). No heavy atom is moved. See :meth:`_relaxHydrogens`.
        verbose : bool, optional, default=False
            If True, print progress and summary.
        platform : openmm.Platform, optional
            Platform for the internal ``addHydrogens`` minimization and the hydrogen
            relaxation. If omitted, OpenMM auto-selects for ``addHydrogens`` and the
            relaxation uses the Reference platform. Force a CPU platform when building many
            structures in a loop -- thousands of short-lived GPU (OpenCL) contexts can
            exhaust the driver on some systems.
        termini : sequence of (int, str), optional
            Chain termini to activate as titratable sites, as ``(residueIndex, "N" or "C")``
            pairs from :meth:`findTitratableTermini`. A terminus is a site of its own, after the
            side-chain sites in the returned list, named by its residue template (``"NALA"``,
            ``"CALA4"``) and looked up in the pKa and reference-energy tables by the template's
            family (``"NTERM"``, ``"CTERM_GLY"``, ...;
            :attr:`~protonica.titration_data.TitrationSite.referenceKey`). A
            residue may carry one site: not its side chain and a terminus, nor both termini.

        Returns
        -------
        List[TitrationSite]
            Metadata for activated titratable residues, then for the activated termini.

        Raises
        ------
        ValueError
            If any requested index is out of range, negative, non-integer, or duplicated;
            if it refers to a residue not recognized as titratable; if a terminus is not one
            of :meth:`findTitratableTermini` or a residue would carry two sites; or if a
            selected residue is still missing atoms its protonation states require after any
            requested hydrogen addition.
        """
        residues = list(self.modeller.topology.residues())
        titratable_dict = dict(self.titratableResidues)
        n_res = len(residues)

        # Validate the requested indices before using them to subscript `residues`.
        # (a) integer and in range -- a bad index would otherwise raise a cryptic IndexError
        #     or, if negative, silently select the wrong residue via Python's wrap-around.
        bad = [i for i in indices
               if not isinstance(i, (int, np.integer)) or i < 0 or i >= n_res]
        if bad:
            raise ValueError(
                f"Residue indices out of range for a topology with {n_res} residues: {bad}. "
                f"Indices must be integers in [0, {n_res - 1}]."
            )
        # (b) unique -- duplicates would build duplicate TitrationSites for one residue.
        duplicates = sorted({i for i in indices if list(indices).count(i) > 1})
        if duplicates:
            raise ValueError(f"Duplicate residue indices requested: {duplicates}.")

        # (c) titratable
        ends = self._chainEnds()
        at_ends = [(i, residues[i].name) for i in indices if i in ends and residues[i].name in TITRATABLE_NAME_MAP]
        if at_ends:
            raise ValueError(
                f"Cannot titrate the side chains of chain-terminal residues: {at_ends}. A residue at a "
                f"chain end has no side-chain states yet; titrate its terminus instead (termini=, see "
                f"findTitratableTermini)."
            )
        invalid = [(i, residues[i].name) for i in indices if i not in titratable_dict]
        if invalid:
            raise ValueError(
                f"Cannot activate non-titratable residues: {invalid}. "
                f"Valid residues: {self.titratableResidues}"
            )

        # (d) termini: titratable ones, each once, and one site per residue
        termini = [tuple(t) for t in (termini or [])]
        available = self._candidateTermini()
        unknown = [t for t in termini if t not in available]
        if unknown:
            no_oxt = [t for t in unknown if t[1] == "C" and isinstance(t[0], (int, np.integer))
                      and 0 <= t[0] < n_res and "C" in ends.get(t[0], ()) and not self._hasCarboxylate(residues[t[0]])]
            raise ValueError(
                f"Cannot activate termini {unknown}: not chain termini the force field titrates"
                + (f" ({no_oxt} lack the C terminus's second oxygen, OXT)" if no_oxt else "")
                + f". Titratable termini: {available}."
            )
        repeated = sorted({t for t in termini if termini.count(t) > 1})
        if repeated:
            raise ValueError(f"Duplicate termini requested: {repeated}.")
        # (a terminal residue's side chain is refused above, so only a one-residue chain can crowd)
        crowded = sorted({i for i, _ in termini if [j for j, _ in termini].count(i) > 1})
        if crowded:
            raise ValueError(
                f"Residues {crowded} would carry two titration sites, both their termini; a residue "
                f"carries at most one site."
            )

        # 1) Rename residues to canonical titratable forms. Uses the shared
        #    TITRATABLE_NAME_MAP so this is idempotent: a residue already in
        #    constant-pH form (AS4/GL4/HIP) maps to itself and is left unchanged.
        #
        #    Histidine is the exception (see HISTIDINE_CPH_NAME): renaming it to "HIP" up
        #    front would leave addHydrogens with no matching definition, so a titratable His
        #    is canonicalized to "HIS" here, its addHydrogens variant is forced to "HIP"
        #    (step 2), and it is renamed to "HIP" only once its ring protons are in place
        #    (step 2b). This recovers the second ring proton for a neutral or hydrogen-free
        #    input (e.g. straight from x-ray).
        variants: List[Optional[str]] = [None] * n_res
        histidine_indices: List[int] = []
        renamed_residues = []
        for i in indices:
            r = residues[i]
            old_name = r.name
            new_name = TITRATABLE_NAME_MAP.get(r.name, r.name)
            if new_name == HISTIDINE_CPH_NAME:
                r.name = "HIS"                       # base name the H-variant machinery keys on
                variants[i] = HISTIDINE_CPH_NAME     # force the doubly-protonated HIP variant
                histidine_indices.append(i)
            elif new_name != old_name:
                r.name = new_name
            renamed_residues.append((old_name, new_name, r.index))

        # 2) Add hydrogen (if requested). Modeller.addHydrogens rebuilds the topology,
        #    so refresh the residue list afterward. Record the atoms present beforehand
        #    (by residue index + name) so we can identify exactly which atoms were added.
        #    ``variants`` forces the doubly-protonated HIP state for every titratable
        #    histidine and leaves OpenMM's default selection (None) for all other residues.
        self._clearCarboxylProtons(termini)
        h_before = sum(1 for a in self.modeller.topology.atoms() if a.element.symbol == "H")
        atoms_before_add = {(a.residue.index, a.name) for a in self.modeller.topology.atoms()}
        if addHydrogen:
            self.modeller.addHydrogens(self.forcefield, variants=variants, platform=platform)
        h_after = sum(1 for a in self.modeller.topology.atoms() if a.element.symbol == "H")
        n_h_added = h_after - h_before
        residues = list(self.modeller.topology.residues())

        # 2b) Finalize the histidine rename to its constant-pH name now that the ring protons
        #     are present (addHydrogens rebuilt the topology, so re-address residues by index).
        for i in histidine_indices:
            residues[i].name = HISTIDINE_CPH_NAME

        # 2c) Termini: the atoms take their template's names, and a C terminus gets its four dummy
        #     carboxyl protons (which rebuilds the topology: re-address residues by index).
        terminal_templates = self._prepareTermini(termini, atoms_before_add)
        residues = list(self.modeller.topology.residues())

        # 3) Optionally check and fix carboxyl hydrogen orientations to the AMBER
        #    cis/trans convention.
        if autoFixH:
            if verbose:
                print("Checking and correcting AS4/GL4 carboxyl hydrogen orientations...")
            self.checkAndFixCarboxylHydrogenOrientation(verbose=verbose, fix=True)

        # 3b) Validation guard: each selected residue must now contain every atom its
        #     protonation states require. This converts the previously cryptic KeyError
        #     (raised when addHydrogen=False left the dummy protons absent) into a clear,
        #     actionable error, so every addHydrogen/autoFixH combination fails safely.
        for i in list(indices) + [i for i, _ in termini]:
            missing = self._missingStateAtoms(residues[i], terminal_templates.get(i))
            if missing:
                missing_heavy = [m for m in missing if not m.startswith("H")]
                missing_h = [m for m in missing if m.startswith("H")]
                if missing_heavy:
                    # Heavy atoms are never added by addHydrogens -- this is a genuinely
                    # incomplete structure, not merely absent titratable protons.
                    raise ValueError(
                        f"Residue {residues[i].index} ({residues[i].name}) is missing heavy "
                        f"atoms required by its protonation states: {missing_heavy}. Heavy "
                        f"atoms cannot be added by addHydrogens; supply a complete structure "
                        f"for this residue."
                        + (f" (Titratable protons are also absent: {missing_h}.)"
                           if missing_h else "")
                    )
                raise ValueError(
                    f"Residue {residues[i].index} ({residues[i].name}) is missing titratable "
                    f"protons required by its protonation states: {missing_h}. Call "
                    f"initializeTitrationSites(..., addHydrogen=True) (the default) so they "
                    f"are added, or supply a structure that already contains them."
                )

        # 3c) If the caller skipped the orientation fix, still *check* orientation and warn
        #     about any dummy proton left in the wrong cis/trans basin -- the labels from
        #     stochastic addHydrogens are otherwise non-deterministic.
        if not autoFixH:
            check = self.checkAndFixCarboxylHydrogenOrientation(verbose=False, fix=False)
            selected = set(indices) | {i for i, terminus in termini if terminus == "C"}
            mislabeled = {idx: info["incorrect"] for idx, info in check.items()
                          if idx in selected and info.get("incorrect")}
            if mislabeled:
                warnings.warn(
                    f"Carboxyl dummy protons are not in the AMBER cis/trans convention for "
                    f"residues {mislabeled} (autoFixH=False); their orientation labels may "
                    f"be inconsistent with the reference. Pass autoFixH=True to correct them.",
                    UserWarning,
                    stacklevel=2,
                )

        # 3d) Relax ONLY the hydrogens we just added (everything else frozen) to clean up
        #     any strained bonds left by Modeller's stochastic placement. Pre-existing,
        #     user-provided coordinates are left untouched.
        if addHydrogen and relaxHydrogens:
            added_indices = [a.index for a in self.modeller.topology.atoms()
                             if (a.residue.index, a.name) not in atoms_before_add]
            if added_indices:
                try:
                    self._relaxHydrogens(added_indices, platform=platform)
                except Exception as exc:  # pragma: no cover - depends on force-field coverage
                    warnings.warn(
                        f"Hydrogen relaxation was skipped ({type(exc).__name__}: {exc}); "
                        f"using Modeller's placement unchanged.",
                        UserWarning,
                        stacklevel=2,
                    )

        # 4) Build TitrationSite metadata aligned to current topology
        titrationSites = [self._buildTitrationSite(residues[i]) for i in indices]
        titrationSites += [self._buildTitrationSite(residues[i], terminal_templates[i]) for i, _ in termini]

        # 5) Verbose output
        if verbose:
            print("Activated titratable residues:")
            for old, new, idx in renamed_residues:
                print(f"  Residue {idx}: {old} -> {new}")
            for i, terminus in termini:
                print(f"  Residue {i}: {terminus} terminus -> {terminal_templates[i]}")
            if addHydrogen:
                print(f"Added {n_h_added} hydrogen atoms.")
            if autoFixH:
                print("AS4/GL4 carboxyl hydrogen orientations checked and corrected where necessary.")

        return titrationSites

    def getTopology(self) -> app.Topology:
        """
        Return the prepared topology (with any added/oriented titratable hydrogens).

        Returns
        -------
        openmm.app.Topology
            The current Modeller topology, ready to hand to ``ForceField.createSystem``.
        """
        return self.modeller.topology

    def getPositions(self) -> Sequence[Vec3]:
        """
        Return the prepared atomic positions, aligned with :meth:`getTopology`.

        Returns
        -------
        sequence of openmm.Vec3
            The current Modeller positions (including any added/oriented hydrogens).
        """
        return self.modeller.positions

    def writePDB(self, path: str) -> None:
        """
        Write the current prepared structure (topology + positions, including any
        added/oriented titratable hydrogens) to a PDB file.

        Useful for external structural validation, e.g. loading the constant-pH
        structure alongside the AMBER/tleap reference in a molecular viewer.

        Parameters
        ----------
        path : str
            Output PDB file path.
        """
        with open(path, "w") as handle:
            app.PDBFile.writeFile(self.modeller.topology, self.modeller.positions, handle)

    # -----------------------
    # Internal API (_camelCase)
    # -----------------------
    def _relaxHydrogens(
            self,
            mobile_indices: Sequence[int],
            tolerance: float = 0.1,
            max_iterations: int = 200,
            platform: Optional[Platform] = None,
    ) -> None:
        """
        Energy-minimize the positions of ``mobile_indices`` with every other atom frozen.

        ``Modeller.addHydrogens`` places hydrogens at random initial positions and then
        performs only a brief internal minimization, which occasionally leaves a soft,
        freely-rotatable proton (e.g. a thiol S-H or phenol O-H) at a slightly strained
        bond length. This routine builds the constant-pH system, freezes every atom that
        is *not* in ``mobile_indices`` (by setting its mass to zero), and minimizes --
        deterministically relaxing just the requested atoms to the force-field geometry
        without moving anything else. Passing only the freshly added hydrogens leaves all
        user-provided coordinates (heavy atoms and pre-existing hydrogens) untouched.

        Parameters
        ----------
        mobile_indices : sequence of int
            Topology indices of the atoms allowed to move (typically the added hydrogens).
        tolerance : float, optional
            Energy-gradient tolerance (kJ/mol/nm) passed to the local minimizer.
        max_iterations : int, optional
            Maximum number of minimization iterations.
        platform : openmm.Platform, optional
            Platform for the minimization Context. Defaults to the Reference platform,
            which avoids the GPU entirely (safe for tight build loops).

        Notes
        -----
        Requires that the whole structure be parameterizable by the force field
        (``createSystem`` must succeed). Callers that cannot guarantee this should catch
        exceptions and fall back to the un-relaxed placement.
        """
        mobile = set(mobile_indices)
        system = self.forcefield.createSystem(self.modeller.topology)
        for atom in self.modeller.topology.atoms():
            if atom.index not in mobile:
                system.setParticleMass(atom.index, 0.0)  # freeze everything else

        # Timestep is irrelevant (we only minimize, never integrate); 0.001 ps = 1 fs.
        integrator = VerletIntegrator(0.001)
        plat = platform if platform is not None else Platform.getPlatformByName("Reference")
        context = Context(system, integrator, plat)
        context.setPositions(self.modeller.positions)
        LocalEnergyMinimizer.minimize(context, tolerance, max_iterations)
        self.modeller.positions = context.getState(getPositions=True).getPositions()
        del context, integrator

    def _isDisulfideBonded(self, residue: app.Residue) -> bool:
        """
        Return True if `residue` is a cysteine whose SG participates in a disulfide bond.

        The disulfide is detected structurally, from the topology's bond graph: the
        residue's ``SG`` sulfur being bonded to an ``SG`` in a *different* residue. Such a
        cysteine is covalently locked and cannot titrate, so :meth:`findTitratableResidues`
        excludes it -- even when it arrives as a plain ``CYS`` (OpenMM's ``PDBFile`` renames
        the conventional ``CYX`` disulfide name to ``CYS`` on load).

        Parameters
        ----------
        residue : openmm.app.Residue
            The residue to test.

        Returns
        -------
        bool
            True if an SG-SG bond links this residue's SG to another residue's SG.
        """
        sg_atoms = [a for a in residue.atoms() if a.name == "SG"]
        if not sg_atoms:
            return False
        sg_index = sg_atoms[0].index
        for bond in self.modeller.topology.bonds():
            a1, a2 = bond[0], bond[1]
            if a1.name == "SG" and a2.name == "SG":
                if (a1.index == sg_index and a2.residue.index != residue.index) or \
                   (a2.index == sg_index and a1.residue.index != residue.index):
                    return True
        return False

    def _chainEnds(self) -> Dict[int, Tuple[str, ...]]:
        """
        ``{residue index: ("N",), ("C",) or ("N", "C")}`` for the amino-acid residues (those with N,
        CA and C) whose backbone N or C is linked to no other residue: not bonded to an atom of another
        residue, and either carrying what only a terminus has (a second oxygen on C, two or more
        protons on N) or, for a topology that lacks the bond (a structure whose residue names PDBFile
        does not know, read without CONECT records), not within a bond length of the C or N of the
        residue before or after it in the chain. The terminal atoms decide for two chain ends that
        face each other in one chain without a bond, as AmberPrmtopFile puts every residue in one chain.
        """
        linked = set()
        neighbours: Dict[int, List[Any]] = {}
        for bond in self.modeller.topology.bonds():
            if bond[0].residue.index != bond[1].residue.index:
                linked.update((bond[0].index, bond[1].index))
            neighbours.setdefault(bond[0].index, []).append(bond[1])
            neighbours.setdefault(bond[1].index, []).append(bond[0])

        def terminal(atom_index, symbol):
            return sum(1 for p in neighbours.get(atom_index, ())
                       if p.element is not None and p.element.symbol == symbol) >= 2
        positions = self.modeller.getPositions().value_in_unit(nanometer)

        def close(a, b):
            return a is not None and b is not None and \
                float(np.linalg.norm(np.array(positions[a], float) - np.array(positions[b], float))) < _PEPTIDE_BOND_NM

        ends: Dict[int, Tuple[str, ...]] = {}
        for chain in self.modeller.topology.chains():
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

    def _terminalTemplates(self, residue: app.Residue, terminus: str) -> List[str]:
        """The force field's titratable templates the residue may take at this chain end."""
        types = _TERMINAL_RESIDUE_TYPES.get(residue.name, (residue.name,))
        if residue.name in ("CYS", "CYX") and self._isDisulfideBonded(residue):
            types = ("CYX",)
        names = [("N" + t) if terminus == "N" else ("C" + t + "4") for t in types]
        return [n for n in names if n in self.forcefield.protonationStates]

    def _restoreCTerminalDummyBonds(self) -> None:
        """
        Bond each C terminus's dummy carboxyl protons to their oxygens where the topology lacks it, as in a
        structure this builder wrote, read back with PDBFile: PDBFile bonds a standard residue's atoms by
        their names, and writes no CONECT records for them.
        """
        topology = self.modeller.topology
        existing = {frozenset((a.index, b.index)) for a, b in topology.bonds()}
        for residue in topology.residues():
            if not self._hasCTerminalDummies(residue):
                continue
            atoms = {a.name: a for a in residue.atoms()}
            for oxygen, protons in C_TERMINAL_GEOMETRY["oxygens"]:
                for proton in protons:
                    if frozenset((atoms[oxygen].index, atoms[proton].index)) not in existing:
                        topology.addBond(atoms[oxygen], atoms[proton])

    @staticmethod
    def _hasCTerminalDummies(residue: app.Residue) -> bool:
        """Whether the residue carries the C terminus's four dummy carboxyl protons."""
        names = {a.name for a in residue.atoms()}
        return {"HO1", "HO2", "HXT1", "HXT2"} <= names and {"CA", "C", "O", "OXT"} <= names

    def _prepareTermini(self, termini: Sequence[Tuple[int, str]], atoms_before: set) -> Dict[int, str]:
        """
        Name each terminus's atoms as the template OpenMM matches it to and return ``{residue index:
        titratable template}``; a C terminus gets the four dummy carboxyl protons of its four-placement
        template, unless it already has them. ``atoms_before`` (``(residue index, atom name)`` of the
        atoms present before this build) is updated with the new names, so that renamed atoms do not
        count as added.
        """
        if not termini:
            return {}
        topology = self.modeller.topology
        bonded = self.forcefield._buildBondedToAtomList(topology)
        residues = list(topology.residues())
        positions = self.modeller.getPositions().value_in_unit(nanometer)
        templates: Dict[int, str] = {}
        additions: Dict[int, List[Tuple[str, str, np.ndarray]]] = {}
        for index, terminus in termini:
            residue = residues[index]
            candidates = self._terminalTemplates(residue, terminus)
            template, matches = self.forcefield._getResidueTemplateMatches(residue, bonded)
            if matches is None:
                raise ValueError(
                    f"Residue {index} ({residue.name}): no template of the force field matches it as a "
                    f"chain terminus; add its hydrogens (addHydrogen=True) or supply a complete structure.")
            if template.name in self.forcefield.protonationStates:
                site_template = template.name           # NX, or a C terminus that has its dummies
            else:
                site_template = template.name + "4"     # CX: its four-placement template
            if site_template not in candidates:
                raise ValueError(
                    f"Residue {index} ({residue.name}) matches the template {template.name}, which has "
                    f"no titratable {terminus} terminus (expected one of {candidates}).")
            for atom, k in zip(residue.atoms(), matches):
                new = template.atoms[k].name
                if (index, atom.name) in atoms_before:
                    atoms_before.add((index, new))
                atom.name = new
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
                        # platform loses some of its neighbours
                        xyz = np.round(xyz, 6) + 0.0
                        additions.setdefault(index, []).append((name, oxygen, xyz))
        if additions:
            self._insertHydrogens(additions)
        return templates

    def _clearCarboxylProtons(self, termini: Sequence[Tuple[int, str]]) -> None:
        """
        Remove the protons on each selected C terminus's carboxyl oxygens unless they are its four dummies
        (an acid proton HXT, as a neutral C terminus may arrive): no template matches such a residue, and
        the dummies take their place. Remove too the dummies of a C terminus that is not selected.
        """
        bonded = {a.index: set() for a in self.modeller.topology.atoms()}
        for a, b in self.modeller.topology.bonds():
            bonded[a.index].add(b.index)
            bonded[b.index].add(a.index)
        residues = list(self.modeller.topology.residues())
        removals = []
        for index, terminus in termini:
            residue = residues[index]
            if terminus != "C" or self._hasCTerminalDummies(residue):
                continue
            carbon = next(a for a in residue.atoms() if a.name == "C")
            oxygens = {a.index for a in residue.atoms() if a.element is not None and a.element.symbol == "O"
                       and a.index in bonded[carbon.index]}          # O and OXT, whatever their names
            removals += [a for a in residue.atoms() if a.element is not None and a.element.symbol == "H"
                         and bonded[a.index] & oxygens]
        # a C terminus not selected keeps no dummies: with them it would take the four-placement
        # template, not ff19SB's own (a structure written by this builder, read back)
        selected = {i for i, terminus in termini if terminus == "C"}
        unselected = [r for r in residues if r.index not in selected and self._hasCTerminalDummies(r)]
        if unselected:
            warnings.warn(
                f"Residues {[r.index for r in unselected]} carry a titratable C terminus's dummy protons but "
                f"their termini are not titrated; removing the dummies, so that the residues take their "
                f"force field's own C-terminal templates.",
                UserWarning,
                stacklevel=3,
            )
            removals += [a for r in unselected for a in r.atoms() if a.name in ("HO1", "HO2", "HXT1", "HXT2")]
        if removals:
            self.modeller.delete(removals)

    def _insertHydrogens(self, additions: Dict[int, List[Tuple[str, str, np.ndarray]]]) -> None:
        """
        Insert hydrogens into residues of the working structure, ``{residue index: [(name, parent atom
        name, position in nm)]}``, each right after its parent in the residue and bonded to it. The
        topology is rebuilt with its chains, residue ids, insertion codes, bonds and box.
        """
        old = self.modeller.topology
        positions = self.modeller.getPositions().value_in_unit(nanometer)
        topology = app.Topology()
        topology.setPeriodicBoxVectors(old.getPeriodicBoxVectors())
        new_atom = {}
        new_positions = []
        new_bonds = []
        hydrogen = app.element.hydrogen
        for chain in old.chains():
            new_chain = topology.addChain(chain.id)
            for residue in chain.residues():
                new_residue = topology.addResidue(residue.name, new_chain, residue.id, residue.insertionCode)
                after = {}
                for name, parent, xyz in additions.get(residue.index, []):
                    after.setdefault(parent, []).append((name, xyz))
                for atom in residue.atoms():
                    new_atom[atom.index] = topology.addAtom(atom.name, atom.element, new_residue, atom.id,
                                                            getattr(atom, "formalCharge", None))
                    new_positions.append(Vec3(*(float(v) for v in _as_array(positions[atom.index]))))
                    for name, xyz in after.get(atom.name, []):
                        h = topology.addAtom(name, hydrogen, new_residue)
                        new_positions.append(Vec3(*(float(v) for v in xyz)))
                        new_bonds.append((new_atom[atom.index], h))
        for bond in old.bonds():
            topology.addBond(new_atom[bond[0].index], new_atom[bond[1].index], bond.type, bond.order)
        for a, b in new_bonds:
            topology.addBond(a, b)
        self.modeller.topology = topology
        self.modeller.positions = new_positions * nanometer

    def _missingStateAtoms(self, residue: app.Residue, template: Optional[str] = None) -> List[str]:
        """
        Return the atom names required by a residue's protonation states but absent
        from the current topology.

        Resolves the residue to its constant-pH template name (via
        :data:`TITRATABLE_NAME_MAP`, or ``template`` for a terminus) so it works regardless of
        whether the residue has already been renamed. Returns an empty list for non-titratable
        residues.
        """
        cph_name = template or TITRATABLE_NAME_MAP.get(residue.name, "")
        states = self.forcefield.getResidueStates(cph_name)
        required = {atom.name for state in states for atom in state.atoms}
        present = {a.name for a in residue.atoms()}
        return sorted(required - present)

    def _buildTitrationSite(self, residue: app.Residue, template: Optional[str] = None) -> TitrationSite:
        """
        Construct a single :class:`TitrationSite` from a residue in the Modeller topology.

        The residue's protonation states are looked up in the force field, which returns a
        fresh deep copy on every call, and each state atom is then bound to its concrete
        topology index on that copy. The copy is what stops two sites of the same type (two
        ASP, say) from aliasing one another's atom indices.

        Parameters
        ----------
        residue : openmm.app.Residue
            The (already renamed) titratable residue to build a site for. Its name must
            match a residue that carries a ``<Protons>`` block in the force field.
        template : str, optional
            The residue template whose states the site takes, if not the residue's name (a
            terminus: ``"NALA"``, ``"CALA4"``, ...). The site is named after it and takes its family.

        Returns
        -------
        TitrationSite
            Fully populated titration site: the residue index/name, its protonation
            states, and per-state atoms with topology indices, charges and LJ parameters.

        Raises
        ------
        ValueError
            If the residue has no protonation states in the force field, or if a state
            references an atom that is absent from the topology (e.g. a dummy proton that
            was never added).
        """
        # getResidueStates deep-copies per call, so binding topology indices onto these states
        # below cannot reach the force field or any site built earlier: each site owns its own.
        name = template or residue.name
        states: List[ProtonationState] = self.forcefield.getResidueStates(name)
        if len(states) == 0:
            raise ValueError(f"No protonation states found for residue '{name}'.")

        # Map atom name -> Atom
        residue_atoms = {a.name: a for a in residue.atoms()}

        # Assign index for each atom in the states based on the current topology
        for state in states:
            # Build the per-state atom list in canonical order
            for atom in state.atoms:
                if atom.name not in residue_atoms:
                    raise ValueError(
                        f"Residue {residue.index} ('{name}') is missing atom "
                        f"'{atom.name}' required by its protonation states. If this is a "
                        f"titratable dummy proton, build the site with addHydrogen=True "
                        f"or supply a fully-protonated structure; otherwise the residue "
                        f"template and the XML <Protons> block are inconsistent."
                    )
                atom.index = residue_atoms[atom.name].index


        # Return TitrationSite metadata
        return TitrationSite(
            residueIndex=residue.index,
            residueName=name,
            protonationStates=states,
            currentState=0,
            family=self.forcefield.getResidueFamily(name),
        )

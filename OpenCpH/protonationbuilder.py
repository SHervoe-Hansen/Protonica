"""
protonationbuilder.py: Provides the ProtonationBuilder class to add missing
hydrogens for titratable residues in peptides, proteins, and other molecules.

This software is part of the Protonia project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi

Institution: Osaka University
Funding: [Include funding source here]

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

# -----------------------------------------------------------------------------
# TODO (High priority)
#  - Add support for titration of C-terminal and N-terminal residues.
#    This affects:
#      * residue detection (findTitratableResidues)
#      * renaming and hydrogen addition logic (initializeTitrationSites)
#      * carboxyl hydrogen orientation rules (checkCarboxylHydrogenOrientation)
# -----------------------------------------------------------------------------

import copy
import importlib.resources as pkg_resources
import warnings
from typing import Dict, List, Optional, Sequence, Tuple, Any
import numpy as np
from openmm import (
    app, Vec3, System, CustomTorsionForce,
    Context, VerletIntegrator, Platform, LocalEnergyMinimizer,
)
from math import degrees, atan2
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
    # aspartate / glutamate carboxylates. ASP/GLU (and the constant-pH AS4/GL4) use the
    # 5-state syn/anti dummy-proton model. ASH/GLH -- the protonated (neutral) acid names --
    # map to their own 2-state single-real-proton templates defined in the XML.
    "ASP": "AS4", "AS4": "AS4", "ASH": "ASH",
    "GLU": "GL4", "GL4": "GL4", "GLH": "GLH",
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


def _norm180(angle: float) -> float:
    """Wrap an angle in degrees to the half-open interval (-180, 180]."""
    return ((angle + 180.0) % 360.0) - 180.0


def _near_trans(angle: float, threshold_deg: float = 90.0) -> bool:
    """True if the (wrapped) dihedral is closer to 180 deg than to 0 deg."""
    return abs(_norm180(angle)) > threshold_deg


# -------------------------
# Internal helper functions
# -------------------------
def _vec(a: Vec3, b: Vec3) -> np.ndarray:
    """
    Return the vector from point `a` to point `b` as a NumPy array.

    Parameters
    ----------
    a : openmm.Vec3
        Starting point.
    b : openmm.Vec3
        Ending point.

    Returns
    -------
    numpy.ndarray, shape (3,)
        The Cartesian vector `b - a` in nanometers.
    """
    return np.array([b.x - a.x, b.y - a.y, b.z - a.z])


def _dihedral_deg(p1: Vec3, p2: Vec3, p3: Vec3, p4: Vec3) -> float:
    """
    Compute a dihedral angle in degrees defined by four points.

    The angle is computed using the standard geometric definition of the
    torsion around the bond connecting points `p2`–`p3`.

    Parameters
    ----------
    p1, p2, p3, p4 : openmm.Vec3
        Four points defining the dihedral angle.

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
    cph_ff : CpHForceField
        Constant-pH force field that defines available protonation states and
        atom-level charge/LJ parameters.
    hydrodef_xml : str, optional
        XML file providing hydrogen-addition definitions. If omitted, a bundled
        default (``carboxylprotons.xml``) is used.

    Attributes
    ----------
    forcefield : CpHForceField
        The constant-pH force field supplied at construction.
    modeller : openmm.app.Modeller
        The working structure; mutated in place as residues are renamed, hydrogens are
        added, and orientations are corrected.
    titratable_residues : list of (int, str)
        ``(residue_index, residue_name)`` pairs discovered in the input topology.
    """

    def __init__(self, pdb: app.PDBFile, cph_ff: CpHForceField, hydrodef_xml: Optional[str] = None) -> None:
        """
        Initialize a ProtonationBuilder for constant-pH preparation.

        Parameters
        ----------
        pdb : openmm.app.PDBFile
            Input structure containing a Topology and coordinate set.
        cph_ff : CpHForceField
            Constant-pH force field providing residue-specific protonation data.
        hydrodef_xml : str, optional
            Path to an XML file containing hydrogen-addition rules.
            If omitted, the package-bundled `carboxylprotons.xml` is used.

        Notes
        -----
        The Modeller instance is internally stored and will be modified as
        residues are renamed, hydrogen atoms are added, and orientations are fixed.
        """
        self.forcefield = cph_ff
        self.modeller = app.Modeller(pdb.topology, pdb.positions)

        # Load hydrogen-definitions XML (package fallback if not provided)
        if hydrodef_xml is None:
            with pkg_resources.path("package_name.data", "carboxylprotons.xml") as xml_path:
                hydrodef_xml = str(xml_path)

        app.Modeller.loadHydrogenDefinitions(hydrodef_xml)
        # titratable_residues is a list of (index, name) discovered in topology
        self.titratable_residues = self.findTitratableResidues()

    # -----------------------
    # Public API (camelCase)
    # -----------------------
    def findTitratableResidues(self) -> List[Tuple[int, str]]:
        """
        Identify all residues in the topology that can be titrated.

        Returns
        -------
        list of (int, str)
            List of (residue_index, residue_name) pairs for residues that
            the CpH workflow recognizes as titratable.

        Notes
        -----
        Recognizes the residue names emitted by the common preparation pipelines -- plain
        PDB (standard names), AMBER/tleap (constant-pH names) and CHARMM/CHARMM-GUI -- via
        :data:`TITRATABLE_NAME_MAP`. Currently supports:

        - ASP/AS4/ASH, GLU/GL4/GLH      (carboxylates; ASH/GLH keep their own template)
        - HIS/HID/HIE/HIP, HSD/HSE/HSP  (histidine)
        - CYS/CYM, TYR                  (thiol/phenol)
        - LYS/LYN                       (lysine ammonium)

        A cysteine whose SG participates in a disulfide (S-S) bond is **excluded**: it is
        covalently locked and cannot titrate. This is detected from the actual bond graph
        (see :meth:`_isDisulfideBonded`), so it holds even when the residue arrives under a
        plain ``CYS`` name after OpenMM's ``PDBFile`` renames ``CYX`` -> ``CYS`` on load.
        """
        titratables: List[Tuple[int, str]] = []
        for res in self.modeller.topology.residues():
            if res.name not in TITRATABLE_NAME_MAP:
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

    def loadCustomHydrogen(self, xml_file: str) -> None:
        """
        Load additional hydrogen definitions for Modeller.

        Parameters
        ----------
        xml_file : str
            Path to a hydrogen-definition XML file.

        Notes
        -----
        This allows support for non-standard residues or ligands containing
        pH-dependent hydrogens.
        """
        app.Modeller.loadHydrogenDefinitions(xml_file)

    def addHydrogen(self) -> None:
        """
        Add hydrogens using the currently loaded hydrogen-definition set.

        Notes
        -----
        This method delegates to OpenMM's `Modeller.addHydrogens()` using the
        CpH force field associated with the builder.
        """
        self.modeller.addHydrogens(self.forcefield)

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
                    residue_index: {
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

        for res in residues:
            # Resolve the constant-pH template name (the residue carrying the
            # <Protons> block) regardless of whether the topology still uses the
            # standard name (e.g. ASP) or the constant-pH name (e.g. AS4). Without
            # this, a not-yet-renamed ASP/GLU/HIS would be silently skipped because
            # the force field only defines states under AS4/GL4/HIP.
            cph_name = TITRATABLE_NAME_MAP.get(res.name, "")
            if not cph_name:
                continue  # skip non-titratable residues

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
            threshold_deg: float = 90.0,
            verbose: bool = True
    ) -> Dict[int, Dict[str, Any]]:
        """
        Check the orientation of carboxyl dummy hydrogens (AS4/GL4) and, optionally,
        fix an inverted pair by swapping their POSITIONS ONLY (never their identities).

        Each carboxyl oxygen carries two dummy protons. Using the
        ``C-C-O-H`` dihedral (see :data:`CARBOXYL_GEOMETRY`), the AMBER/tleap
        reference structures place one proton of each pair near ``0`` deg ("cis")
        and the other near ``180`` deg ("trans"):

            AS4:  OD1 -> (HD12 ~0deg, HD11 ~180deg),  OD2 -> (HD22 ~0deg, HD21 ~180deg)
            GL4:  OE1 -> (HE12 ~0deg, HE11 ~180deg),  OE2 -> (HE22 ~0deg, HE21 ~180deg)

        Because :meth:`addHydrogens` places the two geminal protons stochastically,
        their *labels* may come out inverted (the "cis" proton sitting in the trans
        basin and vice versa). When ``fix=True`` this method swaps the two positions
        so each named proton ends up in the AMBER-convention basin. The two positions
        are energetically degenerate in the dummy-proton model, so this is a pure
        relabeling that reproduces the AMBER reference placement.

        Parameters
        ----------
        fix : bool, optional
            If True, swap inverted proton pairs in place.
        threshold_deg : float, optional
            A proton is classified "trans" if ``|dihedral| > threshold_deg``, else "cis".
        verbose : bool, optional
            If True, print a per-residue report.

        Returns
        -------
        dict
            ``residue_index -> report`` where each report has either ``{'name', 'missing'}``
            (required atoms absent) or ``{'name', 'angles_deg', 'orientation', 'target',
            'incorrect', 'swapped'}``.
        """
        pos = self.modeller.positions
        report: Dict[int, Dict[str, Any]] = {}

        for res in self.modeller.topology.residues():
            geom = CARBOXYL_GEOMETRY.get(res.name)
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
                # modeller.positions elements are Vec3, but the unit-carrying Quantity
                # type is opaque to static analysis.
                # noinspection PyTypeChecker
                return _norm180(_dihedral_deg(
                    p1, p2, pos[atoms[oxygen].index], pos[atoms[hydrogen].index]))

            angles: Dict[str, float] = {}
            orientation: Dict[str, str] = {}
            target: Dict[str, str] = {}
            swapped: List[Tuple[str, str]] = []

            for o_name, (h_cis, h_trans) in geom["oxygens"]:
                target[h_cis] = "cis"
                target[h_trans] = "trans"

                a_cis = dihedral(o_name, h_cis)
                a_trans = dihedral(o_name, h_trans)

                # Inverted := the "cis" proton sits in the trans basin AND the
                # "trans" proton sits in the cis basin. A position swap then fixes both.
                inverted = _near_trans(a_cis, threshold_deg) and not _near_trans(a_trans, threshold_deg)
                if fix and inverted:
                    i_cis, i_trans = atoms[h_cis].index, atoms[h_trans].index
                    pos[i_cis], pos[i_trans] = pos[i_trans], pos[i_cis]
                    swapped.append((h_cis, h_trans))
                    a_cis = dihedral(o_name, h_cis)
                    a_trans = dihedral(o_name, h_trans)

                angles[h_cis], angles[h_trans] = a_cis, a_trans
                orientation[h_cis] = "trans" if _near_trans(a_cis, threshold_deg) else "cis"
                orientation[h_trans] = "trans" if _near_trans(a_trans, threshold_deg) else "cis"

            incorrect = [name for name in orientation if orientation[name] != target[name]]
            report[res.index] = {
                "name": res.name,
                "angles_deg": angles,
                "orientation": orientation,
                "target": target,
                "incorrect": incorrect,
                "swapped": swapped,
            }

        if fix:
            self.modeller.positions = pos

        if verbose:
            if not report:
                print("No AS4/GL4 carboxyl residues found.")
            else:
                print("Carboxyl hydrogen orientation report:")
                for idx, info in report.items():
                    print(f" Residue {idx} ({info['name']}):")
                    if "missing" in info:
                        print(f"   missing atoms: {info['missing']}")
                        continue
                    print(f"   angles (deg): {info['angles_deg']}")
                    print(f"   orientation: {info['orientation']}")
                    if info["swapped"]:
                        print(f"   swapped: {info['swapped']}")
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
            add_hydrogen: bool = True,
            auto_fix_h: bool = True,
            relax_hydrogens: bool = True,
            verbose: bool = False
    ) -> List[TitrationSite]:
        """
        Initialize selected titratable residues for constant-pH simulations.

        Steps:
          1. Validate indices
          2. Rename canonical residues to CpH titratable names (e.g. ASP->AS4)
          3. Optionally add missing hydrogen
          4. Optionally check & fix carboxyl hydrogen orientations
          5. Optionally relax the added hydrogens (heavy atoms frozen)
          6. Build TitrationSite metadata for each selected residue

        Parameters
        ----------
        indices : list of int
            Residue indices to activate as titratable sites.
        add_hydrogen : bool, optional, default=True
            If True, hydrogen are added automatically using the loaded force field.
        auto_fix_h : bool, optional, default=True
            If True, automatically check and correct orientations of carboxyl hydrogen.
        relax_hydrogens : bool, optional, default=True
            If True (and ``add_hydrogen`` is True), energy-minimize the hydrogen
            positions with all heavy atoms frozen, to clean up strained bonds
            occasionally left by ``Modeller.addHydrogens`` (which places hydrogens
            stochastically and only performs a brief internal minimization -- a soft,
            freely-rotatable proton such as a thiol S-H can otherwise come out slightly
            over-stretched). No heavy atom is moved. See :meth:`_relaxHydrogens`.
        verbose : bool, optional, default=False
            If True, print progress and summary.

        Returns
        -------
        List[TitrationSite]
            Metadata for activated titratable residues.

        Raises
        ------
        ValueError
            If any requested index is out of range, negative, non-integer, or duplicated;
            if it refers to a residue not recognized as titratable; or if a selected
            residue is still missing atoms its protonation states require after any
            requested hydrogen addition.
        """
        residues = list(self.modeller.topology.residues())
        titratable_dict = dict(self.titratable_residues)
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
        invalid = [(i, residues[i].name) for i in indices if i not in titratable_dict]
        if invalid:
            raise ValueError(
                f"Cannot activate non-titratable residues: {invalid}. "
                f"Valid residues: {self.titratable_residues}"
            )

        # 1) Rename residues to canonical titratable forms. Uses the shared
        #    TITRATABLE_NAME_MAP so this is idempotent: a residue already in
        #    constant-pH form (AS4/GL4/HIP) maps to itself and is left unchanged.
        renamed_residues = []
        for i in indices:
            r = residues[i]
            old_name = r.name
            new_name = TITRATABLE_NAME_MAP.get(r.name, r.name)
            if new_name != old_name:
                r.name = new_name
            renamed_residues.append((old_name, r.name, r.index))

        # 2) Add hydrogen (if requested). Modeller.addHydrogens rebuilds the topology,
        #    so refresh the residue list afterward. Record the atoms present beforehand
        #    (by residue index + name) so we can identify exactly which atoms were added.
        h_before = sum(1 for a in self.modeller.topology.atoms() if a.element.symbol == "H")
        atoms_before_add = {(a.residue.index, a.name) for a in self.modeller.topology.atoms()}
        if add_hydrogen:
            self.modeller.addHydrogens(self.forcefield)
        h_after = sum(1 for a in self.modeller.topology.atoms() if a.element.symbol == "H")
        n_h_added = h_after - h_before
        residues = list(self.modeller.topology.residues())

        # 3) Optionally check and fix carboxyl hydrogen orientations to the AMBER
        #    cis/trans convention.
        if auto_fix_h:
            if verbose:
                print("Checking and correcting AS4/GL4 carboxyl hydrogen orientations...")
            self.checkAndFixCarboxylHydrogenOrientation(verbose=verbose, fix=True)

        # 3b) Validation guard: each selected residue must now contain every atom its
        #     protonation states require. This converts the previously cryptic KeyError
        #     (raised when add_hydrogen=False left the dummy protons absent) into a clear,
        #     actionable error, so every add_hydrogen/auto_fix_h combination fails safely.
        for i in indices:
            missing = self._missingStateAtoms(residues[i])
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
                    f"initializeTitrationSites(..., add_hydrogen=True) (the default) so they "
                    f"are added, or supply a structure that already contains them."
                )

        # 3c) If the caller skipped the orientation fix, still *check* orientation and warn
        #     about any dummy proton left in the wrong cis/trans basin -- the labels from
        #     stochastic addHydrogens are otherwise non-deterministic.
        if not auto_fix_h:
            check = self.checkAndFixCarboxylHydrogenOrientation(verbose=False, fix=False)
            mislabeled = {idx: info["incorrect"] for idx, info in check.items()
                          if idx in indices and info.get("incorrect")}
            if mislabeled:
                warnings.warn(
                    f"Carboxyl dummy protons are not in the AMBER cis/trans convention for "
                    f"residues {mislabeled} (auto_fix_h=False); their orientation labels may "
                    f"be inconsistent with the reference. Pass auto_fix_h=True to correct them.",
                    UserWarning,
                    stacklevel=2,
                )

        # 3d) Relax ONLY the hydrogens we just added (everything else frozen) to clean up
        #     any strained bonds left by Modeller's stochastic placement. Pre-existing,
        #     user-provided coordinates are left untouched.
        if add_hydrogen and relax_hydrogens:
            added_indices = [a.index for a in self.modeller.topology.atoms()
                             if (a.residue.index, a.name) not in atoms_before_add]
            if added_indices:
                try:
                    self._relaxHydrogens(added_indices)
                except Exception as exc:  # pragma: no cover - depends on force-field coverage
                    warnings.warn(
                        f"Hydrogen relaxation was skipped ({type(exc).__name__}: {exc}); "
                        f"using Modeller's placement unchanged.",
                        UserWarning,
                        stacklevel=2,
                    )

        # 4) Build TitrationSite metadata aligned to current topology
        titration_sites = [self._buildTitrationSite(residues[i]) for i in indices]

        # 5) Verbose output
        if verbose:
            print("Activated titratable residues:")
            for old, new, idx in renamed_residues:
                print(f"  Residue {idx}: {old} -> {new}")
            if add_hydrogen:
                print(f"Added {n_h_added} hydrogen atoms.")
            if auto_fix_h:
                print("AS4/GL4 carboxyl hydrogen orientations checked and corrected where necessary.")

        return titration_sites

    def getTopology(self) -> app.Topology:
        return self.modeller.topology

    def getPositions(self) -> Sequence[Vec3]:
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
        context = Context(system, integrator, Platform.getPlatformByName("Reference"))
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
        sg = next((a for a in residue.atoms() if a.name == "SG"), None)
        if sg is None:
            return False
        for bond in self.modeller.topology.bonds():
            a1, a2 = bond[0], bond[1]
            if a1.name == "SG" and a2.name == "SG":
                if (a1.index == sg.index and a2.residue.index != residue.index) or \
                   (a2.index == sg.index and a1.residue.index != residue.index):
                    return True
        return False

    def _missingStateAtoms(self, residue: app.Residue) -> List[str]:
        """
        Return the atom names required by a residue's protonation states but absent
        from the current topology.

        Resolves the residue to its constant-pH template name (via
        :data:`TITRATABLE_NAME_MAP`) so it works regardless of whether the residue has
        already been renamed. Returns an empty list for non-titratable residues.
        """
        cph_name = TITRATABLE_NAME_MAP.get(residue.name, "")
        states = self.forcefield.getResidueStates(cph_name)
        required = {atom.name for state in states for atom in state.atoms}
        present = {a.name for a in residue.atoms()}
        return sorted(required - present)

    def _buildTitrationSite(self, residue: app.Residue) -> TitrationSite:
        """
        Construct a single :class:`TitrationSite` from a residue in the Modeller topology.

        The residue's protonation states are looked up in the force field and deep-copied,
        then each state atom is bound to its concrete topology index on the copy. The copy
        matters: the force field hands out the same :class:`ProtonationState` objects for
        every residue of a given type, so without it two sites of the same type would alias
        one another's atom indices.

        Parameters
        ----------
        residue : openmm.app.Residue
            The (already renamed) titratable residue to build a site for. Its name must
            match a residue that carries a ``<Protons>`` block in the force field.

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
        # Get the residue-specific protonation state definitions from the FF, and DEEP-COPY
        # them: the force field returns the SAME ProtonationState/Atom objects for every
        # residue of a given type, so binding topology indices onto the shared objects below
        # would make two sites of the same type (e.g. two ASP) alias one another -- the
        # second site built would overwrite the first's indices. Each site owns its states.
        shared_states = self.forcefield.getResidueStates(residue.name)
        if len(shared_states) == 0:
            raise ValueError(f"No protonation states found for residue '{residue.name}'.")
        states: List[ProtonationState] = copy.deepcopy(shared_states)
       
        # Map atom name -> Atom
        residue_atoms = {a.name: a for a in residue.atoms()}

        # Assign index for each atom in the states based on the current topology
        for state in states:
            # Build the per-state atom list in canonical order
            for atom in state.atoms:
                if atom.name not in residue_atoms:
                    raise ValueError(
                        f"Residue {residue.index} ('{residue.name}') is missing atom "
                        f"'{atom.name}' required by its protonation states. If this is a "
                        f"titratable dummy proton, build the site with add_hydrogen=True "
                        f"or supply a fully-protonated structure; otherwise the residue "
                        f"template and the XML <Protons> block are inconsistent."
                    )
                atom.index = residue_atoms[atom.name].index


        # Return TitrationSite metadata
        return TitrationSite(
            residue_index=residue.index,
            residue_name=residue.name,
            protonation_states=states,
            current_state=0
        )
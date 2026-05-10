"""
protonationbuilder.py: Provides the ProtonationBuilder class to add missing
hydrogens for titratable residues in peptides, proteins, and other molecules. 

This software is part of the [project name] project, which provides a Python-based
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

import importlib.resources as pkg_resources
from typing import Dict, List, Optional, Sequence, Tuple, Any
import numpy as np
from openmm import app, Vec3, CustomTorsionForce
from math import degrees, atan2
from .cphforcefield import CpHForceField
from .titration_data import ProtonationState, TitrationSite, Atom, NonBondedParams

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
    via `atan2` to preserve the correct sign convention.
    """
    b0 = _vec(p2, p1)
    b1 = _vec(p2, p3)
    b2 = _vec(p4, p3)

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

     This class inspects a PDB structure, identifies titratable residues,
     validates hydrogen placement, corrects orientations (e.g., carboxylate flips),
     and constructs `TitrationSite` objects with the metadata required for CpHMD.

     The builder operates directly on an internal ``Modeller`` instance and
     updates its topology and coordinates as corrections are applied.

     Parameters
     ----------
     pdb : openmm.app.PDBFile
         Input structure to be processed.
     cph_ff : CpHForceField
         Constant-pH force field that defines available protonation states
         and atom-level charge/LJ parameters.
     hydrodef_xml : str, optional
         XML file providing hydrogen-addition definitions.
         If omitted, a bundled default (``carboxylprotons.xml``) is used.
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
        Currently supports:
        - ASP, GLU   (carboxylates)
        - HIS        (histidine)
        - CYS, TYR   (thiol/phenol)
        """
        titratables = []
        for res in self.modeller.topology.residues():
            if res.name in ('ASP', 'GLU', 'HIS', 'CYS', 'TYR'):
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

        # Merge normal and CpH residue mappings
        titratable_names = {'ASP', 'AS4', 'GLU', 'GL4', 'HIS', 'HIP'}

        for res in residues:
            if res.name not in titratable_names:
                continue  # skip non-titratable residues

            # Retrieve all protonation states for this residue from the forcefield
            states = self.forcefield.getResidueStates(res.name)
            if not states:
                continue  # no definitions for this residue type

            # Expected hydrogen names (union of all states' atom names starting with 'H')
            expected_hs = set()
            for s in states:
                for atom_name in s['atom_charges'].keys():
                    if atom_name.startswith('H'):
                        expected_hs.add(atom_name)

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
        Check syn/anti orientation for carboxyl dummy hydrogens (ASP/GLU)
        and optionally fix inverted geometries by swapping POSITIONS ONLY.

        Expected naming convention:
          - first hydrogen on oxygen -> syn
          - second hydrogen on oxygen -> anti

        Examples
        --------
        OD1:
            HD11 -> syn
            HD12 -> anti

        OD2:
            HD21 -> syn
            HD22 -> anti

        Dihedral definitions
        --------------------
        ASP:
            CB - CG - OD/OE - H

        GLU:
            CG - CD - OD/OE - H
        """

        topo = self.modeller.topology
        pos = self.modeller.positions

        report = {}

        residue_map = {

            "AS4": {

                "C_beta": "CB",
                "C_gamma": "CG",

                "Oxygen": [

                    ("OD1", "HD11", "HD12"),
                    ("OD2", "HD21", "HD22"),
                ],
            },

            "GL4": {

                "C_beta": "CB",
                "C_gamma": "CG",
                "C_delta": "CD",

                "Oxygen": [

                    ("OE1", "HE11", "HE12"),
                    ("OE2", "HE21", "HE22"),
                ],
            },
        }

        def norm(angle: float) -> float:

            return ((angle + 180.0) % 360.0) - 180.0

        def classify(angle: float) -> str:

            return "syn" if abs(angle) > threshold_deg else "anti"

        for res in topo.residues():

            if res.name not in residue_map:
                continue

            mapping = residue_map[res.name]

            atoms = {a.name: a for a in res.atoms()}

            # -------------------------------------------------
            # Validate required atoms
            # -------------------------------------------------

            required = [

                mapping["C_beta"],
                mapping["C_gamma"],
            ]

            if res.name == "GL4":
                required.append(mapping["C_delta"])

            for oxygen_group in mapping["Oxygen"]:
                required.extend(oxygen_group)

            missing = [name for name in required if name not in atoms]

            if missing:
                report[res.index] = {

                    "name": res.name,
                    "missing": missing,
                }

                continue

            # -------------------------------------------------
            # Backbone coordinates
            # -------------------------------------------------

            CB = pos[atoms[mapping["C_beta"]].index]
            CG = pos[atoms[mapping["C_gamma"]].index]

            if res.name == "GL4":
                CD = pos[atoms[mapping["C_delta"]].index]

            # -------------------------------------------------
            # Storage
            # -------------------------------------------------

            angles = {}
            classification = {}
            expected = {}
            swapped = []

            # -------------------------------------------------
            # Loop over oxygen groups
            # -------------------------------------------------

            for O_name, H_syn, H_anti in mapping["Oxygen"]:

                O_pos = pos[atoms[O_name].index]

                idx_syn = atoms[H_syn].index
                idx_anti = atoms[H_anti].index

                H_syn_pos = pos[idx_syn]
                H_anti_pos = pos[idx_anti]

                # ---------------------------------------------
                # Compute dihedrals
                # ---------------------------------------------

                if res.name == "AS4":

                    angle_syn = _dihedral_deg(
                        CB,
                        CG,
                        O_pos,
                        H_syn_pos,
                    )

                    angle_anti = _dihedral_deg(
                        CB,
                        CG,
                        O_pos,
                        H_anti_pos,
                    )

                else:

                    angle_syn = _dihedral_deg(
                        CG,
                        CD,
                        O_pos,
                        H_syn_pos,
                    )

                    angle_anti = _dihedral_deg(
                        CG,
                        CD,
                        O_pos,
                        H_anti_pos,
                    )

                angle_syn = norm(angle_syn)
                angle_anti = norm(angle_anti)

                syn_class = classify(angle_syn)
                anti_class = classify(angle_anti)

                angles[H_syn] = angle_syn
                angles[H_anti] = angle_anti

                classification[H_syn] = syn_class
                classification[H_anti] = anti_class

                expected[H_syn] = "syn"
                expected[H_anti] = "anti"

                # ---------------------------------------------
                # Detect inverted geometry
                # ---------------------------------------------

                inverted = (
                        syn_class != "syn"
                        and
                        anti_class != "anti"
                )

                # ---------------------------------------------
                # Fix by swapping POSITIONS ONLY
                # ---------------------------------------------

                if fix and inverted:

                    tmp = pos[idx_syn]
                    pos[idx_syn] = pos[idx_anti]
                    pos[idx_anti] = tmp

                    swapped.append((H_syn, H_anti))

                    # recompute positions
                    H_syn_pos = pos[idx_syn]
                    H_anti_pos = pos[idx_anti]

                    # recompute angles

                    if res.name == "AS4":

                        angle_syn = _dihedral_deg(
                            CB,
                            CG,
                            O_pos,
                            H_syn_pos,
                        )

                        angle_anti = _dihedral_deg(
                            CB,
                            CG,
                            O_pos,
                            H_anti_pos,
                        )

                    else:

                        angle_syn = _dihedral_deg(
                            CG,
                            CD,
                            O_pos,
                            H_syn_pos,
                        )

                        angle_anti = _dihedral_deg(
                            CG,
                            CD,
                            O_pos,
                            H_anti_pos,
                        )

                    angle_syn = norm(angle_syn)
                    angle_anti = norm(angle_anti)

                    syn_class = classify(angle_syn)
                    anti_class = classify(angle_anti)

                    angles[H_syn] = angle_syn
                    angles[H_anti] = angle_anti

                    classification[H_syn] = syn_class
                    classification[H_anti] = anti_class

            # -------------------------------------------------
            # Final diagnostics
            # -------------------------------------------------

            incorrect = [

                atom_name
                for atom_name in classification
                if classification[atom_name] != expected[atom_name]
            ]

            report[res.index] = {

                "name": res.name,
                "angles_deg": angles,
                "orientation": classification,
                "incorrect": incorrect,
                "swapped": swapped,
            }

        # -----------------------------------------------------
        # Explicitly write positions back
        # -----------------------------------------------------

        if fix:
            self.modeller.positions = pos

        # -----------------------------------------------------
        # Verbose output
        # -----------------------------------------------------

        if verbose:

            if not report:

                print("No ASP/GLU carboxyl residues found.")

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
            system,
            k: float = 25.0
    ):
        """
        Add periodic torsional restraints that keep
        dummy carboxyl hydrogens trapped in their
        assigned syn/anti basins.

        Parameters
        ----------
        system : openmm.System
            System to modify.

        k : float
            Force constant in kJ/mol.
        """

        force = CustomTorsionForce(
            "k*(1 - cos(theta-theta0))"
        )

        force.addPerTorsionParameter("theta0")
        force.addPerTorsionParameter("k")

        residues = {

            "AS4": [

                ("CB", "CG", "OD1", "HD11", 0.0),
                ("CB", "CG", "OD1", "HD12", np.pi),

                ("CB", "CG", "OD2", "HD21", 0.0),
                ("CB", "CG", "OD2", "HD22", np.pi),
            ],

            "GL4": [

                ("CG", "CD", "OE1", "HE11", 0.0),
                ("CG", "CD", "OE1", "HE12", np.pi),

                ("CG", "CD", "OE2", "HE21", 0.0),
                ("CG", "CD", "OE2", "HE22", np.pi),
            ],
        }

        topology = self.modeller.topology

        n_added = 0

        for res in topology.residues():

            if res.name not in residues:
                continue

            atoms = {a.name: a.index for a in res.atoms()}

            for a1, a2, a3, a4, theta0 in residues[res.name]:

                if not all(a in atoms for a in [a1, a2, a3, a4]):
                    continue

                force.addTorsion(
                    atoms[a1],
                    atoms[a2],
                    atoms[a3],
                    atoms[a4],
                    [theta0, k]
                )

                n_added += 1

        system.addForce(force)

        print(f"Added {n_added} syn/anti carboxyl torsional restraints.")

        return force

    def initializeTitrationSites(
            self,
            indices: List[int],
            add_hydrogen: bool = True,
            auto_fix_h: bool = True,
            verbose: bool = False
    ) -> List[TitrationSite]:
        """
        Initialize selected titratable residues for constant-pH simulations.

        Steps:
          1. Validate indices
          2. Rename canonical residues to CpH titratable names (e.g. ASP->AS4)
          3. Optionally add missing hydrogen
          4. Optionally check & fix carboxyl hydrogen orientations
          5. Build TitrationSite metadata for each selected residue

        Parameters
        ----------
        indices : list of int
            Residue indices to activate as titratable sites.
        add_hydrogen : bool, optional, default=True
            If True, hydrogen are added automatically using the loaded force field.
        auto_fix_h : bool, optional, default=True
            If True, automatically check and correct orientations of carboxyl hydrogen.
        verbose : bool, optional, default=False
            If True, print progress and summary.

        Returns
        -------
        List[TitrationSite]
            Metadata for activated titratable residues.

        Raises
        ------
        ValueError
            If any of the specified residues are not recognized as titratable.
        """
        residues = list(self.modeller.topology.residues())
        titratable_dict = dict(self.titratable_residues)

        # Validate selected residues
        invalid = [(i, residues[i].name) for i in indices if i not in titratable_dict]
        if invalid:
            raise ValueError(
                f"Cannot activate non-titratable residues: {invalid}. "
                f"Valid residues: {self.titratable_residues}"
            )

        # 1) Rename residues to canonical titratable forms
        rename_map = {"ASP": "AS4", "GLU": "GL4", "HIS": "HIP"}
        renamed_residues = []
        for i in indices:
            r = residues[i]
            old_name = r.name
            new_name = rename_map.get(r.name, r.name)
            if new_name != old_name:
                r.name = new_name
            renamed_residues.append((old_name, r.name, r.index))

        # 2) Add hydrogen (if requested)
        h_before = sum(1 for a in self.modeller.topology.atoms() if a.element.symbol == "H")
        if add_hydrogen:
            self.modeller.addHydrogens(self.forcefield)
        h_after = sum(1 for a in self.modeller.topology.atoms() if a.element.symbol == "H")
        n_h_added = h_after - h_before

        # 3) Optionally check and fix carboxyl hydrogen orientations
        if auto_fix_h:
            if verbose:
                print("Checking and correcting ASP/GLU hydrogen orientations...")
            try:
                # internal worker performs detection and optional fixes
                self.checkAndFixCarboxylHydrogenOrientation(verbose=verbose, fix=True)
            except Exception as e:
                print(f"Warning: hydrogen orientation check failed with error: {e}")

        # 4) Build TitrationSite metadata aligned to current topology
        residues = list(self.modeller.topology.residues())
        titration_sites = [self._buildTitrationSite(residues[i]) for i in indices]

        # 5) Verbose output
        if verbose:
            print("Activated titratable residues:")
            for old, new, idx in renamed_residues:
                print(f"  Residue {idx}: {old} -> {new}")
            if add_hydrogen:
                print(f"Added {n_h_added} hydrogen atoms.")
            if auto_fix_h:
                print("ASP/GLU hydrogen orientations checked and corrected where necessary.")

        return titration_sites

    def getTopology(self) -> app.Topology:
        return self.modeller.topology

    def getPositions(self) -> Sequence[Vec3]:
        return self.modeller.positions

    # -----------------------
    # Internal API (_camelCase)
    # -----------------------
    def _buildTitrationSite(self, residue: app.Residue) -> TitrationSite:
        """
        Construct a single `TitrationSite` from a residue in the modeller topology.

        Parameters
        ----------
        res_idx : int
            Index of the residue in the Modeller topology.
        res_name : str
            Name of the residue (e.g., "ASP", "HIS") that must exist in the CpH force field.

        Returns
        -------
        TitrationSite
            Fully populated titration site containing:
            - atom indices and names
            - protonation states from the CpH force field
            - per-state atoms with embedded charges and LJ parameters
        """

        # Get the residue-specific protonation state definitions from the FF
        states: ProtonationState = self.forcefield.getResidueStates(residue.name)
        if len(states) == 0:
            raise ValueError(f"No protonation states found for residue '{residue.name}'.")
       
        # Map atom name -> Atom
        residue_atoms = {a.name: a for a in residue.atoms()}

        # Assign index for each atom in the states based on the current topology
        for state in states:
            # Build the per-state atom list in canonical order
            for atom in state.atoms:
                if atom.name not in residue_atoms:
                    raise KeyError(
                        f"State definition for residue '{residue.name}' references atom '{atom.name}' "
                        "which is not present in the Modeller topology. Check your XML <Protons> entries."
                    )
                atom.index = residue_atoms[atom.name].index


        # Return TitrationSite metadata
        return TitrationSite(
            residue_index=residue.index,
            residue_name=residue.name,
            protonation_states=states,
            current_state=0
        )
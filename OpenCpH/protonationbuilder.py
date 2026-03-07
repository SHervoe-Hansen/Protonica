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
from openmm import app, Vec3
from math import degrees, atan2
from .cphforcefield import CpHForceField
from .titration_data import ProtonationState, TitrationSite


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

    def checkAndFixCarboxylHydrogenOrientation(self, fix: bool = False, threshold_deg: float = 90.0,
                                               verbose: bool = True) -> Dict[int, Dict[str, Any]]:
        """
        Check syn/anti orientation for carboxyl hydrogen (ASP/GLU) and optionally fix swapped names.

        Rules expected (example):
          - On first oxygen: HD1x/HE1x -> syn, HD1y/HE1y -> anti
          - On second oxygen: HD2x/HE2x -> syn, HD2y/HE2y -> anti

        The dihedral used: CB/CG - CG/CD - OD/OE - H  (CB->CG for ASP, CG->CD for GLU)

        Parameters
        ----------
        fix : bool, optional, default=False
            If True, swap atom.name between the two hydrogen on an oxygen if they are inverted.
        threshold_deg : float, default=90.0
            Angle threshold (deg) used to classify syn vs anti (default 90°).
        verbose : bool, optional, default=True
            If True, print a report of checked hydrogen orientations.
        """
        # TODO: Make this tolerant to alternative naming schemes / force fields.
        topo = self.modeller.topology
        pos = self.modeller.positions
        report = {}

        # Define per-residue mappings
        residue_map = {
            "AS4": {
                "C_beta": "CB",
                "C_gamma": "CG",
                "Oxygen": [("OD1", "HD11", "HD12"), ("OD2", "HD21", "HD22")]
            },
            "GL4": {
                "C_beta": "CB",
                "C_gamma": "CG",
                "C_delta": "CD",
                "Oxygen": [("OE1", "HE11", "HE12"), ("OE2", "HE21", "HE22")]
            }
        }

        for res in topo.residues():
            if res.name not in residue_map:
                continue

            atoms = {a.name: a for a in res.atoms()}
            mapping = residue_map[res.name]

            # Required backbone and sidechain atoms
            required = [mapping["C_beta"], mapping["C_gamma"]]
            if res.name == "GL4":
                required.append(mapping["C_delta"])
            for ox in mapping["Oxygen"]:
                required.extend(ox)
            miss = [n for n in required if n not in atoms]
            if miss:
                report[res.index] = {"name": res.name, "missing": miss}
                continue

            # Coordinates
            CB = pos[atoms[mapping["C_beta"]].index]
            CG = pos[atoms[mapping["C_gamma"]].index]
            if res.name == "GL4":
                CD = pos[atoms[mapping["C_delta"]].index]

            angles = {}
            classification = {}
            expected = {}
            # Loop over oxygen
            for i, (O_name, H_syn, H_anti) in enumerate(mapping["Oxygen"]):
                O_pos = pos[atoms[O_name].index]
                H_syn_pos = pos[atoms[H_syn].index]
                H_anti_pos = pos[atoms[H_anti].index]

                # Dihedral CB-CG-OD-H (ASP) or CG-CD-O-H (GLU)
                if res.name == "AS4":
                    angle_syn = _dihedral_deg(CB, CG, O_pos, H_syn_pos)
                    angle_anti = _dihedral_deg(CB, CG, O_pos, H_anti_pos)
                else:  # GLU
                    angle_syn = _dihedral_deg(CG, CD, O_pos, H_syn_pos)
                    angle_anti = _dihedral_deg(CG, CD, O_pos, H_anti_pos)

                def norm(a: float) -> float:
                    return ((a + 180) % 360) - 180

                angle_syn = norm(angle_syn)
                angle_anti = norm(angle_anti)

                angles[H_syn] = angle_syn
                angles[H_anti] = angle_anti
                classification[H_syn] = "syn" if abs(angle_syn) < threshold_deg else "anti"
                classification[H_anti] = "syn" if abs(angle_anti) < threshold_deg else "anti"
                expected[H_syn] = "syn"
                expected[H_anti] = "anti"

                # Optionally fix swapped hydrogen
                if fix:
                    if abs(angle_syn) > abs(angle_anti):  # swap needed
                        atomA = atoms[H_syn]
                        atomB = atoms[H_anti]
                        atomA.name, atomB.name = atomB.name, atomA.name
                        # Update local atom map
                        atoms[atomA.name] = atomA
                        atoms[atomB.name] = atomB
                        # Recompute angles for reporting
                        angles[H_syn], angles[H_anti] = angles[H_anti], angles[H_syn]
                        classification[H_syn], classification[H_anti] = classification[H_anti], classification[H_syn]

            # Save report for this residue
            incorrect = [k for k in classification if classification[k] != expected[k]]
            entry = {"orientation": classification, "angles_deg": angles, "incorrect": incorrect}
            report[res.index] = {"name": res.name, **entry}

        # Print summary
        if verbose:
            if not report:
                print("No carboxyl geometry issues found.")
            else:
                print("Carboxyl geometry report (ASP/GLU):")
                for idx, info in report.items():
                    print(f" Residue {idx} ({info['name']}):")
                    print(f"   angles (deg): {info['angles_deg']}")
                    print(f"   orientation: {info['orientation']}")
                    if info["incorrect"]:
                        print(f"   incorrect: {info['incorrect']}")

        return report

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
    def _buildTitrationSite(self, residue) -> TitrationSite:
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
            - per-state charges and LJ parameters
        """

        # Get the residue-specific protonation state definitions from the FF
        states_data = self.forcefield.getResidueStates(residue.name)
        if len(states_data) == 0:
            raise ValueError(f"No protonation states found for residue '{residue.name}'.")

        # Build a mapping from atom name -> MDTraj/OpenMM Atom object
        residue_atoms = {atom.name: atom for atom in residue.atoms()}

        # Determine canonical atom order from the first state definition
        # (this guarantees consistent name ordering across states)
        canonical_atom_names = list(states_data[0]['atom_charges'].keys())

        # Verify that all expected atoms are present in the residue
        missing_atoms = [name for name in canonical_atom_names if name not in residue_atoms]
        if missing_atoms:
            raise KeyError(
                f"Residue '{residue.name}' is missing expected atoms: {missing_atoms}. "
                "Check your PDB topology and XML <Protons> entries."
            )

        # Build aligned lists of atom indices and names (canonical order)
        atom_names = canonical_atom_names.copy()
        atom_indices = [residue_atoms[name].index for name in canonical_atom_names]

        # Construct ProtonationState objects (store charges as dicts!)
        states = []
        for s in states_data:
            # Validate that all canonical names have charges defined
            missing_q = [n for n in canonical_atom_names if n not in s['atom_charges']]
            if missing_q:
                raise KeyError(
                    f"Force field state {s.get('index')} for residue '{residue.name}' "
                    f"missing charges for atoms: {missing_q}"
                )

            # Create a name->charge dictionary for this protonation state
            atom_charge_map = {name: s['atom_charges'][name] for name in canonical_atom_names}

            # Placeholder for LJ parameters (kept None until implemented)
            lj_params = [{'sigma': None, 'epsilon': None} for _ in atom_indices]

            states.append(
                ProtonationState(
                    index=s.get('index'),
                    name=residue.name,
                    charges=atom_charge_map,
                    lj_params=lj_params,
                    reference_energy=s.get('g_k', None),
                    proton_count=s.get('proton_count', None)
                )
            )

        # Return TitrationSite metadata
        return TitrationSite(
            residue_index=residue.index,
            residue_name=residue.name,
            atom_indices=atom_indices,
            atom_names=atom_names,
            states=states,
            current_state=0
        )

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

import importlib.resources as pkg_resources
import numpy as np
from openmm import app, Vec3
from math import degrees, atan2
from .titration_data import ProtonationState, TitrationSite
from typing import List

def _vec(a: Vec3, b: Vec3):
    return np.array([b.x - a.x, b.y - a.y, b.z - a.z])

def _dihedral_deg(p1: Vec3, p2: Vec3, p3: Vec3, p4: Vec3) -> float:
    """
    Compute dihedral angle (in degrees) for four points p1-p2-p3-p4.
    Uses the standard vector algebra formula.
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
    return degrees(angle)


class ProtonationBuilder:
    def __init__(self, pdb, cph_ff, hydrodef_xml=None):
        """
        Initialize a ProtonationBuilder.

        Parameters
        ----------
        pdb : app.PDBFile
            Input PDB file object.
        forcefield : CpHForceField
            ForceField object that includes definitions for titratable residues.
        hydrodef_xml : str, optional
            Path to an XML file with hydrogen definitions. 
            If None (default), the built-in `carboxylprotons.xml` from the package data is used.
        """
        self.forcefield = cph_ff
        self.modeller = app.Modeller(pdb.topology, pdb.positions)

        if hydrodef_xml is None:
            with pkg_resources.path("package_name.data", "carboxylprotons.xml") as xml_path:
                hydrodef_xml = str(xml_path)

        app.Modeller.loadHydrogenDefinitions(hydrodef_xml)
        self.titratable_residues = self.find_titratable_residues()

    def find_titratable_residues(self):
        """
        Scan topology for titratable residues.

        Returns
        -------
        list of (index, residue_name)
        """
        titratables = []
        for res in self.modeller.topology.residues():
            if res.name in ('ASP', 'GLU', 'HIS', 'CYS', 'TYR'):
                titratables.append((res.index, res.name))
        return titratables

    def initialize_titration_sites(
            self,
            indices: List[int],
            add_hydrogens: bool = True,
            verbose: bool = False,
            auto_fix_h: bool = True,
    ):
        """
        Initialize selected titratable residues for constant pH simulations.

        This method renames specified residues to their fully protonated forms,
        builds titration-site metadata, optionally adds missing hydrogens,
        and checks/corrects hydrogen orientations for acidic sidechains.

        Parameters
        ----------
        indices : List[int]
            Residue indices to activate as titratable sites.
        add_hydrogens : bool, optional, default=True
            If True, hydrogens are added automatically using the loaded force field.
            If False, hydrogens are assumed to have been added manually and are left unchanged.
        verbose : bool, optional, default=False
            If True, print detailed information about activated titratable sites.
        auto_fix_h : bool, optional, default=True
            If True, automatically check and correct orientations of carboxylic hydrogens
            for ASP/GLU residues to ensure valid starting geometries.

        Returns
        -------
        List[TitrationSite]
            Metadata for all activated titratable residues, including atom indices,
            protonation states, and the initial state.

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

        # 1) Rename residues to their fully protonated forms
        rename_map = {'ASP': 'AS4', 'GLU': 'GL4', 'HIS': 'HIP'}
        renamed_residues = []
        for i in indices:
            r = residues[i]
            old_name = r.name
            new_name = rename_map.get(r.name, r.name)
            if new_name != old_name:
                r.name = new_name
            renamed_residues.append((old_name, r.name, r.index))

        # 2) Add missing hydrogens BEFORE building sites
        h_before = sum(1 for a in self.modeller.topology.atoms() if a.element.symbol == 'H')
        if add_hydrogens:
            self.modeller.addHydrogens(self.forcefield)
        h_after = sum(1 for a in self.modeller.topology.atoms() if a.element.symbol == 'H')
        n_h_added = h_after - h_before

        # 3) Optional: check and fix hydrogen orientations
        if auto_fix_h:
            if verbose:
                print("Checking and correcting ASP/GLU hydrogen orientations...")
            try:
                self.check_and_fix_carboxyl_hydrogen_orientation(verbose=verbose, fix=True)
            except Exception as e:
                print(f"Warning: hydrogen orientation check failed with error: {e}")

        # 4) Refresh residues and build titration sites
        residues = list(self.modeller.topology.residues())
        titration_sites = [self._build_titration_site(residues[i]) for i in indices]

        # 5) Verbose reporting
        if verbose:
            print("Activated titratable residues:")
            for old, new, idx in renamed_residues:
                print(f"  Residue {idx}: {old} -> {new}")
            if add_hydrogens:
                print(f"Added {n_h_added} hydrogen atoms.")
            if auto_fix_h:
                print("ASP/GLU hydrogen orientations checked and corrected where necessary.")

        return titration_sites

    def _build_titration_site(self, residue):
        """
        Construct a TitrationSite object from residue + FF definitions.

        This implementation maps atoms by name using the canonical atom order
        from the first protonation state in the force field definition.
        It ensures that charges correspond to the correct atom names,
        independent of atom insertion order in the topology.
        """

        # Get the residue-specific protonation state definitions from the FF
        states_data = self.forcefield.get_residue_states(residue.name)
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

            states.append(ProtonationState(
                name=f"{residue.name}_state{s['index']}",
                charges=atom_charge_map,  # <-- dict, not list
                lj_params=lj_params,
                reference_energy=s.get('g_k', None),
                proton_count=s.get('proton_count', None)
            ))

        # Return TitrationSite metadata
        return TitrationSite(
            residue_index=residue.index,
            residue_name=residue.name,
            atom_indices=atom_indices,
            atom_names=atom_names,
            states=states,
            current_state=0
        )

    def check_missing_hydrogens(self, verbose: bool = True):
        """
        Check for missing hydrogen atoms on all titratable residues.

        This method compares the current topology to the hydrogen definitions
        in the loaded CpH force field and reports any missing hydrogens per residue.

        Parameters
        ----------
        verbose : bool, optional
            If True, print a report of all missing hydrogens.

        Returns
        -------
        dict
            Dictionary of form:
            {
                residue_index: {
                    'name': str,
                    'missing_hydrogens': [list of atom names]
                },
                ...
            }
            Empty if no hydrogens are missing.
        """
        residues = list(self.modeller.topology.residues())
        missing_report = {}

        # Merge normal and CpH residue mappings
        titratable_names = {'ASP', 'AS4', 'GLU', 'GL4', 'HIS', 'HIP'}

        for res in residues:
            if res.name not in titratable_names:
                continue  # skip non-titratable residues

            # Retrieve all protonation states for this residue from the forcefield
            states = self.forcefield.get_residue_states(res.name)
            if not states:
                continue  # no definitions for this residue type

            # Expected hydrogen names (union of all states' atom names starting with 'H')
            expected_hs = set()
            for s in states:
                for atom_name in s['atom_charges'].keys():
                    if atom_name.startswith('H'):
                        expected_hs.add(atom_name)

            # Actual hydrogens in the current topology
            actual_hs = {a.name for a in res.atoms() if a.element.symbol == 'H'}

            # Find missing ones
            missing = sorted(expected_hs - actual_hs)
            if missing:
                missing_report[res.index] = {
                    'name': res.name,
                    'missing_hydrogens': missing
                }

        if verbose:
            if not missing_report:
                print("✅ All titratable residues have the expected hydrogens.")
            else:
                print("⚠️ Missing hydrogens detected on titratable residues:")
                for idx, info in missing_report.items():
                    print(f"  Residue {idx} ({info['name']}): missing {', '.join(info['missing_hydrogens'])}")

        return missing_report

    def check_and_fix_carboxyl_hydrogen_orientation(self, verbose: bool = True, fix: bool = False,
                                                    threshold_deg: float = 90.0):
        """
        Check syn/anti orientation for carboxyl hydrogens (ASP/GLU) and optionally fix swapped names.

        Rules expected (example):
          - On first oxygen: HD1x/HE1x -> syn, HD1y/HE1y -> anti
          - On second oxygen: HD2x/HE2x -> syn, HD2y/HE2y -> anti

        The dihedral used: CB/CG - CG/CD - OD/OE - H  (CB->CG for ASP, CG->CD for GLU)

        Parameters
        ----------
        fix : bool
            If True, swap atom.name between the two hydrogens on an oxygen if they are inverted.
        threshold_deg : float
            Angle threshold (deg) used to classify syn vs anti (default 90°).
        """
        # TODO: Support titration of C-terminal residues in the future
        topo = self.modeller.topology
        pos = self.modeller.positions
        report = {}

        # Define per-residue mappings
        residue_map = {
            "AS4": {
                "C_beta": "CB",
                "C_gamma": "CG",
                "Oxygens": [("OD1", "HD11", "HD12"), ("OD2", "HD21", "HD22")]
            },
            "GL4": {
                "C_beta": "CB",
                "C_gamma": "CG",
                "C_delta": "CD",
                "Oxygens": [("OE1", "HE11", "HE12"), ("OE2", "HE21", "HE22")]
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
            for ox in mapping["Oxygens"]:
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
            # Loop over oxygens
            for i, (O_name, H_syn, H_anti) in enumerate(mapping["Oxygens"]):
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

                def norm(a):
                    return ((a + 180) % 360) - 180

                angle_syn = norm(angle_syn)
                angle_anti = norm(angle_anti)

                angles[H_syn] = angle_syn
                angles[H_anti] = angle_anti
                classification[H_syn] = "syn" if abs(angle_syn) < threshold_deg else "anti"
                classification[H_anti] = "syn" if abs(angle_anti) < threshold_deg else "anti"
                expected[H_syn] = "syn"
                expected[H_anti] = "anti"

                # Optionally fix swapped hydrogens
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
                print("✅ No carboxyl geometry issues found.")
            else:
                print("Carboxyl geometry report (ASP/GLU):")
                for idx, info in report.items():
                    print(f" Residue {idx} ({info['name']}):")
                    print(f"   angles (deg): {info['angles_deg']}")
                    print(f"   orientation: {info['orientation']}")
                    if info["incorrect"]:
                        print(f"   incorrect: {info['incorrect']}")

        return report

    def load_custom_hydrogens(self, xml_file):
        """
        Load additional hydrogen definitions for non-standard residues/ligands.

        Parameters
        ----------
        xml_file : str
            Path to the XML file containing hydrogen definitions.
        """
        app.Modeller.loadHydrogenDefinitions(xml_file)

    def add_hydrogens(self):
        """
        Add hydrogens according to loaded definitions
        """
        self.modeller.addHydrogens(self.forcefield)

    def getTopology(self):
        return self.modeller.topology

    def getPositions(self):
        return self.modeller.positions

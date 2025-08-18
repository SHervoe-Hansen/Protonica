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
from openmm import app
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class ProtonationState:
    name: str
    charges: Dict[int, float]           # atom_index -> charge
    lj_params: Dict[int, tuple] = None  # optional atom_index -> (sigma, epsilon)
    reference_energy: float = 0.0       # kJ/mol

@dataclass
class TitrationSite:
    residue_index: int
    residue_name: str
    atom_indices: List[int]
    states: List[ProtonationState]
    current_state: str = None

class ProtonationBuilder:
    def __init__(self, pdb, forcefield, hydrodef_xml=None):
        """
        Initialize a ProtonationBuilder.

        Parameters
        ----------
        pdb : app.PDBFile
            Input PDB file object.
        forcefield : app.ForceField
            ForceField object that includes definitions for titratable residues.
        hydrodef_xml : str, optional
            Path to an XML file with hydrogen definitions. 
            If None (default), the built-in `carboxyprotons.xml` from the package data is used.
        """
        self.forcefield = forcefield
        self.modeller = app.Modeller(pdb.topology, pdb.positions)

        if hydrodef_xml is None:
            with pkg_resources.path("package_name.data", "carboxyprotons.xml") as xml_path:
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

    def activate_titratable_residues(self, indices: List[int], cph_ff):
        """
        Activate selected residues for titration by renaming to fully protonated forms
        and build titration site metadata.

        Parameters
        ----------
        indices : list of int
            Residue indices to activate (from topology order).
        cph_ff : CpHForceField
            Force field object with protonation state definitions.

        Returns
        -------
        list of TitrationSite
            Metadata for all activated titratable residues.

        Raises
        ------
        ValueError
            If any indices do not correspond to titratable residues.
        """
        residues = list(self.modeller.topology.residues())
        titratable_dict = dict(self.titratable_residues)

        # Find invalid indices
        invalid = [(i, residues[i].name) for i in indices if i not in titratable_dict]
        if invalid:
            raise ValueError(
                f"Cannot activate non-titratable residues: {invalid}. "
                f"Valid residues: {self.titratable_residues}"
            )

        titration_sites = []
        for i in indices:
            res = residues[i]

            # Rename to fully protonated
            if res.name == 'ASP':
                res.name = 'AS4'
            elif res.name == 'GLU':
                res.name = 'GL4'
            elif res.name == 'HIS':
                res.name = 'HIP'

            # Get titration states from CpH forcefield
            states_data = cph_ff.get_residue_states(res.name)
            states = [ProtonationState(**s) for s in states_data]

            # Collect atom indices for this residue
            atom_indices = [atom.index for atom in res.atoms()]

            site = TitrationSite(
                residue_index=res.index,
                residue_name=res.name,
                atom_indices=atom_indices,
                states=states,
                current_state=states[0].name if states else None
            )
            titration_sites.append(site)

        return titration_sites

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

    def get_topology(self):
        return self.modeller.topology

    def get_positions(self):
        return self.modeller.positions
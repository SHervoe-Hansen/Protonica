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
from titration_data import ProtonationState, TitrationSite
from typing import List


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

    def initialize_titration_sites(self, indices: List[int], add_hydrogens: bool = True, verbose: bool = False):
        """
        Initialize selected titratable residues for constant pH simulations.

        This method renames specified residues to their fully protonated forms,
        builds titration-site metadata, and (optionally) adds missing hydrogens.

        Parameters
        ----------
        indices : List[int]
            Residue indices to activate as titratable sites.
        add_hydrogens : bool, optional, default=True
            If True, hydrogens are added automatically using the loaded force field.
            If False, hydrogens are assumed to have been added manually and are left unchanged.
        verbose : bool, optional, default=False
            If True, print detailed information about activated titratable sites.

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

        invalid = [(i, residues[i].name)
                   for i in indices if i not in titratable_dict]
        if invalid:
            raise ValueError(
                f"Cannot activate non-titratable residues: {invalid}. "
                f"Valid residues: {self.titratable_residues}"
            )

        # 1) Rename to fully protonated forms
        rename_map = {'ASP': 'AS4', 'GLU': 'GL4', 'HIS': 'HIP'}
        renamed_residues = []
        for i in indices:
            r = residues[i]
            old_name = r.name
            new_name = rename_map.get(r.name, r.name)
            if new_name != old_name:
                r.name = new_name
            renamed_residues.append((old_name, r.name, r.index))

        # 2) Add hydrogens BEFORE building sites
        h_before = sum(1 for a in self.modeller.topology.atoms()
                    if a.element.symbol == 'H')
        if add_hydrogens:
            self.modeller.addHydrogens(self.forcefield)
        h_after = sum(1 for a in self.modeller.topology.atoms()
                    if a.element.symbol == 'H')
        n_h_added = h_after - h_before

        # 3) Refresh residue list and BUILD titration sites
        residues = list(self.modeller.topology.residues())
        titration_sites = [self._build_titration_site(residues[i]) for i in indices]

        # 4) Verbose output
        if verbose:
            print("Activated titratable residues:")
            for old, new, idx in renamed_residues:
                print(f"  Residue {idx}: {old} -> {new}")
            if add_hydrogens:
                print(f"Added {n_h_added} hydrogen atoms.")

        return titration_sites

    def _build_titration_site(self, residue):
        """
        Construct a TitrationSite object from residue + FF definitions.
        """
        # Get FF states
        states_data = self.forcefield.get_residue_states(residue.name)

        atom_indices = [atom.index for atom in residue.atoms()]
        atom_names = [atom.name for atom in residue.atoms()]

        states = []
        for s in states_data:
            # Map charges
            try:
                charges = [s['atom_charges'][name] for name in atom_names]
            except KeyError as e:
                missing = str(e).strip("'")
                raise KeyError(
                    f"Missing charge for atom '{missing}' in residue '{residue.name}' "
                    f"(state {s.get('index')}). Check your XML <Protons> Atom entries."
                )

            # Map LJ %TODO add support for smarter LJ handling using same scheme as charges!
            lj_params = [{'sigma': None, 'epsilon': None}
                         for _ in atom_indices]

            states.append(ProtonationState(
                name=f"{residue.name}_state{s['index']}",
                charges=charges,
                lj_params=lj_params,
                reference_energy=s.get('g_k', None),
                proton_count=s.get('proton_count', None)
            ))

        return TitrationSite(
            residue_index=residue.index,
            residue_name=residue.name,
            atom_indices=atom_indices,
            atom_names=atom_names,
            states=states,
            current_state=0
        )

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

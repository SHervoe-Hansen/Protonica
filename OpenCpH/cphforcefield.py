"""
cphforcefield.py: Provides the CpHForceField class extending OpenMM ForceField to
support titratable residues with multiple protonation states.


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

from typing import Dict, List, Any
import xml.etree.cElementTree as ET
from openmm.app import ForceField


class CpHForceField(ForceField):
    def __init__(self, xml_file: str) -> None:
        """
        Initialize the ForceField and parse titratable residues.

        Parameters
        ----------
        xml_file : str
            Path to the XML force field file containing <Protons> blocks.
        """
        # Initialize the parent ForceField
        super().__init__(xml_file)

        # Dictionary: residue_name -> list of states
        self.protonation_states = {}
        self._parseProtons(xml_file)

    # -----------------------
    # Public API (camelCase)
    # -----------------------
    def getResidueStates(self, res_name: str) -> List[Dict[str, Any]]:
        """
        Return the list of protonation states for a given residue

        Parameters
        ----------
        res_name : str
            Name of the titratable residue (e.g, "GL4", "HIP")

        Returns
        -------
        list of dict
            Each dict contains: index, g_k, proton_count, atom_charges.
            Returns an empty list of the residue is not titratable.
        """
        return self.protonation_states.get(res_name, [])

    def listTitratableResidues(self) -> List[str]:
        """
        Return a list of all residues that have protonation states defined.
        """
        return list(self.protonation_states.keys())

    # -----------------------
    # Internal API (_camelCase)
    # -----------------------
    def _parseProtons(self, xml_file: str) -> None:
        """
        Parse the <Protons> blocks and store states for each titratable residue.
        Each state contains: index, g_k, proton_count, and atom charges.
        """
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # Recursively search for Residue elements with Protons
        for residue in root.iter('Residue'):
            protons = residue.find('Protons')
            if protons is None:
                continue  # Skip non-titratable residues

            res_name = residue.get('name')
            states = []
            for state in protons.findall('State'):
                state_data = {
                    'index': int(state.get('index')),
                    'g_k': float(state.get('g_k')),
                    'proton_count': int(state.get('proton_count')),
                    'atom_charges': {
                        atom.get('name'): float(atom.get('charge'))
                        for atom in state.findall('Atom')
                    }

                }
                states.append(state_data)
            self.protonation_states[res_name] = states

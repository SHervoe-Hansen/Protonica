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

from typing import Dict, List, Any, Optional
import xml.etree.cElementTree as ET
from openmm.app import ForceField

from OpenCpH.titration_data import ProtonationState, Atom, NonBondedParams, TitrationSite


class CpHForceField(ForceField):
    """
    Extension of OpenMM's ``ForceField`` to support constant-pH molecular dynamics (CpHMD).

    This class parses additional protonation-state information encoded in
    custom XML blocks of the form::

        <Residue name="ASP">
            <Protons>
                <State index="0" g_k="0.0" proton_count="0">
                    <Atom name="OD1" charge="-0.8"/>
                    <Atom name="OD2" charge="-0.8"/>
                </State>
                <State index="1" g_k="4.0" proton_count="1">
                    <Atom name="OD1" charge="-0.2"/>
                    <Atom name="OD2" charge="-0.5"/>
                </State>
            </Protons>
        </Residue>

    These blocks declare *all protonation microstates* for a titratable residue.
    The data are stored in ``self.protonation_states`` and can be queried by
    other parts of the CpHMD machinery (builders, titration sites, NCMC kernels).

    Parameters
    ----------
    xml_file : str
        Path to an OpenMM XML force-field file containing one or more ``<Protons>`` blocks.

    Attributes
    ----------
    protonation_states : dict
        Mapping ``residue_name -> list of state dicts``.
        Each state dict contains:

        - ``index`` : int
        - ``g_k`` : float
          Free-energy offset for this state (dimensionless, typically ΔG/kT).
        - ``proton_count`` : int
          Number of protons in the state.
        - ``atom_charges`` : dict
          Mapping ``atom_name -> charge``.
    """

    def __init__(self, xml_file: str) -> None:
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
        Retrieve protonation states for a given residue type.

        Parameters
        ----------
        res_name : str
            Name of the titratable residue (e.g., ``"ASP"``, ``"GL4"``, ``"HIP"``).

        Returns
        -------
        list of dict
            A list of protonation-state dictionaries, each containing::

                {
                    "index": int,
                    "g_k": float,
                    "proton_count": int,
                    "atom_charges": { atom_name: charge, ... }
                }

            If the residue is not titratable, an empty list is returned.
        """
        return self.protonation_states.get(res_name, [])

    def listTitratableResidues(self) -> List[str]:
        """
        List all residue names for which protonation states are defined.

        Returns
        -------
        list of str
            Sorted list of residue identifiers that contain ``<Protons>`` blocks.
        """
        return list(self.protonation_states.keys())

    # -----------------------
    # Internal API (_camelCase)
    # -----------------------
    def _parseProtons(self, xml_file: str) -> None:
        """
        Parse titration-state data from the ``<Protons>`` blocks in the XML file
        and populate the ``TitrationSite`` data structure.

        Falls back to ``<ForceField><NonbondedForce><Atom ...>`` for missing
        sigma/epsilon values.

        Parameters
        ----------
        xml_file : str
            Path to the XML force-field file being parsed.
        """
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # Extract default sigma/epsilon from <NonbondedForce> atoms
        default_params: Dict[str, dict] = {}
        for nb_force in root.iter('NonbondedForce'):
            for nb_atom in nb_force.findall('Atom'):
                atom_type = nb_atom.get('type')
                sigma = nb_atom.get('sigma')
                epsilon = nb_atom.get('epsilon')
                if atom_type and sigma is not None and epsilon is not None:
                    default_params[atom_type] = {
                        'sigma': float(sigma),
                        'epsilon': float(epsilon)
                    }

        # Parse <Protons> blocks for each residue
        for residue in root.iter('Residue'):
            protons = residue.find('Protons')
            if protons is None:
                continue  # Skip non-titratable residues

            res_name = residue.get('name')
            protonation_states: List[ProtonationState] = []

            for state in protons.findall('State'):
                atoms_list: List[Atom] = []
                for atom_elem in state.findall('Atom'):
                    name = atom_elem.get('name')
                    atom_type = atom_elem.get('type')
                    charge = float(atom_elem.get('charge'))

                    # Resolve sigma & epsilon: explicit values first, then defaults
                    sigma_str = atom_elem.get('sigma')
                    epsilon_str = atom_elem.get('epsilon')

                    if sigma_str is not None and epsilon_str is not None:
                        sigma = float(sigma_str)
                        epsilon = float(epsilon_str)
                    elif atom_type and atom_type in default_params:
                        sigma = default_params[atom_type]['sigma']
                        epsilon = default_params[atom_type]['epsilon']
                    else:
                        raise ValueError(
                            f"Missing sigma/epsilon for atom '{name}' (type: '{atom_type}') "
                            f"in residue '{res_name}'. No explicit values and no default in <NonbondedForce>."
                        )

                    nb_params = NonBondedParams(charge=charge, sigma=sigma, epsilon=epsilon)
                    atoms_list.append(Atom(name=name, nonbonded_params=nb_params))

                # g_k -> reference_energy mapping
                p_state = ProtonationState(
                    atoms=atoms_list,
                    reference_energy=float(state.get('g_k')),
                    proton_count=int(state.get('proton_count'))
                )
                protonation_states.append(p_state)

            if not protonation_states:
                continue


            self.protonation_states[res_name] = protonation_states
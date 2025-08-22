"""
titration_data.py: Provides dataclasses and data structures to store and manage
titration information for constant-pH molecular dynamics (CpHMD) simulations,
including titration sites, protonation states, charges, and Lennard-Jones parameters.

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

from dataclasses import dataclass
from typing import List, Dict, Optional
import numpy as np


@dataclass
class ProtonationState:
    """
    Represents a single protonation state of a titratable residue.

    Attributes
    ----------
    name : str
        Unique name for the protonation state (e.g., "ASP_state0", "HIS_Delta").
    charges : List[float]
        Partial charges for all atoms in this state, aligned with the parent
        TitrationSite.atom_indices.
    lj_params : Optional[List[Dict[str, float]]], default=None
        Lennard-Jones parameters (epsilon and sigma) for each atom in this state.
        Currently a placeholder until LJ variations are implemented.
    reference_energy : float, default=None
        Reference free energy (g_k or ΔG_ref) associated with this protonation state.
    proton_count : int, default=None
        Number of protons present in this state.
    """
    name: str                                # e.g. "ASP_state0", "HIS_Delta"
    # Charges aligned with parent TitrationSite.atom_indices
    charges: List[float]
    # Placeholder until LJ is implemented
    lj_params: Optional[List[Dict[str, float]]] = None
    reference_energy: float = None  # g_k or ΔG_ref
    proton_count: int = None        # number of protons in this state


@dataclass
class TitrationSite:
    """
    Represents a titratable residue and all its possible protonation states.

    Attributes
    ----------
    residue_index : int
        Index of the residue in the system topology.
    residue_name : str
        Name of the residue (e.g., "ASP", "HIS").
    atom_indices : List[int]
        List of atom indices corresponding to this residue in the topology.
    atom_names : List[str]
        Names of the atoms in this residue, used to map charges from the force field.
    states : List[ProtonationState]
        All possible protonation states for this residue.
    current_state : int, default=0
        Index of the currently active protonation state in the `states` list.
    """
    residue_index: int                       # index in topology
    residue_name: str                        # e.g. "ASP", "HIS"
    atom_indices: List[int]                  # atom indices in the topology
    # names for mapping charges from FF
    atom_names: List[str]
    states: List[ProtonationState]           # possible protonation states
    current_state: int = 0                   # index of active state


class TitrationData:
    """
    Encapsulates all titration metadata required for constant-pH molecular dynamics simulations.

    This class stores the processed information for all titratable residues in a system,
    allowing fast access during Monte Carlo protonation moves. It separates titration-specific
    data from the standard OpenMM Simulation, keeping the CpHSimulation class cleaner.

    Attributes
    ----------
    titration_sites : list of TitrationSite
        List of all titratable residues in the system, including protonation states.
    atom_indices : list of list of int
        Flattened atom indices for each titration site.
    state_charges : list of list of np.ndarray
        Charges of all atoms for each protonation state in each site, stored in the same
        order as atom_indices.
    state_LJ : list of list of dict
        Lennard-Jones parameters (epsilon, sigma) per protonation state and atom. Currently
        serves as a placeholder with zeros, to be filled when LJ variations are implemented.

    Methods
    -------
    build_metadata()
        Process the titration_sites to populate atom_indices, state_charges, and state_LJ
        arrays for quick access during simulation.
    """

    def __init__(self, titration_sites: List[TitrationSite]):
        self.titration_sites = titration_sites

        # Will be populated in build_metadata
        self.atom_indices: List[List[int]] = []       # list per site
        # list per site per state
        self.state_charges: List[List[np.ndarray]] = []
        # one dict per atom: {"epsilon": ..., "sigma": ...}
        self.state_LJ: List[List[Dict[str, np.ndarray]]] = []
        self.state_reference_energies: List[List[float]] = []
        self.state_proton_counts: List[List[int]] = []

    def build_metadata(self):
        """
        Build internal fast-access arrays for titratable atoms, their charges, 
        and Lennard-Jones (LJ) parameters for Monte Carlo protonation moves.
        """
        self.atom_indices.clear()
        self.state_charges.clear()
        self.state_LJ.clear()

        for site in self.titration_sites:
            # Atom indices for this site
            self.atom_indices.append(site.atom_indices)

            # Charges per state (already aligned with atom_indices)
            charges_per_state = [np.array(state.charges)
                                 for state in site.states]
            self.state_charges.append(charges_per_state)

            # LJ parameters per state per atom
            lj_per_state = [state.lj_params for state in site.states]
            self.state_LJ.append(lj_per_state)

            # Reference energy per state
            refE_per_state = [float(state.reference_energy) if (state.reference_energy is not None) else 0.0
                              for state in site.states]
            self.state_reference_energies.append(refE_per_state)

            # Number of protons per state
            nH_per_state = [int(state.proton_count) if (state.proton_count is not None) else 0
                            for state in site.states]
            self.state_proton_counts.append(nH_per_state)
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
class NonBondedParams:
    charge: float = None
    sigma: float = None
    epsilon: float = None


@dataclass
class Atom:
    name: str = None
    index: int = None
    nonbonded_params: NonBondedParams = None



@dataclass
class ProtonationState:
    """
    Representation of a single protonation microstate of a titratable residue.

    This class stores all parameters that may change when switching between
    protonation states: partial charges, Lennard–Jones terms (if used), reference
    free energies, and proton counts.

    Attributes
    ----------
    atoms: Atoms
    reference_energy : float, optional
        Dimensionless reference free energy for this state (e.g., ``g_k`` from the
        XML force field). Defaults to 0.0 if ``None``.
    proton_count : int, optional
        Number of formal protons in this protonation state. Defaults to 0 if ``None``.
    """

    atoms: Optional[list[Atom]] = None
    reference_energy: Optional[float] = None
    proton_count: Optional[int] = None
    def getAtomNames(self):
        result = []
        for atom in self.atoms:
            result.append(atom.name)
        return result



@dataclass
class TitrationSite:
    """
    Container for all protonation states of a titratable residue in a system.

    This class links topology information (atom names and atom indices) to the
    protonation-state data from the force field. It provides a structured,
    easily accessible representation for use by the CpHMD proposal and NCMC
    kernels.

    Attributes
    ----------
    residue_index : int
        Index of the residue in the OpenMM topology.
    residue_name : str
        Residue name (e.g., ``"ASP"``, ``"HIS"``, ``"LYN"``).
    states : list of ProtonationState
        List of all enumerated protonation states for this residue.
    current_state : int, default=0
        Index of the currently active protonation state.
    """
    residue_index: int  # index in topology
    residue_name: str  # e.g. "ASP", "HIS"
    protonation_states: List[ProtonationState]  # possible protonation states
    current_state: int = 0  # index of active state
    

    def __repr__(self):
        return (
            f"TitrationSite(residue_index={self.residue_name}, "
            f"index={self.residue_index}, "
            f"protonation_states={self.protonation_states}, "
            f"current_state={self.current_state})"
        )
    
    def getTitratableHydrogens(self):
        charge_state = {}
        result = set()

        for state in self.protonation_states:
            for atom in state.atoms:
                name = atom.name
                charge = atom.nonbonded_params.charge

                if name not in charge_state:
                    charge_state[name] = {"zero": False, "nonzero": False}

                if charge == 0:
                    charge_state[name]["zero"] = True
                else:
                    charge_state[name]["nonzero"] = True

                if charge_state[name]["zero"] and charge_state[name]["nonzero"]:
                    result.add(name)

        return list(result)

    def getAtomNames(self):
        """Return the list of atom names for this titration site."""
        if not self.protonation_states:
            return []
        return [atom.name for atom in self.protonation_states[0].atoms]
    
    def getAtomIndices(self):
        """Return the list of atom indices for this titration site."""
        if not self.protonation_states:
            return []
        return [atom.index for atom in self.protonation_states[0].atoms]
    
    def getCurrentState(self) -> ProtonationState:
        """Get the current protonation state."""
        return self.protonation_states[self.current_state]
    
    def getRandomState(self, rng: np.random.Generator = None) -> ProtonationState:
        """Get a random protonation state different from the current one."""
        if len(self.protonation_states) <= 1:
            raise ValueError("Need at least 2 states to get an alternative")
        
        if rng is None:
            rng = np.random.default_rng()

        indices = list(range(len(self.protonation_states)))
        indices.remove(self.current_state)

        random_index = rng.choice(indices)
        return self.protonation_states[random_index]

    def getCurrentStateIndex(self):
        """return the index of the currently active protonation state."""
        return self.current_state

    def getState(self, index: int) -> ProtonationState:
        """Return protonation state by index."""
        return self.protonation_states[index]

    def getNumStates(self) -> int:
        """Return the number of protonation states."""
        return len(self.protonation_states)


class TitrationManager:
    def __init__(self):
        self.titration_sites = []
        
    def addTitrationSite(self, titration_site):
        self.titration_sites.append(titration_site)
    
    def getNumTitrationSites(self):
        return len(self.titration_sites)
    
    def getTitrationSite(self,index):
        if 0 <= index < self.getNumTitrationSites():
            return self.titration_sites[index]
        else:
            raise IndexError("getTitrationSite() out of bounds")

    def getNumStates(self, site_index):
        return self.titration_sites[site_index].getNumStates()

    def getRandomTitrationSite(self):
        if self.getNumTitrationSites() == 0:
            raise ValueError("No titration sites available")

        return self.getTitrationSite(
            np.random.randint(0, self.getNumTitrationSites())
        )

    def getCurrentState(self, site_index):
        return self.titration_sites[site_index].getCurrentState()
    
    
        
class TitrationData:
    """
    Processed titration metadata used by constant-pH MD simulations.

    ``TitrationData`` transforms a list of :class:`TitrationSite` objects into
    internal array structures optimized for per-step Monte Carlo protonation
    attempts and NCMC propagation. It acts as a fast-access database for:

    - per-atom charges for each protonation state
    - per-atom Lennard–Jones parameters (if implemented)
    - reference energies (g_k values)
    - proton counts
    - atom-index lists identifying the titratable atoms

    Nothing in this class modifies the underlying OpenMM ``System``; it only
    organizes metadata so that higher-level CpHMD components (proposers,
    integrators, samplers) can operate efficiently.

    Build internal fast-access arrays for charges, Lennard–Jones parameters,
    reference energies, and proton counts.

    This method iterates over all ``TitrationSite`` objects and converts their
    charge dictionaries and LJ definitions into NumPy arrays or structured
    lists that can be consumed efficiently by Monte Carlo protonation
    routines and NCMC kernels.

    Notes
    -----
    - Charge ordering strictly follows ``site.atom_names``.
    - LJ parameters are stored as-is; functionality can be extended later.
    - Missing values (``None``) for reference energies or proton counts
        are automatically converted to ``0.0`` and ``0``, respectively.

    After this call, all metadata arrays are aligned, contiguous, and ready
    for fast lookup during CpHMD simulation steps.

    Attributes
    ----------
    titration_sites : list of TitrationSite
        All titratable residues and their protonation states.
    atom_indices : list of list of int
        ``atom_indices[i]`` contains all atom indices belonging to titration site ``i``.
    state_charges : list of list of np.ndarray
        ``state_charges[i][k]`` is a NumPy array of charges for titration site ``i``
        in protonation state ``k``. Array order matches ``atom_indices[i]``.
    state_LJ : list of list of dict
        ``state_LJ[i][k][j]`` is a dict (epsilon, sigma) for atom ``j`` in
        site ``i``, state ``k``. Typically a placeholder until LJ variations are enabled.
    state_reference_energies : list of list of float
        ``state_reference_energies[i][k]`` gives the dimensionless reference energy
        (g_k) for state ``k`` of site ``i``.
    state_proton_counts : list of list of int
        ``state_proton_counts[i][k]`` gives the integer proton count of state ``k`` for site ``i``.
    """

    def __init__(self, titration_sites: List[TitrationSite]) -> None:

        self.titration_sites = titration_sites

        # initialize storage
        self.current_states = []
        
        

    def getNumSites(self):
        return len(self.titration_sites)

    def getAtomIndices(self, site_index):
        return self.titration_sites[site_index].getAtomIndices()

    def getCharges(self, site_index, state_index):
        state = self.titration_sites[site_index].protonation_states[state_index]
        return [atom.nonbonded_params.charge for atom in state.atoms]

    def getReferenceEnergy(self, site_index, state_index):
        return self.titration_sites[site_index].protonation_states[state_index].reference_energy

    def getProtonCount(self, site_index, state_index):
        return self.titration_sites[site_index].protonation_states[state_index].proton_count

"""
ARCHITECTURE

titration_data.py
│
├── ProtonationState
├── TitrationSite
├── TitrationManager
└── TitrationData

Class	            Role
ProtonationState	one microstate
TitrationSite	    one residue
TitrationManager	runtime list manager
TitrationData	    fast arrays for MC/NCMC
"""
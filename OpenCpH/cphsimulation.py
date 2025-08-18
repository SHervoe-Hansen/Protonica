"""
cphsimulation.py: Provides the CpHSimulation class to run constant-pH molecular
dynamics (CpHMD) simulations in OpenMM.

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

from openmm.app import Simulation
from openmm import Context
import numpy as np

class CpHSimulation(Simulation):
    def __init__(self, topology, system, integrator, titration_sites, platform=None, platform_properties=None):
        """
        Initialize a constant-pH MD simulation.

        Parameters
        ----------
        topology : app.Topology
            The OpenMM Topology object of the system.
        system : openmm.System
            The OpenMM System object with forces and parameters.
        integrator : openmm.Integrator
            The integrator to use for MD.
        titration_sites : list of TitrationSite
            List of titratable residues with metadata for protonation states.
        platform : openmm.Platform, optional
            Platform to run simulation on (CPU, CUDA, etc.)
        platform_properties : dict, optional
            Properties to pass to platform.
        """
        super().__init__(topology, system, integrator, platform, platform_properties)
        
        self.titration_sites = titration_sites
        
        # Create fast-access arrays for atom indices, charges, and LJ parameters
        self._initialize_titration_metadata()
    
    def _initialize_titration_metadata(self):
        """
        Build internal data structures for quick access to titratable atoms,
        their charge states, and Lennard-Jones (LJ) parameters for MC protonation moves.
        """
        self.atom_indices = []      # Flattened atom indices for each site
        self.state_charges = []     # List of arrays of charges per state
        self.state_LJ = []          # Placeholder for LJ parameters (epsilon, sigma) per state

        for site in self.titration_sites:
            # Flatten all atom indices for this site
            indices = [atom.index for state in site.states for atom in state.atom_list]
            self.atom_indices.append(indices)
            
            # Store charge arrays for all states
            charges = [np.array([atom.charge for atom in state.atom_list]) for state in site.states]
            self.state_charges.append(charges)

            # Placeholder for LJ parameters; currently zeros
            lj_params = [
                {
                    "epsilon": np.zeros(len(state.atom_list)),
                    "sigma": np.zeros(len(state.atom_list))
                }
                for state in site.states
            ]
            self.state_LJ.append(lj_params)


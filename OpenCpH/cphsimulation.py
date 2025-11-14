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

from typing import Optional
from openmm.app import Simulation
import openmm as mm
from openmm import unit as u
from .titration_data import TitrationData
import math
#from ncmc import NCMCMove, LinearProtocol, _cache_state, _restore_state


class CpHSimulation(Simulation):
    """
    Constant-pH molecular dynamics simulation class extending OpenMM Simulation.

    Holds all titration-related data in a separate `titration` object for clarity.
    """

    def __init__(self, topology, system, integrator, titration_sites, platform=None, platform_properties=None):
        """
        Initialize a constant-pH MD simulation.

        Parameters
        ----------
        topology : app.Topology
            OpenMM Topology object of the system.
        system : openmm.System
            OpenMM System object with forces and parameters.
        integrator : openmm.Integrator
            Integrator to use for MD.
        titration_sites : list of TitrationSite
            List of titratable residues with metadata for protonation states.
        platform : openmm.Platform, optional
            Platform to run simulation on (CPU, CUDA, etc.).
        platform_properties : dict, optional
            Properties to pass to platform.
        """
        super().__init__(topology, system, integrator, platform, platform_properties)

        # Store titration metadata in a dedicated object
        self.titration = TitrationData(titration_sites)
        self.titration.build_metadata()

        # Search for NonbondedForce
        for i in range(system.getNumForces()):
            f = system.getForce(i)
            if isinstance(f, mm.NonbondedForce):
                self.nonbonded_force = f
                break
        else:
            raise ValueError("No NonbondedForce found in system!")

        # Search for temperature
        try:
            self.temperature = self.integrator.getTemperature()
        except Exception:
            raise RuntimeError('Integrator must expose getTemperature() to set temperature of system!')

    def setProtonationStateVector(self, state_vector: list):
        """
        Set the protonation states for all titration sites.

        Parameters
        ----------
        state_vector : list of int
            Active state index for each TitrationSite in self.titration.sites
        """
        if len(state_vector) != len(self.titration.titration_sites):
            raise ValueError(
                "Length of state_vector must match number of titration sites.")

        for site, state_idx in zip(self.titration.titration_sites, state_vector):
            site.current_state = state_idx

        self._updateContextParameters()

    def getProtonationStateVector(self) -> list:
        """
        Get the current protonation states as a list of indices.

        Returns
        -------
        list of int
            Index of active state for each TitrationSite
        """
        return [site.current_state for site in self.titration.titration_sites]

    def _updateContextParameters(self):
        """
        Push updated charges and LJ parameters to the OpenMM Context.
        """
        for site in self.titration.titration_sites:
            state = site.states[site.current_state]
            qarr = state.charges  # now a dict: {atom_name: charge}
            ljarr = state.lj_params

            for local_i, atom_idx in enumerate(site.atom_indices):
                atom_name = site.atom_names[local_i]

                # Get current parameters from NonbondedForce
                old_q, old_sig, old_eps = self.nonbonded_force.getParticleParameters(atom_idx)

                # Lookup new charge
                try:
                    q = qarr[atom_name]
                except KeyError:
                    raise KeyError(f"Missing charge for atom '{atom_name}' in protonation state '{state.name}'")

                # Handle LJ safely
                lj = ljarr[local_i]
                sig = lj.get('sigma', old_sig)
                eps = lj.get('epsilon', old_eps)
                if sig is None:
                    sig = old_sig
                if eps is None:
                    eps = old_eps

                self.nonbonded_force.setParticleParameters(atom_idx, q, sig, eps)

        # Commit to Context
        self.nonbonded_force.updateParametersInContext(self.context)

    def setpH(self, pH: float):
        """Set solution pH used in acceptance bias."""
        self.pH = float(pH)

    def getpH(self) -> float:
        """Get solution pH used in acceptance bias."""
        try:
            return self.pH
        except AttributeError:
            raise AttributeError('pH is not set! Use setpH() to set the pH of the simulation!')

    def _kT(self) -> u.Quantity:
        """Return kT in energy units from the system temperature."""
        raise NotImplementedError('Temperature determination not implemented.')

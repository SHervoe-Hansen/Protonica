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

from typing import List
from openmm.app import Simulation
import openmm as mm
from openmm import unit as u
from .titration_data import TitrationData
from OpenCpH.ncmc import NCMCDriver, LinearPerturbationKernel, PropagationKernel

class CpHSimulation(Simulation):
    """
    Constant-pH molecular dynamics simulation class extending OpenMM Simulation.

    Holds all titration-related data in a separate `titration` object for clarity.
    """

    def __init__(self, topology, system, compound_integrator, titration_sites, platform=None,
                 platform_properties=None) -> None:
        """
        Initialize a constant-pH MD simulation.

        Parameters
        ----------
        topology : app.Topology
            OpenMM Topology object of the system.
        system : openmm.System
            OpenMM System object with forces and parameters.
        compound_integrator : openmm.CompoundIntegrator
            Compound integrator containing exactly two integrators; first meant for structural sampling, second meant for non-equilibrium sampling.
        titration_sites : list of TitrationSite
            List of titratable residues with metadata for protonation states.
        platform : openmm.Platform, optional
            Platform to run simulation on (CPU, CUDA, etc.).
        platform_properties : dict, optional
            Properties to pass to platform.
        """
        super().__init__(topology, system, compound_integrator, platform, platform_properties)

        # Store titration metadata in a dedicated object
        self.titration = TitrationData(titration_sites)
        self.titration.build_metadata()

        # Add Non-equilibrium Candidate Monte Carlo (NCMC) driver
        self.ncmc_driver = NCMCDriver(
            perturbation_kernel=LinearPerturbationKernel(),
            propagation_kernel=PropagationKernel(steps_per_segment=0),
            n_segments=4
        )

        # Search for NonbondedForce
        for i in range(system.getNumForces()):
            f = system.getForce(i)
            if isinstance(f, mm.NonbondedForce):
                self.nonbonded_force = f
                break
        else:
            raise ValueError("No NonbondedForce found in system!")

        self.compoundIntegrator = compound_integrator

        # Search for temperature
        try:
            self.temperature = self.compoundIntegrator.getIntegrator(0).getTemperature()
        except AttributeError:
            raise RuntimeError('Molecular dynamics integrator for structural sampling must expose getTemperature().')

        # Check if propagation integrator expose temperature and if so it must be equal to the structural sampling one
        try:
            propagation_integrator_temperature = self.compoundIntegrator.getIntegrator(1).getTemperature()
        except AttributeError:  # We are expecting the integrator to be NVE when getTemperature() is missing.
            pass
        else:
            if propagation_integrator_temperature != self.temperature:
                raise ValueError(
                    "The temperature for the propagation integrator does not match the temperature for the structural sampling integrator.")

    @property
    def titrationSites(self):
        return self.titration.titration_sites

    def setProtonationStateVector(self, state_vector: list) -> None:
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

    def getProtonationStateVector(self) -> List[int]:
        """
        Get the current protonation states as a list of indices.

        Returns
        -------
        list of int
            Index of active state for each TitrationSite
        """
        return [site.current_state for site in self.titration.titration_sites]

    def getProtonationState(self, titratable_residue_idx: int) -> int:
        """
        Get the current protonation state for a titration site.
        Parameters
        ----------
        titratable_residue_idx

        Returns
        -------
        """
        return self.getProtonationStateVector()[titratable_residue_idx]

    def _updateContextParameters(self) -> None:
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

    def setpH(self, pH: float) -> None:
        """Set solution pH used in acceptance bias."""
        self.pH = float(pH)

    def getpH(self) -> float:
        """Get solution pH used in acceptance bias."""
        try:
            return self.pH
        except AttributeError:
            raise AttributeError('pH is not set! Use setpH() to set the pH of the simulation!')

    def _kT(self) -> u.Quantity:
        """Return kT in energy units from the integrator temperature."""
        # TODO: assert we are checking compound integrator
        return u.AVOGADRO_CONSTANT_NA * self.temperature

    def _RT(self) -> u.Quantity:
        """Return RT in energy units from the integrator temperature."""
        # TODO: assert we are checking compound integrator
        return u.MOLAR_GAS_CONSTANT_R * self.temperature

    # ============================================================
    # NCMC SWITCHING FOR PROTONATION STATES
    # ============================================================
    def run_ncmc_switch(
        self,
        site_index: int,
        new_state: int,
        n_segments: int = 4,
        steps_per_segment: int = 0,
    ):
        """
        Run an NCMC switching protocol on a titration site.
        Returns reversible work in kT units.

        Parameters
        ----------
        site_index: int
            Index into self.titrationSites list.
        new_state: int
            Target protonation state (0 or 1).
        n_segments: int
            Number of lambda segments.
        steps_per_segment: int
            MD propagation per segment.
        """

        site = self.titrationSites[site_index]
        old_state = self.getProtonationState(site_index)
        if new_state == old_state:
            raise ValueError("Site is already in requested state.")

        # Extract atom indices for this site
        atom_indices = site.atom_indices

        # Extract charge and LJ parameters for states
        q_from = self.titration.state_charges[site_index][old_state]
        q_to = self.titration.state_charges[site_index][new_state]

        # LJ parameters may or may not be present
        lj_from = self.titration.state_LJ[site_index][old_state]
        lj_to = self.titration.state_LJ[site_index][new_state]

        # Configure driver
        self.ncmc_driver.n_segments = n_segments
        self.ncmc_driver.propagation_kernel.steps_per_segment = steps_per_segment

        # Temperature
        temperature = self.temperature  # you hard-coded this earlier

        # Run NCMC
        W_kT = self.ncmc_driver.run(
            context=self.context,
            compound_integrator=self.compoundIntegrator,
            nonbonded=self.nonbonded_force,
            atom_indices=atom_indices,
            q_from=q_from,
            q_to=q_to,
            lj_from=lj_from,
            lj_to=lj_to,
        )

        # Update internal state AFTER successful NCMC
        site.state = new_state

        return W_kT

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

from typing import List, Optional
import math
import random
from openmm.app import Simulation
import openmm as mm
from openmm import unit as u
from .titration_data import TitrationData
from OpenCpH.ncmc import NCMCDriver, LinearPerturbationKernel, PropagationKernel


def chemical_bias_energy(sim, site_index: int, old_state: int, new_state: int,
                         pKa_lookup: Optional[dict] = None) -> u.Quantity:
    """
    Chemical bias energy (kj/mol) for switching protonation states

    - Each ProtonationState has `reference_energy` (g_k) stored in TitrationData.
      We treat ΔG_ref = G_new - G_old (kJ/mol). We assume g_k stored is in kJ/mol.
    - Proton-count dependent pH bias is included via:
        ΔG_pH = R*T*ln(10) * (pKa - pH) * Δn
      where Δn = n_new - n_old (number of protons added upon going to new state).
      This biases protonation in the usual CpHMD sense. Sign convention:
       - If pH >> pKa, protonation becomes unfavorable (positive ΔG_pH for Δn>0).

    Parameters
    ----------
    sim : CpHSimulation
        Required to access temperature (RT) and pH.
    site_index : int
    old_state : int
    new_state : int
    pKa_lookup : dict

    Returns
    -------
    bias_energy : u.Quantity (kj/mol)
    """
    # reference energy difference
    ref_old = sim.titration.state_reference_energies[site_index][old_state]
    ref_new = sim.titration.state_reference_energies[site_index][new_state]
    delta_ref = (ref_new - ref_old) * u.kilojoule_per_mole

    # proton count
    n_old = sim.titration.state_proton_counts[site_index][old_state]
    n_new = sim.titration.state_proton_counts[site_index][new_state]
    delta_n = int(n_new) - int(n_old)

    # RT in kj/mol (mol-scale)
    RT = sim._RT()

    # pKa handling
    # TODO find out how to store pKa values for this
    pKa = 0.0

    delta_pH_term = RT * math.log(10) * (pKa - sim.getpH()) * delta_n

    return delta_ref + delta_pH_term


class CpHSimulation(Simulation):
    """
    Constant-pH molecular dynamics simulation class extending `openmm.app.Simulation`.

    This class wraps:
        • a standard MD simulation (via Simulation)
        • titration metadata and protonation-state bookkeeping
        • an NCMC driver for nonequilibrium protonation switching

    The `titration` attribute stores all residue-specific information
    (charges, LJ parameters, atom indices, names, …) via `TitrationData`.
    """

    def __init__(self, topology, system, compound_integrator, titration_sites, platform=None,
                 platform_properties=None) -> None:
        """
        Construct a CpH simulation object.

        Parameters
        ----------
        topology : app.Topology
            System topology.
        system : openmm.System
            System containing forces, parameters, and constraints.
        compound_integrator : openmm.CompoundIntegrator
            Must contain **exactly two integrators**:
                index 0: structural sampling MD
                index 1: propagation integrator for NCMC segments
        titration_sites : list of TitrationSite
            Metadata for each titratable residue.
        platform : openmm.Platform, optional
            Compute platform (CUDA, OpenCL, CPU).
        platform_properties : dict, optional
            Platform-specific configuration.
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

    # ----------------------------------------------------------------------
    # Protonation state management
    # ----------------------------------------------------------------------
    def setProtonationStateVector(self, state_vector: list) -> None:
        """
        Set the protonation state of every titration site.

        Parameters
        ----------
        state_vector : list of int
            The active state index for each TitrationSite.
        """
        if len(state_vector) != len(self.titration.titration_sites):
            raise ValueError(
                "Length of state_vector must match number of titration sites.")

        for site, state_idx in zip(self.titration.titration_sites, state_vector):
            site.current_state = state_idx

        self._updateContextParameters()

    def getProtonationStateVector(self) -> List[int]:
        """
        Return the current protonation state index of each titration site.

        Returns
        -------
        list of int
        """
        return [site.current_state for site in self.titration.titration_sites]

    def getProtonationState(self, titratable_residue_idx: int) -> int:
        """
        Return the protonation state index for a single titration site.

        Parameters
        ----------
        titratable_residue_idx : int
            Index into self.titrationSites.

        Returns
        -------
        int
            Active state index.
        """
        return self.getProtonationStateVector()[titratable_residue_idx]

    # ----------------------------------------------------------------------
    # Applying protonation parameters to the Context
    # ----------------------------------------------------------------------
    def _updateContextParameters(self) -> None:
        """
        Push the currently selected protonation-state parameters into the OpenMM Context.

        This updates particle charges and (if provided) σ/ε values in the NonbondedForce.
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

    # ----------------------------------------------------------------------
    # pH handling
    # ----------------------------------------------------------------------
    def setpH(self, pH: float) -> None:
        """Set the solution pH used for acceptance bias evaluation."""
        self.pH = float(pH)

    def getpH(self) -> float:
        """Return the solution pH."""
        try:
            return self.pH
        except AttributeError:
            raise AttributeError("pH has not been set. Call setpH().")

    def _kT(self) -> u.Quantity:
        """Return the thermal energy of the system in kT units."""
        return u.AVOGADRO_CONSTANT_NA * self.temperature

    def _RT(self) -> u.Quantity:
        """Return the thermal energy of the system in RT units."""
        return u.MOLAR_GAS_CONSTANT_R * self.temperature

    # ----------------------------------------------------------------------
    # NCMC switching
    # ----------------------------------------------------------------------
    def run_ncmc_switch(
            self,
            site_index: int,
            new_state: int,
            n_segments: int = 4,
            steps_per_segment: int = 0,
    ) -> u.Quantity:
        """
        Perform an NCMC switching protocol for a single titration site.

        The reversible work is returned in simulation energy units (typically kJ/mol).

        Parameters
        ----------
        site_index : int
            Index of the titration site to switch.
        new_state : int
            Target protonation state index.
        n_segments : int
            Number of λ segments used for switching.
        steps_per_segment : int
            MD propagation steps per segment.

        Returns
        -------
        Quantity
            Reversible work W (energy units).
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

        # Run NCMC
        W = self.ncmc_driver.run(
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

        return W

    def attemptMCMove(self, site_index: Optional[int] = None, n_segments: int = 4, steps_per_segment: int = 0,
                      rng=random.random) -> dict:
        """
        Propose and attempt a single monte-carlo protonation move (single-site).

        Returns a dict with outcome and diagnostics:
          {
            "site_index": int,
            "old_state": int,
            "new_state": int,
            "accepted": bool,
            "work_kJ_per_mol": <Quantity>,
            "bias_kJ_per_mol": <Quantity>,
            "accept_prob": float
          }
        """

        bias_fn = chemical_bias_energy

        # choose site
        n_sites = len(self.titration.titration_sites)
        if n_sites == 0:
            raise RuntimeError("No titration sites available for MC moves.")

        if site_index is None:
            site_index = random.randrange(n_sites)

        site = self.titration.titration_sites[site_index]
        old_state = site.current_state

        # propose a new state uniformly among other states
        possible = [i for i in range(len(site.states)) if i != old_state]
        if not possible:
            # no alternative states available
            return {"site_index": site_index, "old_state": old_state, "new_state": old_state,
                    "accepted": False, "reason": "no_alternative_states"}

        new_state = random.choice(possible)

        # configure ncmc driver
        self.ncmc_driver.n_segments = n_segments
        self.ncmc_driver.propagation_kernel.steps_per_segment = steps_per_segment

        # Prepare the atom indices and parameter arrays expected by the NCMC driver
        atom_indices = site.atom_indices

        # charges (state_charges is a list of numpy arrays per site per state
        q_from = self.titration.state_charges[site_index][old_state]
        q_to = self.titration.state_charges[site_index][new_state]

        # LJ data
        lj_from = None
        lj_to = None
        try:
            lj_from = self.titration.state_LJ[site_index][old_state]
            lj_to = self.titration.state_LJ[site_index][new_state]
        except Exception:
            lj_from = None
            lj_to = None

        # CACHE the simulation state so we can restore on rejection.
        state_cache = self.context.getState(getPositions=True, getVelocities=True)
        pos_cache = state_cache.getPositions(asNumpy=True)
        vel_cache = state_cache.getVelocities(asNumpy=True)

        # Run NCMC switching.
        W = self.ncmc_driver.run(context=self.context, compound_integrator=self.compoundIntegrator,
                                 atom_indices=atom_indices, q_from=q_from, q_to=q_to, lj_from=lj_from, lj_to=lj_to)

        # compute chemical bias (kJ/mol)
        bias = bias_fn(self, site_index, old_state, new_state)

        # β = 1 / (R*T) expressed in 1/(kJ/mol)
        beta = (1.0 / (u.MOLAR_GAS_CONSTANT_R * self.temperature)).value_in_unit(u.mole / u.kilojoule)

        # compute acceptance probability
        # convert W + bias into a plain float in kJ/mol units for math.exp
        delta_G = (W + bias).value_in_unit(u.kilojoule_per_mole)
        try:
            accept_prob = min(1.0, math.exp(-float(beta * float(delta_G))))
        except OverflowError:
            accept_prob = 0.0 if (beta * float(delta_G)) > 0 else 1.0

        u_draw = random.random()
        accepted = (u_draw < accept_prob)

        if accepted:
            # commit new state to internal bookkeeping and push parameters to Context
            site.current_state = new_state
            # update nonbonded parameters in context to reflect new activate state
            self._updateContextParameters()
        else:
            # restore positions/velocities and restore old parameters
            self.context.setPositions(pos_cache)
            self.context.setVelocities(vel_cache)
            # ensured nonbonded parameters reflect the old state
            # set internal state back to old and update context parameters
            site.current_state = old_state
            self._updateContextParameters()

        return {'site_index': site_index, 'old_state': old_state, 'new_state': new_state, 'accepted': accepted,
                'work_kJ_per_mol': W, 'bias_kJ_per_mol': bias, 'accept_prob': accept_prob}


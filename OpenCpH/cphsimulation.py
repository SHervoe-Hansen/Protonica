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
from .protonation import ProtonationController
from .titration import TitrationManager
from .integrator import selectFrozenAtoms, setFrozenAtoms, NCMC_INTEGRATOR_INDEX
from .protonationbuilder import (
    bindNonbondedExceptions, seedExceptionPartition, applyStateExceptions,
)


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
                 platform_properties=None, scheduler=None, freeze: Optional[str] = "solute",
                 reference_model: str = "charge_accumulation",
                 forcefield_water: str = "amber10_tip3p",
                 rejection_velocities: str = "reverse") -> None:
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
                index 0 → structural sampling MD
                index 1 → propagation integrator for NCMC segments
        titration_sites : list of TitrationSite
            Metadata for each titratable residue.
        platform : openmm.Platform, optional
            Compute platform (CUDA, OpenCL, CPU).
        platform_properties : dict, optional
            Platform-specific configuration.
        freeze : {"solute", "titratable", None}, default="solute"
            Which atoms are held fixed during each NCMC switch (only the complement relaxes).
            ``"solute"`` freezes every non-water atom so only the solvent water responds to
            the charge change (the strict "only water relaxes" protocol). ``"titratable"``
            freezes only the residues that host a titratable site -- the minimum that keeps
            the proposal detailed balance valid (the neighbor graph depends only on the
            titrating hydrogens being fixed) -- letting bulk protein, ions, and water relax.
            ``None`` (whole system relaxes) raises ``NotImplementedError``; see
            :func:`OpenCpH.integrator.selectFrozenAtoms`. The mask is applied to the NCMC
            integrator (index 1) only, so regular MD moves everything. Requires ``topology``;
            a topology-less context leaves nothing frozen.
        reference_model : str, default="charge_accumulation"
            Charge-neutrality scheme selecting the reference-energy (Delta G_ref) file, e.g.
            ``"charge_accumulation"`` (Ewald background) or ``"charge_neutralization_K+"``
            (explicit K+ counter-ions). Forwarded to :class:`TitrationManager`.
        forcefield_water : str, default="amber10_tip3p"
            Force-field + water-model combination naming the reference-energy folder.
        rejection_velocities : {"reverse", "reinitialize"}, default="reverse"
            Velocity protocol for a REJECTED NCMC move: ``"reverse"`` flips the momenta (the
            standard NCMC momentum flip) and ``"reinitialize"`` redraws them from the
            Maxwell-Boltzmann distribution. Forwarded to :class:`TitrationManager`.
        """
        # Locate the NonbondedForce up front: the per-state scaled 1-4 exceptions must be
        # reconstructed, and the exception partition seeded, BEFORE the Context freezes it.
        nonbonded_force = None
        for i in range(system.getNumForces()):
            f = system.getForce(i)
            if isinstance(f, mm.NonbondedForce):
                nonbonded_force = f
                break
        if nonbonded_force is None:
            raise ValueError("No NonbondedForce found in system!")

        # Reconstruct the per-state scaled 1-4 exceptions from the force's build state so the
        # 1-4 electrostatics/LJ track each residue's charge as it (de)protonates, then seed
        # the force so every switchable exception is non-excluded when the Context freezes the
        # partition (OpenMM forbids moving an exception across that partition afterwards -- a
        # carboxylate's uncharged syn/anti dummy protons would otherwise be locked off).
        # Needs the topology's bond graph to tell 1-4 pairs from 1-2/1-3 exclusions; a
        # topology-less context (synthetic test systems) or a force without such exceptions
        # leaves the states' exception lists empty and the writers untouched.
        if topology is not None:
            bindNonbondedExceptions(nonbonded_force, topology, titration_sites)
            seedExceptionPartition(nonbonded_force, titration_sites)

        super().__init__(topology, system, compound_integrator, platform, platform_properties)
        self.nonbonded_force = nonbonded_force

        # With the partition frozen (every switchable exception non-excluded), replace the
        # seeds with the actual current-state exceptions; changing values within the
        # non-excluded set is permitted.
        if topology is not None:
            applyStateExceptions(nonbonded_force, titration_sites)
            nonbonded_force.updateParametersInContext(self.context)

        # store integrator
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

        # Freeze the chosen selection during each NCMC switch so only the complement (the
        # solvent water) relaxes. The mask lives on the NCMC integrator (index 1) alone, so
        # regular MD at index 0 still moves every atom. freeze=None raises NotImplementedError
        # (handled in selectFrozenAtoms); a topology-less context can't resolve the selection
        # so nothing is frozen there (only meaningful for synthetic test systems).
        self.freeze = freeze
        self.frozen_atoms = None
        if topology is None:
            if freeze is None:
                selectFrozenAtoms(topology, freeze)   # validate: raises NotImplementedError
        else:
            self.frozen_atoms = selectFrozenAtoms(topology, freeze, titration_sites=titration_sites)
            setFrozenAtoms(
                self.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX),
                self.frozen_atoms,
                system.getNumParticles(),
            )

        # store protonation control in a dedicated object
        self.protonation  = ProtonationController(self, titration_sites)

        # store titration metadata in a dedicated object
        self._titration_data = TitrationData(titration_sites)

        # store titration control (scheduler builds each NCMC stage's proposal sweep;
        # defaults to the two-move base -- single-site + 25% neighbor pair transfers;
        # reference_model/forcefield_water select the Delta G_ref reference-energy file)
        self.titration = TitrationManager(self, scheduler=scheduler,
                                          reference_model=reference_model,
                                          forcefield_water=forcefield_water,
                                          rejection_velocities=rejection_velocities)

    @property
    def titrationSites(self):
        return self.titration.titration_sites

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
        return u.BOLTZMANN_CONSTANT_kB * self.temperature

    def _RT(self) -> u.Quantity:
        """Return the thermal energy of the system in RT units."""
        return u.MOLAR_GAS_CONSTANT_R * self.temperature
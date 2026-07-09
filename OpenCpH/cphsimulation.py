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
from .protonation import ProtonationController
from .titration import TitrationManager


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
                 platform_properties=None, scheduler=None) -> None:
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
        """
        super().__init__(topology, system, compound_integrator, platform, platform_properties)

        # Search and store NonbondedForce
        for i in range(system.getNumForces()):
            f = system.getForce(i)
            if isinstance(f, mm.NonbondedForce):
                self.nonbonded_force = f
                break
        else:
            raise ValueError("No NonbondedForce found in system!")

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

        # store protonation control in a dedicated object
        self.protonation  = ProtonationController(self, titration_sites)

        # store titration metadata in a dedicated object
        self._titration_data = TitrationData(titration_sites)

        # store titration control (scheduler builds each NCMC stage's proposal sweep;
        # defaults to the two-move base -- single-site + 25% neighbor pair transfers)
        self.titration = TitrationManager(self, scheduler=scheduler)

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
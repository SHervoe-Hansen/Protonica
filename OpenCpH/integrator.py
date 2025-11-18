"""
integrator.py: Provides the function to create a compound integrator to propagate
structural sampling and non-equilibrium dynamics for CpHMD simulations in OpenMM.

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

from openmm import unit as u
from openmm import CompoundIntegrator, LangevinMiddleIntegrator, CustomIntegrator


def createCpHMDIntegrator(
        langevin_temperature: u.Quantity = 298.15 * u.kelvin,
        langevin_friction_coeff: u.Quantity = 1.0 / u.picoseconds,
        langevin_stepsize: u.Quantity = 2.0 * u.femtoseconds,
        langevin_constraint_tolerance: float = 1e-5,
        vv_stepsize: u.Quantity = 2.0 * u.femtoseconds,
        vv_constraint_tolerance: float = 1e-5,
) -> CompoundIntegrator:
    """
    Construct the CompoundIntegrator used for Continuous constant-pH MD (CpHMD).

    This helper creates a two-integrator `CompoundIntegrator` that standardises the
    simulation setup and prevents user-side indexing errors. The two integrators are:

    **Index 0 – `LangevinMiddleIntegrator`**
        - Used for equilibrium molecular dynamics between CpHMD protonation attempts.
        - Implements the LFMiddle discretisation
          (J. Phys. Chem. A 2019, 123, 6056–6079).
        - Constraint tolerance can be configured.

    **Index 1 – Custom Velocity-Verlet (VV + RATTLE) Integrator**
        - Used exclusively for propagating the non-equilibrium candidate Monte Carlo
          (NCMC) switching protocol.
        - Implements symplectic velocity Verlet with RATTLE position and velocity
          constraints.
        - Constraint tolerance can be configured.

    Parameters
    ----------
    langevin_temperature : openmm.unit.Quantity, optional
        Target temperature of the Langevin thermostat. Default is 298.15 K.

    langevin_friction_coeff : openmm.unit.Quantity, optional
        Friction coefficient :math:`γ` for the Langevin integrator.
        Default is 1/ps.

    langevin_stepsize : openmm.unit.Quantity, optional
        Time step for the Langevin integrator. Default is 2 fs.

    vv_stepsize : openmm.unit.Quantity, optional
        Time step for the NCMC velocity-Verlet integrator. Default is 2 fs.

    langevin_constraint_tolerance : float, optional
        Constraint tolerance applied to the Langevin integrator. Default is 1e-5.

    vv_constraint_tolerance : float, optional
        Constraint tolerance applied to the NCMC velocity-Verlet integrator. Default is 1e-5.

    Returns
    -------
    CompoundIntegrator
        A fully configured `CompoundIntegrator` with:
        - index 0: LFMiddle Langevin integrator
        - index 1: Velocity-Verlet (RATTLE) NCMC integrator
        Switch the active integrator using:
        ``compound.setCurrentIntegrator(0 or 1)``.

    Notes
    -----
    This function centralises CpHMD integrator construction to ensure that:
    - the integrator ordering is always correct,
    - constraint tolerances are consistent,
    - users cannot accidentally misconfigure integrator indices,
    - NCMC propagation uses a clean, minimal, reproducible VV+RATTLE kernel.

    Examples
    --------
    >>> integrator = createCpHMDIntegrator()
    >>> simulation = Simulation(system, topology, integrator)
    >>> integrator.setCurrentIntegrator(0)   # normal MD
    >>> integrator.setCurrentIntegrator(1)   # NCMC protocol propagation
    """

    # ============================================================
    # Langevin dynamics with LFMiddle discretization
    # ============================================================
    md_integrator = LangevinMiddleIntegrator(langevin_temperature, langevin_friction_coeff, langevin_stepsize)
    md_integrator.setConstraintTolerance(langevin_constraint_tolerance)

    # ============================================================
    # Non-equilibrium candidate move propagator
    # Symplectic Velocity Verlet with RATTLE constraints
    # ============================================================
    ncmc_integrator = CustomIntegrator(vv_stepsize)
    ncmc_integrator.setConstraintTolerance(vv_constraint_tolerance)

    ncmc_integrator.addPerDofVariable('x1', 0)
    # half-step velocity
    ncmc_integrator.addComputePerDof('v', 'v + 0.5*dt*f/m')
    # full-step position
    ncmc_integrator.addComputePerDof('x', 'x + dt*v')
    # save unconstrainted positions and adjust to satisfy constraints
    ncmc_integrator.addComputePerDof('x1', 'x')
    ncmc_integrator.addConstrainPositions()
    # second half-step velocity using forces at new positions, plus RATTLE correction
    ncmc_integrator.addComputePerDof('v', 'v+0.5*dt*f/m+(x-x1)/dt')

    cphmd_compound = CompoundIntegrator()
    cphmd_compound.addIntegrator(md_integrator)  # index 0
    cphmd_compound.addIntegrator(ncmc_integrator)  # index 1
    return cphmd_compound

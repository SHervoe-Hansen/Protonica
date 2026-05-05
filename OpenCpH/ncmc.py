"""
ncmc.py: Non-equilibrium candidate Monte Carlo (NCMC) utilities for CpHMD.

Provides:
- Linear charge interpolation protocol
- NCMC runner that accumulates protocol work
- Small helpers for safely swapping integrators and restoring Context state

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

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import openmm as mm
from openmm import unit as u

from .titration_data import ProtonationState
# ============================================================
# Utility helpers
# ============================================================

def cache_state(context: mm.Context) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cache positions and velocities from an OpenMM context.

    This snapshot is used to restore the system if an NCMC proposal
    is rejected.

    Parameters
    ----------
    context : openmm.Context
        Active OpenMM simulation context.

    Returns
    -------
    cached_state : tuple
        Tuple containing

        - positions : numpy.ndarray
        - velocities : numpy.ndarray
    """

    state = context.getState(getPositions=True, getVelocities=True)

    return (
        state.getPositions(asNumpy=True),
        state.getVelocities(asNumpy=True),
    )


def restore_state(context: mm.Context, cached_state: Tuple[np.ndarray, np.ndarray]) -> None:
    """
    Restore cached positions and velocities to an OpenMM context.

    Parameters
    ----------
    context : openmm.Context
        OpenMM context to modify.

    cached_state : tuple
        Cached positions and velocities returned by ``cache_state``.
    """

    pos, vel = cached_state

    context.setPositions(pos)
    context.setVelocities(vel)


# ============================================================
# Work accumulator
# ============================================================

@dataclass
class WorkAccumulator:
    """
    Accumulate nonequilibrium protocol work.

    The accumulated work is stored in OpenMM energy units
    (kilojoules per mole).
    """

    W: u.Quantity = field(default_factory=lambda: 0.0 * u.kilojoule_per_mole)

    def add(self, dW: u.Quantity) -> None:
        """
        Add a work contribution.

        Parameters
        ----------
        dW : openmm.unit.Quantity
            Incremental work contribution.
        """
        self.W += dW

    def value(self) -> u.Quantity:
        """
        Return accumulated work.

        Returns
        -------
        work : openmm.unit.Quantity
        """
        return self.W

    def reset(self) -> None:
        """Reset accumulated work to zero."""
        self.W = 0.0 * u.kilojoule_per_mole


# ============================================================
# Perturbation implementation
# ============================================================

class LinearPerturbation:
    """
    Apply linear interpolation of particle parameters.

    This class implements the standard alchemical interpolation

        q(λ) = (1 − λ) q₀ + λ q₁

    and optionally performs linear interpolation of Lennard-Jones
    parameters.

    Notes
    -----
    - Only particle parameters are modified.
    - The OpenMM ``NonbondedForce`` must be updated with

          nonbonded.updateParametersInContext(context)

      after applying the perturbation.
    """

    def apply(
            self,
            nonbonded,
            state_from: ProtonationState,
            state_to: ProtonationState,
            lam=0.0,
    ):
        """
        Apply interpolated parameters for a given λ.

        Works with dicts (atom_name -> value) or lists.

        Parameters
        ----------
        nonbonded : openmm.NonbondedForce
        atom_indices : list[int]
            List of atom indices to update
        q_from, q_to : list[float] or dict[str, float]
        lj_from, lj_to : list[dict] or dict[str, dict], optional
        lam : float
            Interpolation parameter (0 ≤ λ ≤ 1)
        atom_names : list[str], optional
            Required if q_from/q_to or lj_from/lj_to are dicts.
        """

        for atom_from,atom_to in zip(state_from.atoms, state_to.atoms):

            # --------------------------
            # Charges
            # --------------------------
            charge_from = atom_from.nonbonded_params.charge
            charge_to = atom_to.nonbonded_params.charge
            charge_interp = (1 - lam) * charge_from + lam * charge_to

            # --------------------------
            # Get existing parameters
            # --------------------------
            sigma_from = atom_from.nonbonded_params.sigma
            epsilon_from = atom_from.nonbonded_params.epsilon

            sigma_to = atom_to.nonbonded_params.sigma
            epsilon_to = atom_to.nonbonded_params.epsilon
            # --------------------------
            # Lennard-Jones (robust)
            # --------------------------

            # Only interpolate if BOTH endpoints exist
            sigma = (1 - lam) * sigma_from + lam * sigma_to

            epsilon = (1 - lam) * epsilon_from + lam * epsilon_to
            # --------------------------
            # Apply parameters
            # --------------------------
            nonbonded.setParticleParameters(
                atom_from.index,
                charge_interp,
                sigma,
                epsilon,
            )


# ============================================================
# Propagation kernel
# ============================================================

@dataclass
class PropagationKernel:
    """
    Control MD propagation between NCMC perturbation steps.

    Attributes
    ----------
    steps_per_segment : int, default=10
        Number of MD integration steps performed after each λ update.
    """

    steps_per_segment: int = 10


# ============================================================
# NCMC Driver
# ============================================================

@dataclass
class NCMCDriver:
    """
    Execute a nonequilibrium switching protocol.

    The protocol performs a sequence of λ updates while accumulating
    nonequilibrium work:

        propagate dynamics
        compute U_old
        update parameters
        compute U_new
        W += U_new − U_old
    """

    propagation_kernel: PropagationKernel = field(default_factory=PropagationKernel)

    n_segments: int = 14

    perturbation: LinearPerturbation = field(default_factory=LinearPerturbation)

    def lambda_schedule(self) -> List[float]:
        """
        Generate a linear λ schedule.

        Returns
        -------
        schedule : list[float]
            λ values from 0 → 1 inclusive.
        """

        return [i / self.n_segments for i in range(self.n_segments + 1)]

    def run(
        self,
        context: mm.Context,
        compound_integrator: mm.CompoundIntegrator,
        nonbonded: mm.NonbondedForce,
        state_from: ProtonationState,
        state_to: ProtonationState,
    ) -> u.Quantity:
        """
        Execute the NCMC switching protocol.

        Returns
        -------
        work : openmm.unit.Quantity
            Total accumulated protocol work.
        """

        lambdas = self.lambda_schedule()

        MD = 0
        NCMC = 1

        compound_integrator.setCurrentIntegrator(NCMC)

        work = WorkAccumulator()


        try:

            for lam_i, lam_j in zip(lambdas[:-1], lambdas[1:]):

                if self.propagation_kernel.steps_per_segment > 0:

                    compound_integrator.step(
                        self.propagation_kernel.steps_per_segment
                    )

                U_old = context.getState(
                    getEnergy=True
                ).getPotentialEnergy()

                self.perturbation.apply(
                    nonbonded,
                    state_from,
                    state_to,
                    lam_j,
                )

                nonbonded.updateParametersInContext(context)

                U_new = context.getState(
                    getEnergy=True
                ).getPotentialEnergy()

                work.add(U_new - U_old)

        finally:

            compound_integrator.setCurrentIntegrator(MD)

        return work.value()


# ============================================================
# NCMC Move
# ============================================================

class NCMCMove:
    """
    Execute a single NCMC protonation-state proposal.

    This class acts as the interface between the titration module
    and the NCMC switching protocol.
    """

    def __init__(
        self,
        context: mm.Context,
        compound_integrator: mm.CompoundIntegrator,
        nonbonded_force: mm.NonbondedForce,
        driver: Optional[NCMCDriver] = None,
    ):
        self.context = context
        self.compound_integrator = compound_integrator
        self.nonbonded = nonbonded_force
        self.driver = driver or NCMCDriver()

    def run(self, proposal, titration_data):
        """
        Run NCMC switching for a general move proposal.

        Supports:
            • single-site moves
            • multi-site moves (pair, cluster, etc.)

        Parameters
        ----------
        proposal : dict
            Move proposal dictionary
        titration_data : TitrationData

        Returns
        -------
        work : Quantity
        cached_state
        """

        cached = cache_state(self.context)

        try:
            # ----------------------------------------
            # Collect all atoms and parameters
            # ----------------------------------------


            old_state = titration_data.titration_sites[proposal["site_index"]].protonation_states[proposal["old_state"]]
            new_state = titration_data.titration_sites[proposal["site_index"]].protonation_states[proposal["new_state"]]

            # ----------------------------------------
            # Run NCMC
            # ----------------------------------------
            
            # TODO: support multi-site moves by passing lists of states to the perturbation and driver
            work = self.driver.run(
                context=self.context,
                compound_integrator=self.compound_integrator,
                nonbonded=self.nonbonded,
                state_from=old_state,
                state_to=new_state,
            )

        except Exception:
            restore_state(self.context, cached)
            raise

        return work, cached

    def reject(self, cached_state):
        """
        Restore cached system state after a rejected move.
        """

        restore_state(self.context, cached_state)

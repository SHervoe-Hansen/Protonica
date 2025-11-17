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
from typing import List, Tuple, Optional
import numpy as np
import openmm as mm
from openmm import unit as u


# ============================================================
# Utility helpers
# ============================================================

@dataclass
class WorkAccumulator:
    """Track accumulated protocol work in OpenMM energy units."""
    W: u.Quantity = field(default_factory=lambda: 0.0 * u.kilojoule_per_mole)

    def add(self, dW: u.Quantity) -> None:
        self.W += dW

    def reset(self) -> None:
        self.W = 0.0 * u.kilojoule_per_mole

    def value(self) -> u.Quantity:
        return self.W


def _cache_state(context: mm.Context) -> Tuple[np.ndarray, np.ndarray]:
    """Cache positions and velocities for rejection"""
    state = context.getState(getPositions=True, getVelocities=True)
    return (state.getPositions(asNumpy=True),
            state.getVelocities(asNumpy=True)
            )


def _restore_state(context: mm.Context, cached: Tuple[np.ndarray, np.ndarray]) -> None:
    """Restore state from cached positions and velocities."""
    pos, vel = cached
    context.setPositions(pos)
    context.setVelocities(vel)


# ============================================================
# Perturbation Kernels
# ============================================================
class PerturbationKernel:
    """
    Base class for protonation-state perturbations.
    Only linear interpolation is implemented at this stage.
    """

    def apply(
            self,
            nonbonded: mm.NonbondedForce,
            atom_indices: List[int],
            q_from: List[float],
            q_to: List[float],
            lj_from: Optional[List[dict]],
            lj_to: Optional[List[dict]],
            lam: float
    ) -> None:
        raise NotImplementedError("Only LinearPerturbationKernel is implemented.")


class LinearPerturbationKernel(PerturbationKernel):
    """
    Linear interpolation kernel for charges (+LJ if provided).
    """

    def apply(
            self,
            nonbonded: mm.NonbondedForce,
            atom_indices: List[int],
            q_from: List[float],
            q_to: List[float],
            lj_from: Optional[List[dict]],
            lj_to: Optional[List[dict]],
            lam: float
    ) -> None:

        for i, atom_idx in enumerate(atom_indices):
            # Charge interpolation
            q0 = q_from[i]
            q1 = q_to[i]
            q_interp = (1 - lam) * q0 + lam * q1

            # Fetch existing parameters (sigma, epsilon)
            old_q, sigma_old, eps_old = nonbonded.getParticleParameters(atom_idx)
            sigma, eps = sigma_old, eps_old

            # Optional LJ interpolation
            if lj_from is not None and lj_to is not None:
                s0 = lj_from[i]["sigma"]
                e0 = lj_from[i]["epsilon"]
                s1 = lj_to[i]["sigma"]
                e1 = lj_to[i]["epsilon"]

                if s0 is not None and s1 is not None:
                    sigma = (1 - lam) * s0 + lam * s1
                if e0 is not None and e1 is not None:
                    eps = (1 - lam) * e0 + lam * e1

            nonbonded.setParticleParameters(atom_idx, q_interp, sigma, eps)


# ============================================================
# Propagation Kernel
# ============================================================
@dataclass
class PropagationKernel:
    """
    Defines how much MD to run at each λ.
    Only stores the number of steps — the actual timestep is dictated
    by the integrator inside the CompoundIntegrator.
    """
    steps_per_segment: int = 0


# ============================================================
# NCMC Driver
# ============================================================
@dataclass
class NCMCDriver:
    """
    Executes an NCMC switching protocol for a single CpH protonation move.

    This is *not* general-purpose NCMC. It is specifically adapted for:
        - Charge & LJ interpolation only
        - No topology changes
    """
    perturbation_kernel: PerturbationKernel = LinearPerturbationKernel()
    propagation_kernel: PropagationKernel = field(default_factory=PropagationKernel())
    n_segments: int = 4  # number of lambda segments

    def _lambda_schedule(self) -> List[float]:
        """Linear lambda schedule."""
        if self.n_segments <= 0:  # instantaneous change
            return [0.0, 1.0]
        return [i / self.n_segments for i in range(self.n_segments + 1)]

    # -----------------------------------------------------
    # Main entry point
    # -----------------------------------------------------
    def run(self, context: mm.Context, compound_integrator: mm.CompoundIntegrator, nonbonded: mm.NonbondedForce,
            atom_indices: List[int], q_from: List[float], q_to: List[float],
            lj_from: Optional[List[dict]], lj_to: Optional[List[dict]], ) -> u.Quantity:
        """
        Perform the NCMC protocol and return work in units of kilojoules per mole.
        Parameters
        ----------
        context
        compound_integrator
        nonbonded
        atom_indices
        q_from
        q_to
        lj_from
        temperature

        Returns
        -------

        """

        # cache system state
        cached = _cache_state(context)

        W = WorkAccumulator()
        lambdas = self._lambda_schedule()

        # Compound integrator indices
        MD_integrator = 0
        NCMC_integrator = 1

        # Switch to NCMC integrator:
        compound_integrator.setCurrentIntegrator(NCMC_integrator)

        # Initial parameters (lambda = 0)
        self.perturbation_kernel.apply(
            nonbonded, atom_indices, q_from, q_to, lj_from, lj_to, lam=0.0)
        nonbonded.updateParametersInContext(context)

        try:
            for lam_i, lam_j in zip(lambdas[:-1], lambdas[1:]):

                # Propagate under current lambda
                if self.propagation_kernel.steps_per_segment > 0:
                    compound_integrator.step(self.propagation_kernel.steps_per_segment)

                U_old = context.getState(getEnergy=True).getPotentialEnergy()

                # Instantaneous update to lambda_j
                self.perturbation_kernel.apply(nonbonded, atom_indices, q_from, q_to, lj_from, lj_to, lam=lam_j)
                nonbonded.updateParametersInContext(context)

                U_new = context.getState(getEnergy=True).getPotentialEnergy()
                W.add(U_new - U_old)
        except Exception:
            # Restore original positions/velocities in case of failure to keep caller safe
            _restore_state(context, cached)
            # Always switch back integrator index before propagating the exception
            compound_integrator.setCurrentIntegrator(MD_integrator)
            raise RuntimeError
        finally:
            # Restore back to MD integrator
            compound_integrator.setCurrentIntegrator(MD_integrator)

        # Return the non-equilibrium work
        return W.value()

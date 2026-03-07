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
from titration_data import TitrationSite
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
    Abstract base class for defining how protonation-state parameters are
    perturbed during an NCMC (Nonequilibrium Candidate Monte Carlo) switch.

    A perturbation kernel defines how particle parameters (charges, Lennard-Jones)
    are interpolated between the 'from' and 'to' protonation states at a given
    λ-value.

    Notes
    -----
    - Currently only linear parameter interpolation is supported, implemented in
      `LinearPerturbationKernel`.
    - Topologies are not modified; only particle parameters in a preexisting
      NonbondedForce are changed.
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
    Apply linearly interpolated particle parameters at a given λ value.

    Parameters
    ----------
    nonbonded : mm.NonbondedForce
        The force object whose particle parameters will be modified.
    atom_indices : list of int
        Atom indices corresponding to the titration site.
    q_from : list of float
        Partial charges of the initial protonation state.
    q_to : list of float
        Partial charges of the proposed protonation state.
    lj_from : list of dict or None
        LJ parameters for the initial state.
        Each dict has keys: {"sigma": float, "epsilon": float}.
    lj_to : list of dict or None
        LJ parameters for the proposed state. Same format as lj_from.
    lam : float
        The interpolation value (0 ≤ λ ≤ 1).

    Notes
    -----
    - If both `lj_from` and `lj_to` are None, only charges are interpolated.
    - The force must be updated with
          nonbonded.updateParametersInContext(context)
      after calling this method.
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
    Specifies how much molecular dynamics propagation is performed between
    perturbation steps of the NCMC protocol.

    Attributes
    ----------
    steps_per_segment : int, default=0
        Number of integrator steps to run at each λ during the switching protocol.
        A value of 0 corresponds to a purely instantaneous protocol (no dynamics).
    """
    steps_per_segment: int = 0


# ============================================================
# NCMC Driver
# ============================================================
@dataclass
class NCMCDriver:
    """
    Driver for performing Nonequilibrium Candidate Monte Carlo (NCMC) switching
    for a protonation-state change in constant-pH molecular dynamics.

    This implementation is specialized for CpHMD:
        - Only particle parameters (charge, LJ) are interpolated.
        - No bonded terms or topology changes occur.
        - Switching is performed using a user-specified lambda schedule and
          propagation kernel.

    Attributes
    ----------
    perturbation_kernel : PerturbationKernel
        Object that defines how parameters are interpolated as a function of λ.
        Defaults to linear charge/LJ interpolation.
    propagation_kernel : PropagationKernel
        Defines how many MD steps to run at each λ-point.
    n_segments : int, default=4
        Number of segments in the λ schedule. A value of N produces N+1 λ-points.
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
        Execute an NCMC switching protocol to compute the nonequilibrium
        work associated with transforming a titration site from an initial
        protonation state to a trial protonation state.

        The protocol proceeds by:
            1. Caching the initial positions and velocities for possible rejection.
            2. Looping over a λ-schedule (0 → 1).
            3. At each λ_i:
                 - Optionally propagate dynamics using the NCMC integrator.
                 - Record the potential energy U_old.
                 - Apply an instantaneous parameter update to λ_{i+1}.
                 - Record U_new.
                 - Accumulate work W += U_new - U_old.
            4. Restoring the MD integrator index.
            5. Returning the total protocol work.

        Parameters
        ----------
        context : mm.Context
            The OpenMM context on which dynamics and parameter updates are performed.
        compound_integrator : mm.CompoundIntegrator
            Must contain two integrators:
                index 0 : the production MD integrator
                index 1 : the NCMC integrator
            The driver automatically switches between them.
        nonbonded : mm.NonbondedForce
            The NonbondedForce whose particle parameters will be interpolated.
        atom_indices : list of int
            Indices of the atoms belonging to the titration site.
        q_from, q_to : list of float
            Partial charges for the initial and final protonation states.
        lj_from, lj_to : list of dict or None
            LJ parameter sets for each atom. May be None if LJ interpolation is disabled.

        Returns
        -------
        work : openmm.unit.Quantity
            Nonequilibrium work accumulated over the protocol, with units of
            kilojoules per mole.

        Raises
        ------
        RuntimeError
            If the protocol fails mid-way. In this case:
              - Integrator index is restored to MD
              - Positions & velocities are restored from cache
              - The exception is propagated upward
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


# input: random titration site | random protation state that's differ from its current one | atom positions
# output: atom positions | protation state | accept or reject

class NCMCInstance:
    """
    Lightweight container for executing a single NCMC proposal attempt.

    This class bundles the OpenMM objects needed to run a protonation-state
    proposal for one titration site and exposes a simple ``run()`` entry point.

    Parameters
    ----------
    context : mm.Context, optional
        Active OpenMM simulation context used for energy evaluations and
        parameter updates.
    compound_integrator : mm.CompoundIntegrator, optional
        Compound integrator containing MD and NCMC propagation integrators.
    nonbonded_force : mm.NonbondedForce, optional
        Nonbonded force object whose per-particle parameters are perturbed.
    titration_site : TitrationSite, optional
        Titration-site object providing current/proposed protonation states.

    Notes
    -----
    All dependencies are optional at construction time but required before
    ``run()`` is called.
    """
    def __init__(
        self,
        context: Optional[mm.Context] = None,
        compound_integrator: Optional[mm.CompoundIntegrator] = None,
        nonbonded_force: Optional[mm.NonbondedForce] = None,
        titration_site: Optional[TitrationSite] = None,
    ):
        self.context = context
        self.compound_integrator = compound_integrator
        self.nonbonded_force = nonbonded_force
        self.titration_site = titration_site

    def _checkContext(self):
        if self.context is None or self.compound_integrator is None or self.nonbonded_force is None or self.titration_site is None:
            raise ValueError("NCMCInstance.__init__(): Arguments are missing. Double check your init call!")
    
    def run(self):
        self._checkContext()
        current_state = self.titration_site.getCurrentState()
        proposed_state = self.titration_site.getRandomState()

        perturbation_kernel = LinearPerturbationKernel()
        propagation_kernel = field(default_factory=PropagationKernel())
        n_segments = 4  # number of lambda segments
        
        # Generate lambda schedule
        if self.n_segments <= 0:  # instantaneous change
            return [0.0, 1.0]
        return [i / self.n_segments for i in range(self.n_segments + 1)]
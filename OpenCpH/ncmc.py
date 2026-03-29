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
            atom_indices,
            q_from,
            q_to,
            lj_from=None,
            lj_to=None,
            lam=0.0,
            atom_names=None,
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

        for i, atom_idx in enumerate(atom_indices):

            # --------------------------
            # Charges
            # --------------------------
            if isinstance(q_from, dict):
                if atom_names is None:
                    raise ValueError("atom_names must be provided for dict charges")

                atom_name = atom_names[i]

                try:
                    qf = q_from[atom_name]
                    qt = q_to[atom_name]
                except KeyError:
                    raise KeyError(f"Missing charge for atom '{atom_name}'")

            else:
                qf = q_from[i]
                qt = q_to[i]

            q_interp = (1 - lam) * qf + lam * qt

            # --------------------------
            # Get existing parameters
            # --------------------------
            old_q, old_sigma, old_eps = nonbonded.getParticleParameters(atom_idx)

            sigma = old_sigma
            epsilon = old_eps

            # --------------------------
            # Lennard-Jones (robust)
            # --------------------------
            if lj_from is not None and lj_to is not None:

                if isinstance(lj_from, dict):
                    if atom_names is None:
                        raise ValueError("atom_names must be provided for dict lj_params")

                    atom_name = atom_names[i]

                    ljf = lj_from.get(atom_name)
                    ljt = lj_to.get(atom_name)

                    if ljf is None or ljt is None:
                        # skip LJ if missing
                        pass
                    else:
                        s0 = ljf.get("sigma")
                        s1 = ljt.get("sigma")

                        e0 = ljf.get("epsilon")
                        e1 = ljt.get("epsilon")

                        # Only interpolate if BOTH endpoints exist
                        if s0 is not None and s1 is not None:
                            sigma = (1 - lam) * s0 + lam * s1

                        if e0 is not None and e1 is not None:
                            epsilon = (1 - lam) * e0 + lam * e1

                else:
                    ljf = lj_from[i]
                    ljt = lj_to[i]

                    s0 = ljf.get("sigma")
                    s1 = ljt.get("sigma")

                    e0 = ljf.get("epsilon")
                    e1 = ljt.get("epsilon")

                    if s0 is not None and s1 is not None:
                        sigma = (1 - lam) * s0 + lam * s1

                    if e0 is not None and e1 is not None:
                        epsilon = (1 - lam) * e0 + lam * e1

            # --------------------------
            # Apply parameters
            # --------------------------
            nonbonded.setParticleParameters(
                atom_idx,
                q_interp,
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
        atom_indices: List[int],
        q_from: List[float],
        q_to: List[float],
        lj_from: Optional[List[dict]] = None,
        lj_to: Optional[List[dict]] = None,
        atom_names=None,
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
                    atom_indices,
                    q_from,
                    q_to,
                    lj_from,
                    lj_to,
                    lam_j,
                    atom_names=atom_names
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
            atom_indices = []
            atom_names = []

            q_from = {}
            q_to = {}

            lj_from = {}
            lj_to = {}

            sites = proposal.get("sites", [proposal["site_index"]])
            old_states = proposal.get("old_states", [proposal["old_state"]])
            new_states = proposal.get("new_states", [proposal["new_state"]])

            for site_idx, old_idx, new_idx in zip(sites, old_states, new_states):

                site = titration_data.titration_sites[site_idx]

                state_old = site.states[old_idx]
                state_new = site.states[new_idx]

                for name, atom_idx in zip(site.atom_names, site.atom_indices):

                    atom_indices.append(atom_idx)
                    atom_names.append(name)

                    # charges
                    q_from[name] = state_old.charges[name]
                    q_to[name] = state_new.charges[name]

                    # LJ (optional)
                    if state_old.lj_params and state_new.lj_params:
                        lj_from[name] = state_old.lj_params.get(name)
                        lj_to[name] = state_new.lj_params.get(name)

            # ----------------------------------------
            # Run NCMC
            # ----------------------------------------
            work = self.driver.run(
                context=self.context,
                compound_integrator=self.compound_integrator,
                nonbonded=self.nonbonded,
                atom_indices=atom_indices,
                q_from=q_from,
                q_to=q_to,
                lj_from=lj_from if lj_from else None,
                lj_to=lj_to if lj_to else None,
                atom_names=atom_names,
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

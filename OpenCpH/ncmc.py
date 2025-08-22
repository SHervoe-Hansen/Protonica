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

from dataclasses import dataclass
from random import betavariate
from typing import Tuple, List
import math
import openmm as mm
from openmm import unit as u


@dataclass
class LinearProtocol:
    """Linear lambda schedule from 0 -> 1 in K segments"""
    K: int  # number of parameter-charge segments

    def lambdas(self) -> List[float]:
        if self.K <= 0:
            return [1]
        # K segments implies K+1 lambda "knots" from 0..1
        return [i / self.K for i in range(self.K + 1)]


def _cache_state(context: mm.Context) -> Tuple:
    """Cache positions and velocities so we can revert on rejection"""
    state = context.getState(getPositions=True, getVelocities=True)
    pos = state.getPositions(asNumpy=True)
    vel = state.getVelocities(asNumpy=True)
    return (pos, vel)


def _restore_state(context: mm.Context, cached: Tuple) -> None:
    pos, vel = cached
    context.setPositions(pos)
    context.setVelocities(vel)


class NCMCMove:
    """
    Execute an NCMC switching move for a single titration site by linearly
    interpolating between two protonation states.

    Protocol work W is accumulated using "instantaneous" parameter updates at
    fixed coordinates between short MD propagation segments:
        for i in segments:
            propagate n_md_steps at lambda_i
            compute U_old(lambda_i)
            set lambda_{i+1} (update parameters)
            compute U_new (lambda_{i+1}
            W += U_new - U_old

    Notes:
        - We interpolate *charges only* here; LJ interpolation hooks are present
          but off by default (kept None -> keep current LJ)
        - This is a practical estimator of protocol work widely used in NCMC practices
    """

    def __init__(self, temperature: u.Quantity, timestep: u.Quantity, steps_per_segment: int = 1):
        self.temperature = temperature
        self.timestep = timestep
        self.steps_per_segment = steps_per_segment

    def _set_interpolated_parameters(self, nonbonded: mm.NonbondedForce, atom_indices: List[int], charges_from,
                                     charges_to, lj_from=None, lj_to=None, lam: float = 0.0):
        """blend charges (and optionally LJ) at lambda and push to context"""
        for idx_local, atom_idx in enumerate(atom_indices)
            q0 = charges_from[idx_local]
            q1 = charges_to[idx_local]
            q = (1.0 - lam) * q0 + lam * q1

            old_q, old_sig, old_eps = nonbonded.getParticleParameters(atom_idx)

            sig = old_sig
            eps = old_eps
            if (lj_from is not None) and (lj_to is not None):
                s0 = lj_from[idx_local]["sigma"]
                e0 = lj_from[idx_local]["epsilon"]
                s1 = lj_to[idx_local]["sigma"]
                e1 = lj_to[idx_local]["epsilon"]
                # Only interpolate if both endpoints provided; else keep old
                if (s0 is not None) and (s1 is not None):
                    sig = (1.0 - lam) * s0 + lam * s1
                if (e0 is not None) and (e1 is not None):
                    eps = (1.0 - lam) * e0 + lam * e1

            nonbonded.setParticleParameters(atom_idx, q, sig, eps)

    def _potential_energy(selfself, context: mm.Context) -> u.Quantity:
        return context.getState(getEnergy=True).getPotentialEnergy()

    def _swap_integrator(self, context: mm.Context, new_integrator: mm.Integrator) -> mm.Integrator:
        """Swap to a temporary integrator, returning the old one to restore later."""
        old_integrator = context.getIntegrator()
        context.setIntegrator()  # TODO: this method does not exist. look into compound integrator or other scheme
        return old_integrator

    def run(self, context: mm.Context, nonbonded: mm.NonbondedForce, atom_indices: List[int], charges_from: List[float],
            charges_to: List[float], lj_from=None, lj_to=None, protocol: LinearProtocol = LinearProtocol(K=4)) -> Tuple[
        float, float]:
        """
        Execute an NCMC charge-switching protocol on the given Context

        Parameters
        ----------
        context
        nonbonded
        atom_indices
        charges_from
        charges_to
        lj_from
        lj_to
        protocol

        Returns
        -------
        (W_kT, W_energy)
            W_kT: dimensionless protocol work (W / (k_B T))
            w_energy: work with energy units (same as system units)
        """
        beta = 1.0 / u.MOLAR_GAS_CONSTANT_R * self.temperature
        beta = beta.value_in_unit(1 / u.kilojoule_per_mole)

        # Cache state to allow rejection
        cached = _cache_state(context)

        # Temporary small-step integrator for the switching path
        ncmc_integrator = RelaxationProtocol  # TODO: this is not yet implemented - use MatubayasiTopIntegrator or something from OpenMMTools
        old_integrator = self._swap_integrator(context, ncmc_integrator)

        # Ensure we start at lambda=0
        self._set_interpolated_parameters(nonbonded, atom_indices, charges_from, charges_to, lj_from, lj_to, lam=0.0)
        nonbonded.updateParametersInContext(context)

        lambdas = protocol.lambdas()
        W = 0.0 * u.kilojoule_per_mole  # accumulate in energy units

        try:
            # Compute U at initial lambda
            U_prev = self._potential_energy(context)

            for i in range(len(lambdas) - 1):
                lam_i = lambdas[i]
                lam_ip1 = lambdas[i + 1]

                # Propagate at lam_i
                if self.steps_per_segment > 1:
                    ncmc_integrator.step(self.steps_per_segment)

                # U_old at lam_i (current parameters, current coordinates)
                U_old = self._potential_energy(context)

                # Instantaneous parameter change to lam_{i+1} at fixed coordinates
                self._set_interpolated_parameters(nonbonded, atom_indices, charges_from, lj_from, lj_to, lam=lam_ip1)

                # Unew at lam_{i+1} (same coordiantes)
                U_new = self._potential_energy(context)

                # Protocol work increment
                dW = (U_new - U_old)
                W += dW

                U_prev = U_new

        finally:
            # Restore the original integrator regardless of success
            context.setIntegrator(
                old_integrator)  # TODO: this method does not exist. look into compound integrator or other scheme

        W_kT = W.value_in_unit(u.kilojoule_per_mole) * beta
        return (float(W_kT), W)

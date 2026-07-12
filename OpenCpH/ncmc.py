"""
ncmc.py: Nonequilibrium candidate Monte Carlo (NCMC) utilities for constant-pH molecular
dynamics (CpHMD) simulations in OpenMM. Provides the linear charge/Lennard-Jones switching
perturbation, the driver that runs the switching protocol while accumulating nonequilibrium
work, the NCMCMove wrapping a single protonation-state proposal (including the rejected-move
velocity protocol -- momentum flip or Maxwell-Boltzmann reinitialization), and small helpers
for swapping integrators and caching/restoring Context state.

This software is part of the Protonica project, which provides a Python-based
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

from .titration_data import Atom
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
            atoms_from: List[Atom],
            atoms_to: List[Atom],
            lam=0.0,
    ):
        """
        Apply interpolated nonbonded parameters for a given λ.

        Charge, sigma, and epsilon are linearly interpolated per atom between
        the ``atoms_from`` state (λ=0) and the ``atoms_to`` state (λ=1) and
        written into ``nonbonded`` in place. The caller must then call
        ``nonbonded.updateParametersInContext(context)`` to push the change to
        the Context.

        Parameters
        ----------
        nonbonded : openmm.NonbondedForce
            Force whose particle parameters are updated in place.
        atoms_from : list[Atom]
            Atoms of the initial state (topology indices + nonbonded params).
        atoms_to : list[Atom]
            Atoms of the target state; must align 1:1 with ``atoms_from`` by index.
        lam : float, default=0.0
            Interpolation parameter (0 ≤ λ ≤ 1).

        Raises
        ------
        ValueError
            If ``atoms_from`` and ``atoms_to`` differ in length, or a paired atom's index
            does not match.
        RuntimeError
            If an atom has no topology index (its state was never bound to a system).
        """

        # --------------------------
        # Sanity checks
        # --------------------------
        if len(atoms_from) != len(atoms_to):
            raise ValueError(
                f"atoms_from ({len(atoms_from)}) and atoms_to ({len(atoms_to)}) size mismatch"
            )

        for a, b in zip(atoms_from, atoms_to):
            if a.index != b.index:
                raise ValueError(
                    f"Atom index mismatch: {a.index} != {b.index}"
                )

        # --------------------------
        # Apply interpolation
        # --------------------------
        for atom_from, atom_to in zip(atoms_from, atoms_to):
            index = atom_from.index
            if index is None:
                raise RuntimeError(
                    f"Atom {atom_from.name!r} has no topology index; its protonation state "
                    f"was never bound to a system. Build sites with the ProtonationBuilder first."
                )

            charge_from = atom_from.nonbonded_params.charge
            charge_to = atom_to.nonbonded_params.charge

            charge = (1 - lam) * charge_from + lam * charge_to

            sigma_from = atom_from.nonbonded_params.sigma
            sigma_to = atom_to.nonbonded_params.sigma

            epsilon_from = atom_from.nonbonded_params.epsilon
            epsilon_to = atom_to.nonbonded_params.epsilon

            sigma = (1 - lam) * sigma_from + lam * sigma_to
            epsilon = (1 - lam) * epsilon_from + lam * epsilon_to

            nonbonded.setParticleParameters(
                index,
                charge,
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

    def run(self, context, compound_integrator, nonbonded, atoms_from, atoms_to):
        """
        Execute the NCMC switching protocol.

        Steps the switching integrator (index 1) through the λ schedule -- propagating for
        ``steps_per_segment`` steps per segment, perturbing the nonbonded parameters, and
        accumulating each instantaneous energy change as protocol work. The structural-MD
        integrator (index 0) is always restored on exit.

        Parameters
        ----------
        context : openmm.Context
            The context whose state is propagated and whose energy is read.
        compound_integrator : openmm.CompoundIntegrator
            Two-integrator compound; its index-1 (NCMC) integrator is stepped here.
        nonbonded : openmm.NonbondedForce
            The force whose particle parameters are interpolated along λ.
        atoms_from, atoms_to : list of Atom
            The initial (λ=0) and target (λ=1) per-atom nonbonded parameters.

        Returns
        -------
        openmm.unit.Quantity
            The total accumulated protocol work.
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

                self.perturbation.apply(nonbonded, atoms_from, atoms_to, lam_j)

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

    This class acts as the interface between the titration module and the NCMC switching
    protocol. On a REJECTED move it also applies the velocity protocol required to keep the
    nonequilibrium candidate Monte Carlo chain in detailed balance (see :meth:`reject`).

    Parameters
    ----------
    context : openmm.Context
        The simulation context whose parameters and coordinates the switch modifies.
    compound_integrator : openmm.CompoundIntegrator
        The two-integrator compound (index 0 = MD, index 1 = NCMC propagator).
    nonbonded_force : openmm.NonbondedForce
        The force whose per-particle parameters the switch interpolates.
    driver : NCMCDriver, optional
        The switching-protocol driver; a default :class:`NCMCDriver` is created if omitted.
    rejection_velocities : {"reverse", "reinitialize"}, default="reverse"
        How velocities are handled when a move is REJECTED (see :meth:`reject`).
        ``"reverse"`` flips the cached momenta -- the standard NCMC momentum flip;
        ``"reinitialize"`` redraws them from the Maxwell-Boltzmann distribution, a velocity
        Gibbs move that makes the flip unnecessary (and requires ``temperature``).
    temperature : openmm.unit.Quantity, optional
        Target temperature for the ``"reinitialize"`` Maxwell-Boltzmann draw. Required, and
        only used, when ``rejection_velocities == "reinitialize"``.

    Raises
    ------
    ValueError
        If ``rejection_velocities`` is not one of the allowed values, or ``"reinitialize"``
        is requested without a ``temperature``.
    """

    def __init__(
        self,
        context: mm.Context,
        compound_integrator: mm.CompoundIntegrator,
        nonbonded_force: mm.NonbondedForce,
        driver: Optional[NCMCDriver] = None,
        rejection_velocities: str = "reverse",
        temperature: Optional[u.Quantity] = None,
    ):
        if rejection_velocities not in ("reverse", "reinitialize"):
            raise ValueError(
                f"rejection_velocities must be 'reverse' or 'reinitialize', "
                f"got {rejection_velocities!r}."
            )
        if rejection_velocities == "reinitialize" and temperature is None:
            raise ValueError(
                "rejection_velocities='reinitialize' requires a temperature for the "
                "Maxwell-Boltzmann velocity draw."
            )
        self.context = context
        self.compound_integrator = compound_integrator
        self.nonbonded = nonbonded_force
        self.driver = driver or NCMCDriver()
        self.rejection_velocities = rejection_velocities
        self.temperature = temperature

    def run(self, proposal, titration_data):
        """
        Run the NCMC switch for one proposal, returning the work and a pre-switch snapshot.

        Caches the current ``(positions, velocities)``, assembles the per-atom nonbonded
        parameters of the proposal's old and new states across all its sites, and drives the
        switching protocol. On any failure the cached state is restored before re-raising. On
        success the Context is left in the SWITCHED state (new charges, propagated
        coordinates); the caller either accepts it as-is or calls :meth:`reject` to revert.

        Parameters
        ----------
        proposal : Proposal
            The protonation-state change to switch into, via its ``sites`` / ``old_states`` /
            ``new_states``.
        titration_data : TitrationData
            Supplies the per-site protonation states referenced by the proposal.

        Returns
        -------
        work : openmm.unit.Quantity
            The accumulated NCMC protocol work.
        cached_state : tuple
            The ``(positions, velocities)`` snapshot taken before the switch, to be passed to
            :meth:`reject` on rejection.
        """

        cached = cache_state(self.context)

        try:
            sites = proposal.sites
            old_states = proposal.old_states
            new_states = proposal.new_states

            atoms_from = []
            atoms_to = []

            for site_idx, old_idx, new_idx in zip(sites, old_states, new_states):
                site = titration_data.titration_sites[site_idx]

                s_from = site.protonation_states[old_idx]
                s_to = site.protonation_states[new_idx]

                atoms_from.extend(s_from.atoms)
                atoms_to.extend(s_to.atoms)

            work = self.driver.run(
                context=self.context,
                compound_integrator=self.compound_integrator,
                nonbonded=self.nonbonded,
                atoms_from=atoms_from,
                atoms_to=atoms_to,
            )

        except Exception:
            restore_state(self.context, cached)
            raise

        return work, cached

    def reject(self, cached_state):
        """
        Restore the system after a rejected move, applying the velocity protocol.

        The candidate came from a deterministic, time-reversible switching protocol, so
        simply restoring the pre-switch state ``(x_0, v_0)`` would NOT preserve the
        equilibrium distribution -- the momentum has to be handled explicitly (Nilmeier et
        al., PNAS 2011). Positions are always restored to ``x_0``; the velocities are then
        set according to ``self.rejection_velocities``:

        * ``"reverse"`` -- flipped to ``-v_0`` (the standard NCMC momentum flip; required for
          detailed balance when velocities are carried across moves rather than resampled).
        * ``"reinitialize"`` -- redrawn from the Maxwell-Boltzmann distribution at
          ``self.temperature``. Because that distribution is symmetric in ``v``, resampling
          makes the momentum flip unnecessary; this is a velocity Gibbs move.

        Parameters
        ----------
        cached_state : tuple
            The ``(positions, velocities)`` snapshot from :func:`cache_state`, taken before
            the switch.
        """
        positions, velocities = cached_state
        self.context.setPositions(positions)
        if self.rejection_velocities == "reverse":
            self.context.setVelocities(-velocities)                 # (x_0, -v_0): momentum flip
        else:  # "reinitialize"
            self.context.setVelocitiesToTemperature(self.temperature)   # fresh Maxwell-Boltzmann

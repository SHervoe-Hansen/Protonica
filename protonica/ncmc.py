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

Institution: The University of Osaka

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

from .titration_data import Atom, ExceptionParams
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
        - periodic box vectors : openmm.unit.Quantity
    """

    state = context.getState(getPositions=True, getVelocities=True)

    return (
        state.getPositions(asNumpy=True),
        state.getVelocities(asNumpy=True),
        state.getPeriodicBoxVectors(),
    )


def restore_state(context: mm.Context, cached_state: Tuple[np.ndarray, np.ndarray]) -> None:
    """
    Restore cached positions and velocities to an OpenMM context.

    Parameters
    ----------
    context : openmm.Context
        OpenMM context to modify.

    cached_state : tuple
        Cached positions, velocities, and periodic box vectors returned by ``cache_state``.
    """

    pos, vel, box = cached_state

    # Restore the box first (a barostat move during the switch would otherwise not be reverted on
    # rejection), then the positions and velocities.
    context.setPeriodicBoxVectors(*box)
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

    The same linear interpolation is applied to any scaled 1-4 non-bonded exceptions
    that involve the titrating atoms, so the 1-4 electrostatics/LJ track the particle
    charges along the switch. Interpolating the endpoint exception parameters is exact
    at both endpoints (so the sampled distribution is unaffected) and coincides with
    interpolating the underlying charges whenever only one partner of the pair titrates
    -- the common case; when both partners titrate the paths differ only by a
    correctness-neutral quadratic term that affects protocol-work variance alone.

    Notes
    -----
    - Particle parameters and scaled 1-4 exceptions are modified.
    - The OpenMM ``NonbondedForce`` must be updated with

          nonbonded.updateParametersInContext(context)

      after applying the perturbation.
    """

    def apply(
            self,
            nonbonded: mm.NonbondedForce,
            atoms_from: List[Atom],
            atoms_to: List[Atom],
            lam: float = 0.0,
            exceptions_from: Optional[List[ExceptionParams]] = None,
            exceptions_to: Optional[List[ExceptionParams]] = None,
    ) -> None:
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
        exceptions_from : list[ExceptionParams], optional
            Scaled 1-4 exceptions of the initial state. When given (together with
            ``exceptions_to``) each exception's ``chargeProd``/``sigma``/``epsilon`` is
            linearly interpolated and written via ``setExceptionParameters``. Omit (or pass
            ``None``) to interpolate particle parameters only.
        exceptions_to : list[ExceptionParams], optional
            Scaled 1-4 exceptions of the target state; must align 1:1 with
            ``exceptions_from`` by exception index.

        Raises
        ------
        ValueError
            If ``atoms_from`` and ``atoms_to`` differ in length, a paired atom's index does
            not match, or the exception lists differ in length or exception index.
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

        # --------------------------
        # Interpolate scaled 1-4 exceptions (if provided)
        # --------------------------
        if exceptions_from is None or exceptions_to is None:
            return

        if len(exceptions_from) != len(exceptions_to):
            raise ValueError(
                f"exceptions_from ({len(exceptions_from)}) and exceptions_to "
                f"({len(exceptions_to)}) size mismatch"
            )

        for exc_from, exc_to in zip(exceptions_from, exceptions_to):
            if exc_from.exception_index != exc_to.exception_index:
                raise ValueError(
                    f"Exception index mismatch: {exc_from.exception_index} != "
                    f"{exc_to.exception_index}"
                )

            charge_prod = (1 - lam) * exc_from.charge_product + lam * exc_to.charge_product
            sigma = (1 - lam) * exc_from.sigma + lam * exc_to.sigma
            epsilon = (1 - lam) * exc_from.epsilon + lam * exc_to.epsilon

            nonbonded.setExceptionParameters(
                exc_from.exception_index,
                exc_from.particle1,
                exc_from.particle2,
                charge_prod,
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
    steps_per_segment : int, default=50
        Number of MD integration steps performed after each λ update. The default of 50
        (paired with ``NCMCDriver.n_segments = 400``) is the ~40 ps switch validated to give a
        usable acceptance rate; shorten it to trade acceptance for speed.
    """

    steps_per_segment: int = 50


# ============================================================
# NCMC Driver
# ============================================================

@dataclass
class NCMCDriver:
    """
    Execute a nonequilibrium switching protocol.

    Each segment is perturb -> accumulate work -> propagate: advance λ at fixed
    coordinates and record the work increment, then relax the coordinates at the
    new λ (which does no work):

        compute U_old            (at the current λ)
        update parameters        (perturb λ_i -> λ_j, at fixed coordinates)
        compute U_new            (at the new λ)
        W += U_new − U_old       (the work increment)
        propagate dynamics       (relax the coordinates at the new λ)
    """

    propagation_kernel: PropagationKernel = field(default_factory=PropagationKernel)

    # 400 perturbation steps (with steps_per_segment=50) is the validated ~40 ps switch.
    n_segments: int = 400

    perturbation: LinearPerturbation = field(default_factory=LinearPerturbation)

    def __post_init__(self):
        if self.n_segments < 1:
            raise ValueError(
                f"n_segments must be >= 1 (got {self.n_segments}); n_segments=1 is the "
                f"instantaneous limit, a single lambda step from 0 to 1."
            )

    def lambda_schedule(self) -> List[float]:
        """
        Generate a linear λ schedule.

        Returns
        -------
        schedule : list[float]
            λ values from 0 → 1 inclusive.
        """

        return [i / self.n_segments for i in range(self.n_segments + 1)]

    def run(self, context: mm.Context, compound_integrator: mm.CompoundIntegrator,
            nonbonded: mm.NonbondedForce, atoms_from: List[Atom], atoms_to: List[Atom],
            exceptions_from: Optional[List[ExceptionParams]] = None,
            exceptions_to: Optional[List[ExceptionParams]] = None) -> u.Quantity:
        """
        Execute the NCMC switching protocol.

        Steps the switching integrator (index 1) through the λ schedule -- propagating for
        ``steps_per_segment`` steps per segment, perturbing the nonbonded parameters, and
        accumulating each instantaneous energy change as protocol work. The structural-MD
        integrator (index 0) is always restored on exit, as are the context's step count and
        time: the switch is a Monte Carlo move, so its propagation must not advance the
        structural-sampling clock (``Simulation.currentStep`` is ``context.getStepCount()``,
        and both it and the context time would otherwise accumulate NCMC steps, including
        those of rejected switches).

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
        exceptions_from, exceptions_to : list of ExceptionParams, optional
            The initial (λ=0) and target (λ=1) scaled 1-4 exception parameters, interpolated
            in step with the particle parameters. Omit to interpolate particles only.

        Returns
        -------
        openmm.unit.Quantity
            The total accumulated protocol work.
        """

        def apply_at(lam: float) -> None:
            # Perturb to fraction lam by writing the interpolated per-particle and 1-4 parameters
            # into the force, then flush them to the Context.
            self.perturbation.apply(nonbonded, atoms_from, atoms_to, lam,
                                    exceptions_from, exceptions_to)
            nonbonded.updateParametersInContext(context)

        return self._drive(context, compound_integrator, apply_at)

    def run_offsets(self, context: mm.Context, compound_integrator: mm.CompoundIntegrator,
                    lambdas, plan) -> u.Quantity:
        """
        Execute the NCMC switching protocol by driving ``NonbondedForce`` global parameters.

        Identical to :meth:`run` except the perturbation at each lambda is applied through
        parameter offsets: for every ``(site_index, from_state, to_state)`` in ``plan`` the site's
        global parameters are set to their interpolated values with ``Context.setParameter``. No
        ``updateParametersInContext`` is issued (the offsets are recomputed on the next energy
        evaluation) and the force's base parameters are never touched.

        Parameters
        ----------
        context : openmm.Context
            The context whose state is propagated and whose energy is read.
        compound_integrator : openmm.CompoundIntegrator
            Two-integrator compound; its index-1 (NCMC) integrator is stepped here.
        lambdas : ProtonationLambdas
            The map owning the sites' global parameters (see :mod:`protonica.offsets`).
        plan : list of tuple of (int, int, int)
            ``(site_index, from_state, to_state)`` for each site the proposal switches.

        Returns
        -------
        openmm.unit.Quantity
            The total accumulated protocol work.
        """
        def apply_at(lam: float) -> None:
            for site_index, from_state, to_state in plan:
                for name, value in lambdas.interpolated(
                        site_index, from_state, to_state, lam).items():
                    context.setParameter(name, value)

        return self._drive(context, compound_integrator, apply_at)

    def _drive(self, context: mm.Context, compound_integrator: mm.CompoundIntegrator,
               apply_at) -> u.Quantity:
        """
        Run the shared switching loop, applying the perturbation via ``apply_at(lam)``.

        ``apply_at`` is the only difference between the direct-write (:meth:`run`) and
        parameter-offset (:meth:`run_offsets`) paths; everything else -- the lambda schedule, the
        perturb -> work -> propagate ordering, selecting the NCMC integrator, and restoring the
        structural-sampling clock -- is shared. See :meth:`run` for the protocol details.
        """
        lambdas = self.lambda_schedule()

        MD = 0
        NCMC = 1

        # Snapshot the structural-sampling clock before the switch: its propagation steps are Monte
        # Carlo machinery, not production MD, so the context step count and time are restored in the
        # finally below (on accept, reject, and error alike).
        step_count_before = context.getStepCount()
        time_before = context.getState().getTime()

        compound_integrator.setCurrentIntegrator(NCMC)

        work = WorkAccumulator()

        try:
            # Assert the lambda=0 endpoint before the first segment so the switch is correct even if
            # the caller left the context in another state. In production the context is already at
            # lambda=0, so this is a no-op and adds nothing to the accumulated work.
            apply_at(lambdas[0])

            for lam_i, lam_j in zip(lambdas[:-1], lambdas[1:]):

                # Perturbation: advance lambda (lam_i -> lam_j) at FIXED coordinates and record the
                # work increment U_{lam_j}(x) - U_{lam_i}(x). This is the only step that does protocol
                # work, and it is evaluated before the propagation below moves the coordinates.
                U_old = context.getState(getEnergy=True).getPotentialEnergy()

                apply_at(lam_j)

                U_new = context.getState(getEnergy=True).getPotentialEnergy()

                work.add(U_new - U_old)

                # Propagation: relax the coordinates at the NEW lambda (does no protocol work). It
                # follows the perturbation and work, so each segment is perturb -> work -> propagate.
                if self.propagation_kernel.steps_per_segment > 0:
                    compound_integrator.step(self.propagation_kernel.steps_per_segment)

        finally:
            compound_integrator.setCurrentIntegrator(MD)
            context.setStepCount(step_count_before)
            context.setTime(time_before)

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
    lambdas : ProtonationLambdas, optional
        When given, the switch is driven through parameter offsets
        (:meth:`NCMCDriver.run_offsets`): each proposal site's global parameters are interpolated
        along the switch, with no per-particle writes and no ``updateParametersInContext``. ``None``
        (default) selects the direct-write path (:meth:`NCMCDriver.run`).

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
        lambdas=None,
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
        self._lambdas = lambdas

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

            if self._lambdas is not None:
                # Parameter-offset path: drive each site's global parameters along its
                # from -> to edge; no per-particle writes and no updateParametersInContext.
                plan = list(zip(sites, old_states, new_states))
                work = self.driver.run_offsets(
                    context=self.context,
                    compound_integrator=self.compound_integrator,
                    lambdas=self._lambdas,
                    plan=plan,
                )
            else:
                atoms_from = []
                atoms_to = []
                exceptions_from = []
                exceptions_to = []

                for site_idx, old_idx, new_idx in zip(sites, old_states, new_states):
                    site = titration_data.titration_sites[site_idx]

                    s_from = site.protonation_states[old_idx]
                    s_to = site.protonation_states[new_idx]

                    atoms_from.extend(s_from.atoms)
                    atoms_to.extend(s_to.atoms)

                    # Every state of a site carries its exceptions in the same order, so the
                    # from/to lists align 1:1 by exception index for the interpolation.
                    exceptions_from.extend(s_from.exceptions)
                    exceptions_to.extend(s_to.exceptions)

                work = self.driver.run(
                    context=self.context,
                    compound_integrator=self.compound_integrator,
                    nonbonded=self.nonbonded,
                    atoms_from=atoms_from,
                    atoms_to=atoms_to,
                    exceptions_from=exceptions_from,
                    exceptions_to=exceptions_to,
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
            The ``(positions, velocities, box vectors)`` snapshot from :func:`cache_state`, taken before
            the switch.
        """
        positions, velocities, box = cached_state
        self.context.setPeriodicBoxVectors(*box)                    # revert any barostat box change
        self.context.setPositions(positions)
        if self.rejection_velocities == "reverse":
            self.context.setVelocities(-velocities)                 # (x_0, -v_0): momentum flip
        else:  # "reinitialize"
            self.context.setVelocitiesToTemperature(self.temperature)   # fresh Maxwell-Boltzmann

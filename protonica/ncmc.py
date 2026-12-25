"""
ncmc.py: Nonequilibrium candidate Monte Carlo (NCMC) utilities for constant-pH molecular
dynamics (CpHMD) simulations in OpenMM. Provides the linear charge/Lennard-Jones switching
perturbation, the driver that runs the switching protocol while accumulating nonequilibrium
work, the NCMCMove wrapping a single protonation-state proposal (including the rejected-move
velocity protocol -- momentum flip or Maxwell-Boltzmann reinitialization), and small helpers
for swapping integrators, caching/restoring Context state, and holding any barostat or thermostat
inactive so the switch runs at fixed volume with momenta of its own.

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

import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, List, Optional, Tuple

import numpy as np
import openmm as mm
from openmm import unit as u

from ._quantities import checkedCount
from .integrator import (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX, NCMC_FRICTION_VARIABLE, NCMC_MOBILE_VARIABLE,
                         FREEZE_SELECTIONS, LATE_VIRTUAL_SITE_PLATFORMS, hasVirtualSites,
                         SEGMENT_ORDER_PERTURB_FIRST, SEGMENT_ORDER_SYMMETRIC,
                         armNCMCSwitch, ncmcOnDeviceSwitch, readNCMCWork, splitPropagation)
from .titration_data import Atom, ExceptionParams
# ============================================================
# Utility helpers
# ============================================================

def cacheState(context: mm.Context) -> Tuple[np.ndarray, np.ndarray]:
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
    cachedState : tuple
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


def restoreState(context: mm.Context, cachedState: Tuple[np.ndarray, np.ndarray]) -> None:
    """
    Restore cached positions and velocities to an OpenMM context.

    Parameters
    ----------
    context : openmm.Context
        OpenMM context to modify.

    cachedState : tuple
        Cached positions, velocities, and periodic box vectors returned by ``cacheState``.
    """

    pos, vel, box = cachedState

    # Restore the box first (a barostat move during the switch would otherwise not be reverted on
    # rejection), then the positions and velocities.
    context.setPeriodicBoxVectors(*box)
    context.setPositions(pos)
    context.setVelocities(vel)


#: the structural integrators that keep the velocity half a step behind the positions (leapfrog): a
#: switch converts their velocities to synchronous ones and back, and a rejection reverses them with
#: :func:`leapfrogReversedVelocities` (OpenMM's LangevinIntegrator subclasses LangevinMiddleIntegrator)
LEAPFROG_INTEGRATORS = (mm.LangevinMiddleIntegrator, mm.LangevinIntegrator, mm.VerletIntegrator)


def particleMasses(context: mm.Context) -> np.ndarray:
    """The masses of a context's particles, in daltons."""
    system = context.getSystem()
    return np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles())])


def leapfrogKick(context: mm.Context, stepSize: u.Quantity, masses: Optional[np.ndarray] = None,
                  groups: int = -1) -> np.ndarray:
    """
    One kick of a leapfrog integrator at the context's positions and state, ``dt F(x)/m`` in nm/ps, from
    the forces of ``groups`` (the integrator's integration force groups); zero on massless particles.
    """
    masses = particleMasses(context) if masses is None else masses
    forces = (context.getState(getForces=True, groups=groups).getForces(asNumpy=True)
              .value_in_unit(u.kilojoule_per_mole / u.nanometer))
    kick = np.zeros_like(forces)
    moving = masses > 0.0
    kick[moving] = stepSize.value_in_unit(u.picosecond) * forces[moving] / masses[moving, None]
    return kick


def _nm_per_ps(velocities) -> np.ndarray:
    if isinstance(velocities, u.Quantity):
        velocities = velocities.value_in_unit(u.nanometer / u.picosecond)
    return np.asarray(velocities, dtype=float)


def leapfrogReversedVelocities(context: mm.Context, velocities, stepSize: u.Quantity,
                                 masses: Optional[np.ndarray] = None, groups: int = -1) -> u.Quantity:
    """
    The momentum reversal of a leapfrog integrator's state ``(x(t), v)`` at the context's positions.

    A leapfrog integrator -- OpenMM's ``LangevinMiddleIntegrator``, which
    :func:`~protonica.integrator.createCpHMDIntegrator` uses for the structural sampling, and its
    ``LangevinIntegrator`` and ``VerletIntegrator`` -- keeps the velocity half a step behind the
    positions, ``v = v(t - dt/2)``; its synchronous velocity is ``v + dt F(x)/2m``. Its trajectory through
    ``x(t)`` runs backwards from ``-v(t + dt/2) = -(v(t - dt/2) + dt F(x(t))/m)``, the synchronous
    velocity negated and converted back: that map is the integrator's time reversal (an involution, as
    a momentum flip must be), and the friction and noise of the Langevin integrators are symmetric under
    it. Negating the stored half-step velocity alone is not a time reversal: it leaves every degree of
    freedom's synchronous velocity off by ``dt F/m`` from it and adds on average ``dt^2 <F^2>/(2m)`` of
    kinetic energy per reversal, about a tenth of ``kT/2`` for a hydrogen's bending or a heavy atom's
    stretching at 2 fs. With attempts every few dozen steps that heats a solute faster than the
    thermostat removes the heat, until the integration fails.

    Parameters
    ----------
    context : openmm.Context
        The context, at the positions ``x(t)`` and in the Hamiltonian (the protonation state's globals)
        whose forces the integrator's next step would use.
    velocities : numpy.ndarray or openmm.unit.Quantity
        The stored velocities ``v(t - dt/2)``, in nm/ps when unitless.
    stepSize : openmm.unit.Quantity
        The integrator's time step.
    masses : numpy.ndarray, optional
        The particle masses in daltons (read from the context's System if not given).
    groups : int, default=-1
        The force groups the integrator integrates (all by default).

    Returns
    -------
    openmm.unit.Quantity
        The reversed velocities, in nm/ps; massless particles (virtual sites) keep ``-v``.
    """
    return -(_nm_per_ps(velocities) + leapfrogKick(context, stepSize, masses, groups)) * (u.nanometer / u.picosecond)


# ============================================================
# Barostat / thermostat suspension
# ============================================================
#
# Both are Forces that act through OpenMM's updateContextState hook, which a stock integrator
# calls once per step: the barostat attempts a volume move there, the thermostat its velocity
# collisions. Neither belongs inside an NCMC switch, and the two helpers below hold each of them
# inactive for its duration (see NCMCDriver.run).

# OpenMM's Monte Carlo barostats, resolved by name so the tuple stays valid on builds that predate
# one of them. They are named explicitly rather than duck-typed on getFrequency/setFrequency,
# because CMMotionRemover carries the same two methods and is not a barostat.
_BAROSTAT_TYPES = tuple(
    force_type for force_type in (
        getattr(mm, name, None) for name in (
            "MonteCarloBarostat",
            "MonteCarloAnisotropicBarostat",
            "MonteCarloMembraneBarostat",
            "MonteCarloFlexibleBarostat",
        )
    )
    if force_type is not None
)


@contextmanager
def suspendBarostats(context: mm.Context) -> Iterator[List[mm.Force]]:
    """
    Hold every Monte Carlo barostat in a Context's System inactive for the duration of a block.

    An NCMC switch must run at fixed volume, so a barostat that samples the box during
    conformational sampling has to be suspended for the switch and resumed afterwards. Three
    things break if it is left running:

    * The volume move rescales the centroid of every molecule, including the atoms the NCMC
      propagator's freeze mask pins (see :func:`protonica.integrator.setFrozenAtoms`). The
      titrating residues would then move mid-switch, and with them the inter-site geometry that
      makes each proposal's formation probability identical forward and reverse
      (``PairTransferMove``'s ``log_q = 0``).
    * :class:`NCMCDriver` accumulates the protocol work as the potential-energy change at fixed
      coordinates alone. It carries no ``P dV`` or ``N kT ln(V'/V)`` term, so work accumulated
      across a box change would not be the work the acceptance criterion expects.
    * The switch would no longer be the deterministic, volume-preserving map of phase space whose
      time-reversal carries the work ``-W``, which is what makes the momentum-flip rejection
      protocol exact (Nilmeier et al., PNAS 2011).

    Because the volume is the same before and after the move, the isobaric-isothermal ensemble
    needs no further correction: the ``PV`` terms cancel between the two states, and the
    fixed-volume acceptance evaluated by :class:`protonica.titration.TitrationManager` is the
    correct one under a barostat as well.

    Suspension is done by setting each barostat's frequency to zero, which takes effect on a live
    Context (the barostat reads its frequency at every attempt, so no ``Context.reinitialize`` is
    needed) and is undone in a ``finally``, on normal exit and on an exception alike. A barostat
    that was already disabled (frequency 0) is left untouched.

    Parameters
    ----------
    context : openmm.Context
        The context whose ``System`` is searched for barostats. Its forces are mutated in place
        for the duration of the block.

    Yields
    ------
    list of openmm.Force
        The barostats that were actually suspended (empty in the usual NVT case), bound by the
        ``with`` statement for callers that want to report or assert on them.

    Notes
    -----
    This covers the barostats OpenMM ships. A pressure-coupling scheme implemented some other way,
    for example as steps inside a ``CustomIntegrator``, is invisible here and must be kept off the
    NCMC propagator by construction. That is also the first line of defence for the barostats
    handled here: the propagator built by :func:`protonica.integrator.createCpHMDIntegrator`
    deliberately omits ``addUpdateContextState``, so a barostat cannot act during its steps even
    without this guard. The guard is what makes the invariant hold for a user-supplied propagator
    at index 1, which -- if it is a stock OpenMM integrator, or a ``CustomIntegrator`` carrying
    ``addUpdateContextState`` -- would otherwise let the barostat resize the box mid-switch. The
    companion guard, for the velocity collisions of a thermostat, is :func:`suspendThermostats`.
    """
    system = context.getSystem()
    suspended: List[Tuple[mm.Force, int]] = []

    # (The change is made inside the try, here and wherever a switch changes what it has to put back: an
    # interrupt can arrive as the call that makes the change returns.)
    try:
        for index in range(system.getNumForces()):
            force = system.getForce(index)
            if isinstance(force, _BAROSTAT_TYPES) and force.getFrequency() != 0:
                suspended.append((force, force.getFrequency()))
                force.setFrequency(0)
        yield [force for force, _ in suspended]
    finally:
        for force, frequency in suspended:
            force.setFrequency(frequency)


@contextmanager
def suspendThermostats(context: mm.Context) -> Iterator[List[mm.Force]]:
    """
    Hold every Andersen thermostat in a Context's System inactive for the duration of a block.

    The momenta during a switch belong to the switch. An ``AndersenThermostat`` left running would
    redraw them from the Maxwell-Boltzmann distribution at points inside the protocol, which is
    wrong here on two counts:

    * The propagation is deliberately a deterministic, time-reversible velocity-Verlet kernel, and
      that is what makes the rejection protocol of :meth:`NCMCMove.reject` exact: a rejected move
      returns to ``x_0`` with the momenta reversed because the reverse switch is the exact time-reversal of the
      forward one (Nilmeier et al., PNAS 2011). Velocity collisions injected at unspecified points
      along the protocol are not part of that construction, so the accumulated work would be paired
      with a switch the acceptance criterion does not describe.
    * The NCMC propagator's freeze mask multiplies the velocity kicks by ``mobile``, so a pinned
      atom keeps the momentum the structural sampling handed over, and an accepted switch returns
      the frozen selection exactly as it found it. A collision overwrites that momentum, so the
      selection is no longer inert and the solute resumes dynamics with velocities it never earned.

    Temperature control belongs to the structural sampling at index 0, where the Langevin
    integrator of :func:`protonica.integrator.createCpHMDIntegrator` provides it. The switch is
    short and its propagator is NVE by design, so nothing is lost by suspending the thermostat
    across it.

    Suspension is done by setting the ``AndersenCollisionFrequency`` global parameter to zero,
    which disables the collisions on a live Context (the collision probability per step is built
    from that parameter at every attempt) and is undone in a ``finally``, on normal exit and on an
    exception alike. A thermostat whose collision frequency is already zero is left untouched.

    Parameters
    ----------
    context : openmm.Context
        The context whose ``System`` is searched for thermostats. Its collision-frequency
        parameter is set for the duration of the block.

    Yields
    ------
    list of openmm.Force
        The thermostats that were actually suspended (empty in the usual Langevin-only case),
        bound by the ``with`` statement.

    Notes
    -----
    The Andersen thermostat is the only thermostat OpenMM implements as a Force, and therefore the
    only one that can act through the ``updateContextState`` hook. Langevin and Nose-Hoover
    thermostatting live in the integrator instead, so putting one of those at index 1 makes the
    switch thermostatted by construction; that is a choice of propagator, not something this guard
    can undo. As with :func:`suspendBarostats`, the propagator built by
    :func:`protonica.integrator.createCpHMDIntegrator` already keeps a thermostat out of the switch
    by omitting ``addUpdateContextState``, and this guard extends that to a user-supplied
    propagator at index 1.
    """
    system = context.getSystem()
    forces = [system.getForce(index) for index in range(system.getNumForces())]
    thermostats = [force for force in forces if isinstance(force, mm.AndersenThermostat)]

    # The collision frequency is one global parameter shared by the System's thermostat, so it is
    # read and written once rather than per force.
    parameter = mm.AndersenThermostat.CollisionFrequency()
    frequency = context.getParameter(parameter) if thermostats else 0.0
    suspended = thermostats if frequency != 0.0 else []

    try:
        if suspended:
            context.setParameter(parameter, 0.0)
        yield suspended
    finally:
        if suspended:
            context.setParameter(parameter, frequency)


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
            atomsFrom: List[Atom],
            atomsTo: List[Atom],
            lam: float = 0.0,
            exceptionsFrom: Optional[List[ExceptionParams]] = None,
            exceptionsTo: Optional[List[ExceptionParams]] = None,
            ignoreOffsets: bool = False,
    ) -> None:
        """
        Apply interpolated nonbonded parameters for a given λ.

        Charge, sigma, and epsilon are linearly interpolated per atom between
        the ``atomsFrom`` state (λ=0) and the ``atomsTo`` state (λ=1) and
        written into ``nonbonded`` in place. The caller must then call
        ``nonbonded.updateParametersInContext(context)`` to push the change to
        the Context.

        Parameters
        ----------
        nonbonded : openmm.NonbondedForce
            Force whose particle parameters are updated in place.
        atomsFrom : list[Atom]
            Atoms of the initial state (topology indices + nonbonded params).
        atomsTo : list[Atom]
            Atoms of the target state; must align 1:1 with ``atomsFrom`` by index.
        lam : float, default=0.0
            Interpolation parameter (0 ≤ λ ≤ 1).
        exceptionsFrom : list[ExceptionParams], optional
            Scaled 1-4 exceptions of the initial state. When given (together with
            ``exceptionsTo``) each exception's ``chargeProd``/``sigma``/``epsilon`` is
            linearly interpolated and written via ``setExceptionParameters``. Omit (or pass
            ``None``) to interpolate particle parameters only.
        exceptionsTo : list[ExceptionParams], optional
            Scaled 1-4 exceptions of the target state; must align 1:1 with
            ``exceptionsFrom`` by exception index.
        ignoreOffsets : bool, default=False
            Write the base parameters although ``nonbonded`` carries parameter offsets. Correct only
            for a Context whose ``protonica_lambda_`` globals are all zero; their defaults encode the
            state each site was registered in, so zero them on a copy first.

        Raises
        ------
        ValueError
            If ``atomsFrom`` and ``atomsTo`` differ in length, a paired atom's index does
            not match, or the exception lists differ in length or exception index.
        RuntimeError
            If an atom has no topology index (its state was never bound to a system), or if
            ``nonbonded`` carries parameter offsets and ``ignoreOffsets`` is ``False``.
        """

        # --------------------------
        # Sanity checks
        # --------------------------
        if not ignoreOffsets and (nonbonded.getNumParticleParameterOffsets()
                                   or nonbonded.getNumExceptionParameterOffsets()):
            raise RuntimeError(
                "LinearPerturbation writes base parameters, but this NonbondedForce carries "
                "parameter offsets (ProtonationLambdas.register): the Context evaluates "
                "base + sum(global * offset), so a base write lands on the intended parameters only "
                "while every global of the site is zero, and the custom forces of protonica.stateterms "
                "do not follow it. Drive the switch with ProtonationLambdas.interpolated / "
                "setState instead, or pass ignoreOffsets=True on a copy whose protonica_lambda_ "
                "globals you have zeroed (their defaults encode the state each site was registered "
                "in).")
        if len(atomsFrom) != len(atomsTo):
            raise ValueError(
                f"atomsFrom ({len(atomsFrom)}) and atomsTo ({len(atomsTo)}) size mismatch"
            )

        for a, b in zip(atomsFrom, atomsTo):
            if a.index != b.index:
                raise ValueError(
                    f"Atom index mismatch: {a.index} != {b.index}"
                )

        # --------------------------
        # Apply interpolation
        # --------------------------
        for atom_from, atom_to in zip(atomsFrom, atomsTo):
            index = atom_from.index
            if index is None:
                raise RuntimeError(
                    f"Atom {atom_from.name!r} has no topology index; its protonation state "
                    f"was never bound to a topology. Take the sites from CpHModeller.getTitrationSites()."
                )

            charge_from = atom_from.nonbondedParams.charge
            charge_to = atom_to.nonbondedParams.charge

            charge = (1 - lam) * charge_from + lam * charge_to

            sigma_from = atom_from.nonbondedParams.sigma
            sigma_to = atom_to.nonbondedParams.sigma

            epsilon_from = atom_from.nonbondedParams.epsilon
            epsilon_to = atom_to.nonbondedParams.epsilon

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
        if exceptionsFrom is None or exceptionsTo is None:
            return

        if len(exceptionsFrom) != len(exceptionsTo):
            raise ValueError(
                f"exceptionsFrom ({len(exceptionsFrom)}) and exceptionsTo "
                f"({len(exceptionsTo)}) size mismatch"
            )

        for exc_from, exc_to in zip(exceptionsFrom, exceptionsTo):
            if exc_from.exceptionIndex != exc_to.exceptionIndex:
                raise ValueError(
                    f"Exception index mismatch: {exc_from.exceptionIndex} != "
                    f"{exc_to.exceptionIndex}"
                )

            charge_prod = (1 - lam) * exc_from.chargeProduct + lam * exc_to.chargeProduct
            sigma = (1 - lam) * exc_from.sigma + lam * exc_to.sigma
            epsilon = (1 - lam) * exc_from.epsilon + lam * exc_to.epsilon

            nonbonded.setExceptionParameters(
                exc_from.exceptionIndex,
                exc_from.particle1,
                exc_from.particle2,
                charge_prod,
                sigma,
                epsilon,
            )


# ============================================================
# Propagation kernel
# ============================================================

@dataclass(frozen=True)
class PropagationKernel:
    """
    Control MD propagation between NCMC perturbation steps.

    Attributes
    ----------
    stepsPerSegment : int, default=50
        Number of MD integration steps in each segment, i.e. per λ update. The default of 50
        (paired with ``NCMCDriver.numSegments = 400``) is the ~40 ps switch validated to give a
        usable acceptance rate; shorten it to trade acceptance for speed.
    segmentOrder : str, default=SEGMENT_ORDER_SYMMETRIC
        Where in the segment the λ update sits. :data:`~protonica.integrator.SEGMENT_ORDER_SYMMETRIC`
        propagates half the steps, perturbs at fixed coordinates, and propagates the other half, so
        that the switch read backwards is the same program and the chain's reverse move is the
        exact time reversal of the forward switch; it needs an even ``stepsPerSegment``.
        :data:`~protonica.integrator.SEGMENT_ORDER_PERTURB_FIRST` perturbs first and then
        propagates the whole segment, the original order, whose reverse move is time-symmetric
        only up to one propagation block shifted by one segment.
    """

    stepsPerSegment: int = 50
    segmentOrder: str = SEGMENT_ORDER_SYMMETRIC

    def __post_init__(self):
        # Frozen, so that a kernel validated here cannot be made invalid by a later assignment
        # (an odd count under the symmetric order would otherwise surface only inside a switch).
        object.__setattr__(self, "stepsPerSegment", int(self.stepsPerSegment))
        splitPropagation(self.stepsPerSegment, self.segmentOrder)   # validates both

    @property
    def split(self) -> Tuple[int, int]:
        """MD steps before and after the perturbation, ``(before, after)``."""
        return splitPropagation(self.stepsPerSegment, self.segmentOrder)


# ============================================================
# NCMC Driver
# ============================================================

def _refuseStaleVirtualSites(context: mm.Context, propagator, propagationSteps: int, stepped: bool) -> None:
    """
    Refuse to propagate a switch whose forces would see virtual sites where they were, not where they are.

    OpenMM's reference ``CustomIntegrator`` (Reference and CPU platforms) places virtual sites only at
    the end of a ``step()`` call, so this package's propagators -- the plain one, whose closing half-kick
    comes after the call's drift, and the unrolled on-device program, which drifts many times per call --
    would push a four-site water's M sites on new positions from old ones: the switch heats, or ends in
    NaN coordinates. The stepped program (:func:`protonica.integrator.steppedSwitchNeeded`) is exact
    there, the GPU platforms place virtual sites as they apply constraints, and a stock OpenMM
    integrator places its own; none of those is refused, nor is a switch that does not propagate.
    """
    if propagationSteps <= 0 or stepped or not isinstance(propagator, mm.CustomIntegrator):
        return
    if not any(propagator.getPerDofVariableName(i) == NCMC_MOBILE_VARIABLE
               for i in range(propagator.getNumPerDofVariables())):
        return                                   # a caller's own propagator: its business
    if context.getPlatform().getName() not in LATE_VIRTUAL_SITE_PLATFORMS:
        return
    if hasVirtualSites(context.getSystem()):
        raise ValueError(
            f"this System has virtual sites (a four-site water, say), and on the "
            f"{context.getPlatform().getName()} platform OpenMM places them only at the end of each "
            f"integrator call, so this NCMC propagator would evaluate forces before it has moved them "
            f"with their parent atoms, and the switch would heat or end in NaN coordinates. Build the "
            f"simulation through CpHSimulation, which writes the propagator one MD step per call for such "
            f"a System (protonica.integrator.steppedSwitchNeeded), run on a GPU platform, or propagate "
            f"the switch with a stock OpenMM integrator.")


@dataclass
class NCMCDriver:
    """
    Execute a nonequilibrium switching protocol.

    Each segment propagates, perturbs λ at fixed coordinates while recording the work increment,
    and propagates again; relaxing the coordinates does no work:

        propagate dynamics       (the first half of the segment, at the current λ)
        compute U_old            (at the current λ)
        update parameters        (perturb λ_i -> λ_j, at fixed coordinates)
        compute U_new            (at the new λ)
        W += U_new − U_old       (the work increment)
        propagate dynamics       (the second half of the segment, at the new λ)

    How the propagation is split is the kernel's ``segmentOrder``: equal halves by default
    (:data:`~protonica.integrator.SEGMENT_ORDER_SYMMETRIC`), which makes the whole switch a
    palindrome so that its reverse move is its exact time reversal, or nothing before and the
    whole segment after (:data:`~protonica.integrator.SEGMENT_ORDER_PERTURB_FIRST`), the original
    perturb -> work -> propagate order.

    The same protocol runs by either of two routes, chosen by which propagator sits at
    :data:`~protonica.integrator.NCMC_INTEGRATOR_INDEX`. The propagator
    :class:`~protonica.cphsimulation.CpHSimulation` builds carries the whole segment in its own
    program, and the switch is one ``step()`` call per segment (per MD step, for a System with virtual
    sites on a CPU platform; see :meth:`protonica.integrator.OnDeviceSwitch.calls`); a caller's own
    compound integrator,
    which cannot be rebuilt for the protocol, is driven here segment by segment from Python. The
    two produce the same work and the same trajectory
    (on a deterministic platform, to round-off), but the first costs three fewer force/energy
    evaluations per segment, because the two potential energies the work needs are the evaluations
    the propagation performs rather than three extra ones. See
    :func:`protonica.integrator._createNCMCPropagator`.
    """

    propagationKernel: PropagationKernel = field(default_factory=PropagationKernel)

    # 400 perturbation steps (with stepsPerSegment=50) is the validated ~40 ps switch.
    numSegments: int = 400

    def __post_init__(self):
        if self.numSegments < 1:
            raise ValueError(
                f"numSegments must be >= 1 (got {self.numSegments}); numSegments=1 is the "
                f"instantaneous limit, a single lambda step from 0 to 1."
            )

    def lambdaSchedule(self) -> List[float]:
        """
        Generate a linear λ schedule.

        Returns
        -------
        schedule : list[float]
            λ values from 0 → 1 inclusive.
        """

        return [i / self.numSegments for i in range(self.numSegments + 1)]

    def run(self, context: mm.Context, compoundIntegrator: mm.CompoundIntegrator,
            applyAt, arm=None) -> u.Quantity:
        """
        Execute the NCMC switching protocol, applying the perturbation via ``applyAt(lam)``.

        Steps the switching integrator (index 1) through the λ schedule: at each segment it propagates
        the steps that precede the perturbation, records the instantaneous energy change of the
        perturbation as protocol work, and propagates the rest (``PropagationKernel.segmentOrder``
        sets the split). ``applyAt(lam)`` is the caller-supplied perturbation that puts the system at fraction
        ``lam`` of the switch; :class:`NCMCMove` supplies one that sets the switching sites' global
        parameters through their :class:`~protonica.offsets.ProtonationLambdas`. The structural-MD
        integrator (index 0) is always restored on exit, as are the context's step count and time:
        the switch is a Monte Carlo move, so its propagation must not advance the structural-sampling
        clock (``Simulation.currentStep`` is ``context.getStepCount()``, and both it and the context
        time would otherwise accumulate NCMC steps, including those of rejected switches).

        The whole switch runs at fixed volume, with the momenta left to the protocol. Any barostat
        or Andersen thermostat in the system is suspended for its duration and resumed on exit (see
        :func:`suspendBarostats` and :func:`suspendThermostats`), so a run whose structural
        sampling sets the box or the temperature through those forces still gets a switch whose
        frozen atoms really stay frozen, whose accumulated work is the fixed-volume work the
        acceptance criterion expects, and whose time-reversal the rejection protocol can undo.

        Parameters
        ----------
        context : openmm.Context
            The context whose state is propagated and whose energy is read.
        compoundIntegrator : openmm.CompoundIntegrator
            Two-integrator compound; its index-1 (NCMC) integrator is stepped here.
        applyAt : callable
            ``applyAt(lam: float) -> None`` puts the system at fraction ``lam`` of the switch
            (``lam=0`` the initial state, ``lam=1`` the target). Called once per segment at fixed
            coordinates, immediately before each work evaluation.
        arm : callable, optional
            ``arm() -> {global parameter name: (start, delta)}`` returns this move's edge, in the
            affine form the on-device program replays (see
            :func:`protonica.integrator.armNCMCSwitch`). Supplied by :class:`NCMCMove`. When it is
            given *and* the propagator carries the on-device switching program (see
            :func:`protonica.integrator.ncmcOnDeviceSwitch`), the whole switch runs as a single
            ``step()`` call and ``applyAt`` is used only to assert the ``lam = 0`` endpoint;
            otherwise the segment-by-segment loop below runs unchanged.

        Returns
        -------
        openmm.unit.Quantity
            The total accumulated protocol work.

        Raises
        ------
        ValueError
            If the propagator carries an on-device program built for a different
            ``stepsPerSegment`` or ``segmentOrder`` than this driver's (the propagation is
            unrolled inside the integrator, so the two cannot be reconciled at run time: rebuild
            the integrator, and its Context, for the protocol you want), or if it carries one and
            no ``arm`` was given (the loop below would step a whole segment where it means to take
            one MD step).
        """
        switch = ncmcOnDeviceSwitch(compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX))
        if switch is not None:
            baked = switch.stepsPerSegment
            if baked != self.propagationKernel.stepsPerSegment:
                raise ValueError(
                    f"the NCMC propagator carries an on-device switching program unrolled for "
                    f"stepsPerSegment={baked}, but this driver runs "
                    f"{self.propagationKernel.stepsPerSegment}. The propagation is written into "
                    f"the integrator's program, so it cannot be changed on a live Context; build a "
                    f"new CpHSimulation with this driver, which writes the program for the "
                    f"protocol it is given."
                )
            if switch.segmentOrder != self.propagationKernel.segmentOrder:
                raise ValueError(
                    f"the NCMC propagator carries an on-device switching program with "
                    f"segmentOrder={switch.segmentOrder!r}, but this driver's kernel asks for "
                    f"{self.propagationKernel.segmentOrder!r}. The order is written into the "
                    f"integrator's program; build a new CpHSimulation with this driver."
                )
            if arm is None:
                raise ValueError(
                    "the NCMC propagator carries the on-device switching program, so one step() "
                    "advances a whole segment (and perturbs the switching globals). It cannot be "
                    "driven by the segment-by-segment loop, which would step it numSegments times "
                    "per segment. Run the switch through NCMCMove, which supplies the edge "
                    "coefficients."
                )
            _refuseStaleVirtualSites(context, compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX),
                                     switch.stepsPerSegment, switch.stepped)
            return self._run_on_device(context, compoundIntegrator, applyAt, arm)

        lambdas = self.lambdaSchedule()
        _refuseStaleVirtualSites(context, compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX),
                                 sum(self.propagationKernel.split), stepped=False)

        # Snapshot the structural-sampling clock before the switch: its propagation steps are Monte
        # Carlo machinery, not production MD, so the context step count and time are restored in the
        # finally below (on accept, reject, and error alike).
        step_count_before = context.getStepCount()
        time_before = context.getState().getTime()

        work = WorkAccumulator()

        # The switch is a fixed-volume move whose momenta are its own, so any barostat and any
        # Andersen thermostat are held inactive from here until the end of the protocol and resumed
        # on the way out: volume moves would displace the frozen atoms and add box work the
        # accumulator below does not measure, and velocity collisions would break the time-reversal
        # the rejected-move protocol undoes.
        with suspendBarostats(context), suspendThermostats(context):

            try:
                compoundIntegrator.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)

                # Assert the lambda=0 endpoint before the first segment so the switch is correct
                # even if the caller left the context in another state. In production the context
                # is already at lambda=0, so this is a no-op and adds nothing to the work.
                applyAt(lambdas[0])

                before, after = self.propagationKernel.split
                for lam_i, lam_j in zip(lambdas[:-1], lambdas[1:]):

                    # The first part of the segment's propagation, at the current lambda (does no
                    # protocol work). Empty under the perturb-first order.
                    if before > 0:
                        compoundIntegrator.step(before)

                    # Perturbation: advance lambda (lam_i -> lam_j) at FIXED coordinates and record
                    # the work increment U_{lam_j}(x) - U_{lam_i}(x). This is the only step that
                    # does protocol work, and it is evaluated with the coordinates at rest between
                    # the two propagation blocks.
                    U_old = context.getState(getEnergy=True).getPotentialEnergy()

                    applyAt(lam_j)

                    U_new = context.getState(getEnergy=True).getPotentialEnergy()

                    work.add(U_new - U_old)

                    # The rest of the propagation, at the NEW lambda (does no protocol work).
                    if after > 0:
                        compoundIntegrator.step(after)

            finally:
                compoundIntegrator.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
                context.setStepCount(step_count_before)
                context.setTime(time_before)

        return work.value()

    def _run_on_device(self, context: mm.Context, compoundIntegrator: mm.CompoundIntegrator,
                       applyAt, arm) -> u.Quantity:
        """
        Run the whole switch inside the propagator, as a single ``step()`` call of
        :meth:`~protonica.integrator.OnDeviceSwitch.calls` steps.

        Same protocol as :meth:`run`'s loop -- propagate, perturb at fixed coordinates and
        accumulate ``U_new - U_old`` as work, propagate at the new lambda -- but expressed as the
        propagator's program (see :func:`protonica.integrator._createNCMCPropagator`), so the energies the work
        needs are the force evaluations the propagation performs rather than three extra ones per
        segment. Every guarantee of the host-driven path is preserved: the barostat and thermostat
        stay suspended, the structural-sampling integrator and the context clock are restored on
        every exit, and the switch still lands exactly on the target vertex.

        Parameters are as for :meth:`run`; ``arm`` supplies the move's edge coefficients and
        ``applyAt`` asserts the ``lam = 0`` endpoint before the switch starts.
        """
        propagator = compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)

        step_count_before = context.getStepCount()
        time_before = context.getState().getTime()

        with suspendBarostats(context), suspendThermostats(context):
            try:
                compoundIntegrator.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
                # Assert the lambda=0 endpoint exactly as the host-driven loop does, and before
                # arming: arm() reads the context's current values to pin the sites that are NOT
                # switching, so it has to see the settled starting state.
                applyAt(0.0)
                armNCMCSwitch(propagator, arm(), self.numSegments)

                # One integrator step is one whole segment (or, for a System with virtual sites, one
                # propagation step; see OnDeviceSwitch.calls), so the entire protocol is this call.
                compoundIntegrator.step(ncmcOnDeviceSwitch(propagator).calls(self.numSegments))

                work = readNCMCWork(propagator)
            finally:
                compoundIntegrator.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
                context.setStepCount(step_count_before)
                context.setTime(time_before)

        return work * u.kilojoule_per_mole


# ============================================================
# The NCMC engine
# ============================================================

#: What a rejected move may do to the velocities (see :meth:`NCMCMove.reject`).
_REJECTION_VELOCITIES = ("reverse", "reinitialize")


class NCMCEngine:
    """
    How a titration move is carried out by nonequilibrium candidate Monte Carlo: the length of the
    switch, what is held fixed while it runs, and what a rejection does to the velocities.

    An engine is a description. It holds no ``Context`` and no state of a run, it can be handed to
    several simulations, and it cannot be changed once it is built (build another). The driver a
    simulation's moves run is made from it, one for each simulation (:meth:`createDriver`).

    Parameters
    ----------
    perturbationSteps : int, optional
        The number of steps the protonation state is switched in (the driver's ``numSegments``).
        Default 400. One is the instantaneous switch.
    propagationSteps : int, optional
        The MD steps that go with each perturbation step (the kernel's ``stepsPerSegment``).
        Default 50, which with 400 perturbation steps is the 40 ps switch at 2 fs. Even, under the
        symmetric order; zero switches without relaxing anything.
    freeze : {"solute", "titratable", None}, default="solute"
        What is held fixed while a switch runs, so that only the rest relaxes around the changing
        charges (see :func:`~protonica.integrator.selectFrozenAtoms`). ``"solute"`` holds every
        atom that is not water. ``"titratable"`` holds only the residues that host a titratable
        site, the least that keeps a proton transfer's proposal valid (the move set pairs sites
        on the positions of their titrating hydrogens), and lets the rest of the protein, the
        ions and the water relax. ``None`` holds nothing, and is accepted by
        :class:`~protonica.cphsimulation.CpHSimulation` only with a move set that cannot propose
        a transfer (``pairProbability=0.0``).

        The choice does not affect what is sampled and never calls for a recalibration: the
        reference energies come from alchemical free energy calculations on a model compound, not
        from a switch. It changes how far from reversible the switch runs, and so the work it
        dissipates and how often it is accepted. The dynamics between the moves always move every
        atom. Without a topology a simulation has nothing to resolve the selection against, and
        nothing is held fixed.
    rejectionVelocities : {"reverse", "reinitialize"}, default="reverse"
        What a rejected move does to the velocities: reverse them (the momentum flip of NCMC), or
        draw them afresh from the Maxwell-Boltzmann distribution (see :meth:`NCMCMove.reject`).
    segmentOrder : str, optional
        Where in a segment the perturbation sits, :data:`~protonica.integrator.SEGMENT_ORDER_SYMMETRIC`
        (the default: half the propagation before it and half after) or
        :data:`~protonica.integrator.SEGMENT_ORDER_PERTURB_FIRST`.
    driver : NCMCDriver, optional
        A driver of the caller's own, for a protocol the two counts and the order do not express
        (a subclass, say). It is used as it is, by every simulation the engine is given to, and it
        excludes ``perturbationSteps``, ``propagationSteps`` and ``segmentOrder``, which are then
        read from it.

    Raises
    ------
    TypeError
        If a count is not a whole number, or ``driver`` is not an :class:`NCMCDriver`.
    ValueError
        If a count is out of range (or odd under the symmetric order), ``freeze``,
        ``rejectionVelocities`` or ``segmentOrder`` is not one of the values above, or ``driver``
        is given together with a count or the order.
    """

    __slots__ = ("_numSegments", "_kernel", "_driver", "_freeze", "_rejectionVelocities")

    def __init__(self, perturbationSteps: Optional[int] = None, propagationSteps: Optional[int] = None,
                 freeze: Optional[str] = "solute", rejectionVelocities: str = "reverse",
                 segmentOrder: Optional[str] = None, driver: Optional["NCMCDriver"] = None) -> None:
        if not (freeze is None or isinstance(freeze, str)) or freeze not in FREEZE_SELECTIONS:
            raise ValueError(f"Unknown freeze selection {freeze!r}; expected 'solute', 'titratable', or None.")
        if not isinstance(rejectionVelocities, str) or rejectionVelocities not in _REJECTION_VELOCITIES:
            raise ValueError(f"rejectionVelocities must be 'reverse' or 'reinitialize', got {rejectionVelocities!r}.")
        numSegments, kernel = None, None
        if driver is not None:
            if not isinstance(driver, NCMCDriver):
                raise TypeError(f"driver has to be an NCMCDriver, not a {type(driver).__name__}.")
            if perturbationSteps is not None or propagationSteps is not None or segmentOrder is not None:
                raise ValueError("Pass either driver or perturbationSteps, propagationSteps and "
                                 "segmentOrder, not both: a driver carries its own.")
        else:
            numSegments = self._count(perturbationSteps, "perturbationSteps", default=400, least=1)
            steps = self._count(propagationSteps, "propagationSteps", default=50, least=0)
            order = SEGMENT_ORDER_SYMMETRIC if segmentOrder is None else segmentOrder
            if order == SEGMENT_ORDER_SYMMETRIC and steps % 2:
                raise ValueError(
                    f"propagationSteps={steps} is odd, and the time-symmetric segment propagates the "
                    f"same number of steps before and after each perturbation. Use an even number, or "
                    f"keep the odd count under the original order with "
                    f"segmentOrder={SEGMENT_ORDER_PERTURB_FIRST!r}.")
            kernel = PropagationKernel(stepsPerSegment=steps, segmentOrder=order)   # checks the order
        set_ = object.__setattr__
        set_(self, "_numSegments", numSegments)
        set_(self, "_kernel", kernel)
        set_(self, "_driver", driver)
        set_(self, "_freeze", freeze)
        set_(self, "_rejectionVelocities", rejectionVelocities)

    @staticmethod
    def _count(value: Any, name: str, default: int, least: int) -> int:
        """A step count as a whole number no smaller than ``least`` (``None``: the default)."""
        return default if value is None else checkedCount(value, name, least)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("An engine cannot be changed once it is built; build another one.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("An engine cannot be changed once it is built; build another one.")

    # ------------------------------------------------------------------ what it was built with

    @property
    def driver(self) -> Optional["NCMCDriver"]:
        """The driver passed as ``driver=``, or ``None`` for an engine built from the counts."""
        return self._driver

    @property
    def perturbationSteps(self) -> int:
        """The number of perturbation steps of a switch (of the caller's driver, if one was given)."""
        return self._numSegments if self._driver is None else int(self._driver.numSegments)

    @property
    def propagationSteps(self) -> int:
        """The MD steps that go with each perturbation step."""
        return self._propagationKernel.stepsPerSegment

    @property
    def segmentOrder(self) -> str:
        """Where in a segment the perturbation sits."""
        return self._propagationKernel.segmentOrder

    @property
    def freeze(self) -> Optional[str]:
        """What is held fixed while a switch runs, ``"solute"``, ``"titratable"`` or ``None``."""
        return self._freeze

    @property
    def rejectionVelocities(self) -> str:
        """What a rejected move does to the velocities, ``"reverse"`` or ``"reinitialize"``."""
        return self._rejectionVelocities

    @property
    def referenceModel(self) -> str:
        """
        The model of the reference energies that belong to this engine, ``"charge_accumulation"``:
        the charge a move adds or removes is taken up by the uniform background of the Ewald sum.
        It is the name of the bundled table a simulation finds for itself,
        ``protonica/data/reference_energies/<force field>_<water>/<referenceModel>.json``.
        """
        return "charge_accumulation"

    @property
    def _propagationKernel(self) -> "PropagationKernel":
        return self._kernel if self._driver is None else self._driver.propagationKernel

    # ------------------------------------------------------------------ what a simulation takes from it

    def createDriver(self) -> "NCMCDriver":
        """
        Return the driver a simulation's moves run with.

        A driver passed as ``driver=`` is returned as it is, the same object every time. Otherwise
        each call builds a new :class:`NCMCDriver` from the counts and the order, so that two
        simulations built with one engine do not share one (a driver is an ordinary object, and
        code that replaces or wraps a simulation's driver must not reach another simulation).
        """
        if self._driver is not None:
            return self._driver
        return NCMCDriver(propagationKernel=self._kernel, numSegments=self._numSegments)

    # ------------------------------------------------------------------ comparison and display

    def _key(self) -> tuple:
        protocol = (("driver", id(self._driver)) if self._driver is not None
                    else (self._numSegments, self._kernel))
        return protocol, self._freeze, self._rejectionVelocities

    def __reduce__(self):
        # Built again from its arguments, so that an engine can be copied, and pickled to be sent
        # to another process, although nothing can be assigned to it.
        if self._driver is not None:
            return type(self), (None, None, self._freeze, self._rejectionVelocities, None, self._driver)
        return type(self), (self._numSegments, self._kernel.stepsPerSegment, self._freeze,
                            self._rejectionVelocities, self._kernel.segmentOrder, None)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, NCMCEngine) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        protocol = (f"driver={self._driver!r}" if self._driver is not None else
                    f"perturbationSteps={self._numSegments}, propagationSteps={self._kernel.stepsPerSegment}, "
                    f"segmentOrder={self._kernel.segmentOrder!r}")
        return (f"NCMCEngine({protocol}, freeze={self._freeze!r}, "
                f"rejectionVelocities={self._rejectionVelocities!r})")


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
    compoundIntegrator : openmm.CompoundIntegrator
        The two-integrator compound (index 0 = MD, index 1 = NCMC propagator).
    lambdas : ProtonationLambdas
        The map owning the switching sites' global parameters (see :mod:`protonica.offsets`). The
        switch is driven by interpolating them with ``Context.setParameter`` (no per-particle writes,
        no ``updateParametersInContext``).
    driver : NCMCDriver, optional
        The switching-protocol driver; a default :class:`NCMCDriver` is created if omitted.
    rejectionVelocities : {"reverse", "reinitialize"}, default="reverse"
        How velocities are handled when a move is REJECTED (see :meth:`reject`).
        ``"reverse"`` flips the cached momenta -- the standard NCMC momentum flip;
        ``"reinitialize"`` redraws them from the Maxwell-Boltzmann distribution, a velocity
        Gibbs move that makes the flip unnecessary (and requires ``temperature``).
    temperature : openmm.unit.Quantity, optional
        Target temperature for the ``"reinitialize"`` Maxwell-Boltzmann draw. Required, and
        only used, when ``rejectionVelocities == "reinitialize"``.
    rng : random.Random, optional
        The generator each ``"reinitialize"`` redraw takes its seed from; a simulation passes its
        own, so that its ``seed`` fixes the redraws too. ``None`` leaves every redraw to a seed
        OpenMM draws afresh.

    Raises
    ------
    ValueError
        If ``rejectionVelocities`` is not one of the allowed values, or ``"reinitialize"``
        is requested without a ``temperature``.
    """

    def __init__(
        self,
        context: mm.Context,
        compoundIntegrator: mm.CompoundIntegrator,
        lambdas,
        driver: Optional[NCMCDriver] = None,
        rejectionVelocities: str = "reverse",
        temperature: Optional[u.Quantity] = None,
        rng: Any = None,
    ):
        if rejectionVelocities not in ("reverse", "reinitialize"):
            raise ValueError(
                f"rejectionVelocities must be 'reverse' or 'reinitialize', "
                f"got {rejectionVelocities!r}."
            )
        if rejectionVelocities == "reinitialize" and temperature is None:
            raise ValueError(
                "rejectionVelocities='reinitialize' requires a temperature for the "
                "Maxwell-Boltzmann velocity draw."
            )
        if lambdas is None:
            raise ValueError(
                "NCMCMove requires a ProtonationLambdas (the parameter-offset map that drives the "
                "switch); CpHSimulation builds it and passes it through TitrationManager."
            )
        self.context = context
        self.compoundIntegrator = compoundIntegrator
        self.driver = driver or NCMCDriver()
        self.rejectionVelocities = rejectionVelocities
        self.temperature = temperature
        self.rng = rng
        self._lambdas = lambdas
        #: the (cached state, reversed velocities) of the last switch, for its rejection
        self._reversal = None
        self._masses = None
        structural = compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX)
        #: the structural integrator keeps half-step velocities: a rejection applies its reversal
        self._leapfrog = isinstance(structural, LEAPFROG_INTEGRATORS)
        #: the last switch started from converted (synchronous) velocities, for accept to convert back
        self._converted = False
        if not self._leapfrog and not isinstance(structural, mm.CustomIntegrator):
            warnings.warn(
                f"NCMCMove treats the velocities of the structural integrator {type(structural).__name__} "
                f"as synchronous with the positions (the switch uses them as they are and a rejection "
                f"negates them); for a leapfrog integrator or one with extended variables (a Nose-Hoover "
                f"chain) that is not its time reversal, and rejections heat the system.", stacklevel=2)

    def _structural(self) -> mm.Integrator:
        return self.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX)

    def _converts(self) -> bool:
        """
        Whether a switch converts the velocities: the structural integrator keeps half-step ones and the
        switch's propagator synchronous ones (velocity Verlet). A thermostatted propagator (the hybrid
        engine's relaxation, LFMiddle, marked by its friction variable) keeps half-step ones as well.
        """
        if not self._leapfrog:
            return False
        propagator = self.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
        if isinstance(propagator, mm.CustomIntegrator):
            names = {propagator.getGlobalVariableName(i) for i in range(propagator.getNumGlobalVariables())}
            return NCMC_FRICTION_VARIABLE not in names
        return not isinstance(propagator, LEAPFROG_INTEGRATORS)

    def _kick(self) -> np.ndarray:
        """The structural integrator's kick ``dt F/m`` at the context's positions and state, nm/ps."""
        if self._masses is None:
            self._masses = particleMasses(self.context)
        structural = self._structural()
        return leapfrogKick(self.context, structural.getStepSize(), self._masses,
                             structural.getIntegrationForceGroups())

    def _set_velocities(self, velocities) -> None:
        """Set the velocities, projected onto the constraints at the structural integrator's tolerance."""
        self.context.setVelocities(velocities)
        self.context.applyVelocityConstraints(self._structural().getConstraintTolerance())

    def _reversed(self, velocities) -> u.Quantity:
        """
        The momentum reversal of the structural sampling at the context's positions and state: the
        leapfrog time reversal ``-(v + dt F/m)`` for a leapfrog integrator
        (:func:`leapfrogReversedVelocities`), ``-v`` for any other.
        """
        if self._leapfrog:
            return -(_nm_per_ps(velocities) + self._kick()) * (u.nanometer / u.picosecond)
        return -_nm_per_ps(velocities) * (u.nanometer / u.picosecond)

    def run(self, proposal):
        """
        Run the NCMC switch for one proposal, returning the work and a pre-switch snapshot.

        Caches the current ``(positions, velocities, box)``, then drives the switching protocol,
        interpolating each proposal site's global parameters along its ``old -> new`` edge. The switch
        propagates with velocity Verlet, whose velocities are synchronous with the positions; a leapfrog
        structural integrator's lag half a step (:data:`LEAPFROG_INTEGRATORS`), so the switch starts
        from ``v_0 + dt F(x_0)/2m``, and :meth:`accept` converts the end point's velocities back. A
        thermostatted (LFMiddle) propagator, marked by its friction variable, keeps half-step velocities
        and is not converted; any other ``CustomIntegrator`` propagator is taken to keep synchronous
        ones. On any
        failure the cached coordinates are restored AND the globals are put back on the old-state
        vertices before re-raising, so a switch that dies part way through does not leave the Context
        at a fractional protonation state. On success the Context is left in the SWITCHED state (new
        charges, propagated coordinates, synchronous velocities); the caller calls :meth:`accept` to
        keep it or :meth:`reject` to revert.

        Parameters
        ----------
        proposal : Proposal
            The protonation-state change to switch into, via its ``sites`` / ``oldStates`` /
            ``newStates``.

        Returns
        -------
        work : openmm.unit.Quantity
            The accumulated NCMC protocol work.
        cachedState : tuple
            The ``(positions, velocities, box)`` snapshot taken before the switch, to be passed to
            :meth:`reject` on rejection.
        """
        plan = list(zip(proposal.sites, proposal.oldStates, proposal.newStates))

        def applyAt(lam: float) -> None:
            # Drive each switching site's global parameters to their interpolated values; the
            # offsets registered at build time turn these into the per-particle / 1-4 parameters.
            for siteIndex, fromState, toState in plan:
                for name, value in self._lambdas.interpolated(
                        siteIndex, fromState, toState, lam).items():
                    self.context.setParameter(name, value)

        def arm():
            # The same edges, in the affine form an on-device propagator replays: every global
            # follows value(lam) = start + lam*delta for the whole switch, so the program is fixed
            # at build time and one move costs two writes per global rather than one
            # Context.setParameter per global per segment. Sites outside the proposal stand still
            # (delta = 0) at whatever value they currently hold -- they must still be listed, or
            # they would keep the previous move's edge.
            coefficients = {name: (self.context.getParameter(name), 0.0)
                            for name in self._lambdas.names()}
            for siteIndex, fromState, toState in plan:
                coefficients.update(
                    self._lambdas.edge(siteIndex, fromState, toState))
            return coefficients

        cached = cacheState(self.context)
        # The synchronous starting velocity, and the momentum reversal a rejection applies, both need
        # the forces at x_0 in the old state, which the context holds now and not after the switch.
        reverse = self.rejectionVelocities == "reverse"

        try:
            # The conversion of the starting velocities is the first thing the switch changes, so it
            # is undone with the rest if the switch does not finish.
            self._converted = self._converts()
            if self._leapfrog:
                u0, kick = _nm_per_ps(cached[1]), self._kick()
                self._reversal = (cached, -(u0 + kick) * (u.nanometer / u.picosecond)) if reverse else None
                if self._converted:
                    self._set_velocities((u0 + 0.5 * kick) * (u.nanometer / u.picosecond))
            else:
                self._reversal = (cached, -cached[1]) if reverse else None
            work = self.driver.run(self.context, self.compoundIntegrator, applyAt, arm)

        except BaseException:
            # Undo the whole switch, not just the coordinates: the protocol may have failed with the
            # globals part way along the edge, which is a fractional (unphysical) protonation state
            # that no bookkeeping describes. Put them back on the old-state vertices so the Context
            # again matches the caller's unchanged currentState. An interrupt counts as a failure
            # here (hence BaseException): a state or checkpoint saved on the way out of an
            # interrupted run would otherwise hold a switch that was never decided.
            restoreState(self.context, cached)
            applyAt(0.0)
            self._converted = False
            self._reversal = None
            raise

        return work, cached

    def abandon(self, cachedState) -> None:
        """
        Put the coordinates back where :meth:`run` found them, for a move that ends in neither an
        acceptance nor a rejection: an error or an interrupt arrived between the switch and its
        decision, and the chain stops there.

        The pre-switch positions, velocities and box are restored as they were, with no velocity
        protocol. The globals are the caller's to put back on the old states
        (:class:`~protonica.titration.TitrationManager` does both).

        Parameters
        ----------
        cachedState : tuple or None
            The snapshot :meth:`run` returned, or ``None`` if :meth:`run` did not return, in which
            case it has undone its own switch already.
        """
        self._converted = False
        self._reversal = None
        if cachedState is not None:
            restoreState(self.context, cachedState)

    def accept(self, proposal, cachedState):
        """
        Finish an accepted switch: hand its synchronous velocities back to a leapfrog structural
        integrator as ``v - dt F(x)/2m``, with the forces at the end point in the new state (nothing to
        do when no conversion took place: another structural integrator, or a thermostatted propagator,
        whose velocities are half-step ones already); :meth:`run` already left the Context in the
        switched state.

        :class:`~protonica.titration.TitrationManager` finishes every accepted move this way, whichever
        engine ran it (the hybrid move applies its move here). Code that runs a switch and keeps its end
        point must call it too.
        """
        self._reversal = None
        if self._converted:
            self._converted = False
            velocities = (self.context.getState(getVelocities=True).getVelocities(asNumpy=True)
                          .value_in_unit(u.nanometer / u.picosecond))
            self._set_velocities((velocities - 0.5 * self._kick()) * (u.nanometer / u.picosecond))

    def reject(self, cachedState):
        """
        Restore the system after a rejected move, applying the velocity protocol.

        The candidate came from a deterministic, time-reversible switching protocol, so
        simply restoring the pre-switch state ``(x_0, v_0)`` would NOT preserve the
        equilibrium distribution -- the momentum has to be handled explicitly (Nilmeier et
        al., PNAS 2011). Positions are always restored to ``x_0``; the velocities are then
        set according to ``self.rejectionVelocities``:

        * ``"reverse"`` -- reversed (the standard NCMC momentum flip; required for detailed
          balance when velocities are carried across moves rather than resampled). For a
          leapfrog structural integrator (:data:`LEAPFROG_INTEGRATORS`, the
          ``LangevinMiddleIntegrator`` of :func:`~protonica.integrator.createCpHMDIntegrator`
          among them), whose stored velocity is half a step behind the positions, the reversal is
          its time reversal at ``x_0``, ``-(v_0 + dt F(x_0)/m)``
          (:func:`leapfrogReversedVelocities`): the switch's synchronous starting velocity negated
          and converted back, with the forces of the old state, computed before the switch (or here,
          from the restored positions and the context's state, for a snapshot that no switch of this
          move took); for any other integrator, ``-v_0``. The result is projected onto the
          constraints.
        * ``"reinitialize"`` -- redrawn from the Maxwell-Boltzmann distribution at
          ``self.temperature``. Because that distribution is symmetric in ``v``, resampling
          makes the momentum flip unnecessary; this is a velocity Gibbs move.

        Parameters
        ----------
        cachedState : tuple
            The ``(positions, velocities, box vectors)`` snapshot from :func:`cacheState`, taken before
            the switch.
        """
        self._converted = False
        positions, velocities, box = cachedState
        self.context.setPeriodicBoxVectors(*box)                    # revert any barostat box change
        self.context.setPositions(positions)
        if self.rejectionVelocities == "reverse":
            reversal = self._reversal
            self._reversal = None
            if reversal is not None and reversal[0] is cachedState:
                self._set_velocities(reversal[1])                   # computed at x_0 before the switch
            else:
                self._set_velocities(self._reversed(velocities))
        elif self.rng is None:  # "reinitialize"
            self.context.setVelocitiesToTemperature(self.temperature)   # fresh Maxwell-Boltzmann
        else:
            # A seed of its own for every redraw, taken from the simulation's generator: one seed
            # for them all would hand out the same velocities after every rejection.
            self.context.setVelocitiesToTemperature(self.temperature, self.rng.randrange(1, 2**31))

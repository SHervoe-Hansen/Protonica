"""
ncmc.py: Nonequilibrium candidate Monte Carlo (NCMC) for constant-pH molecular dynamics (CpHMD)
simulations in OpenMM.

The module contains these parts:

- the linear perturbation that switches the charges and the Lennard-Jones parameters
- the driver that runs the switching protocol and accumulates the nonequilibrium work
- the class NCMCMove, which runs the switch for a single proposal of new protonation states. After a
  rejection, it reverses the momenta or draws new velocities from the Maxwell-Boltzmann
  distribution.
- the class NCMCEngine, which contains the settings of the switch and is passed to the simulation
- functions that store and restore the state of a Context
- functions that keep a barostat or a thermostat inactive, so that the switch runs at fixed volume
  and with its own momenta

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
from .integrator import (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX, NCMC_FRICTION_VARIABLE,
                         FREEZE_SELECTIONS, LATE_VIRTUAL_SITE_PLATFORMS, hasVirtualSites, isOwnPropagator,
                         SEGMENT_ORDER_PERTURB_FIRST, SEGMENT_ORDER_SYMMETRIC,
                         armNCMCSwitch, ncmcOnDeviceSwitch, readNCMCWork, splitPropagation)

# ============================================================
# Utility functions
# ============================================================

def cacheState(context: mm.Context) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return the positions, the velocities and the box of an OpenMM context.

    This snapshot is used to restore the system if an NCMC proposal is rejected.

    Parameters
    ----------
    context : openmm.Context
        The OpenMM context of the simulation.

    Returns
    -------
    cachedState : tuple
        A tuple that contains

        - the positions, as a NumPy array with a unit (``openmm.unit.Quantity``)
        - the velocities, in the same form
        - the periodic box vectors (``openmm.unit.Quantity``)
    """

    state = context.getState(getPositions=True, getVelocities=True)

    return (
        state.getPositions(asNumpy=True),
        state.getVelocities(asNumpy=True),
        state.getPeriodicBoxVectors(),
    )


def restoreState(context: mm.Context, cachedState: Tuple[np.ndarray, np.ndarray]) -> None:
    """
    Restore the positions, the velocities and the box of an OpenMM context from a snapshot.

    Parameters
    ----------
    context : openmm.Context
        The OpenMM context to change.
    cachedState : tuple
        The positions, velocities and periodic box vectors, as returned by ``cacheState``.
    """

    pos, vel, box = cachedState

    # Restore the box first, and then the positions and velocities. If the box were left out, a
    # barostat move during the switch would not be undone after a rejection.
    context.setPeriodicBoxVectors(*box)
    context.setPositions(pos)
    context.setVelocities(vel)


#: The structural integrators that keep the velocities half a step behind the positions (leapfrog).
#: A switch converts these velocities to synchronous ones and back. A rejection reverses them with
#: :func:`leapfrogReversedVelocities`. In OpenMM, LangevinIntegrator is a subclass of
#: LangevinMiddleIntegrator.
LEAPFROG_INTEGRATORS = (mm.LangevinMiddleIntegrator, mm.LangevinIntegrator, mm.VerletIntegrator)


def particleMasses(context: mm.Context) -> np.ndarray:
    """Return the masses of the particles of a context, in daltons."""
    system = context.getSystem()
    return np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles())])


def leapfrogKick(context: mm.Context, stepSize: u.Quantity, masses: Optional[np.ndarray] = None,
                  groups: int = -1) -> np.ndarray:
    """
    Return one velocity kick of a leapfrog integrator, ``dt F(x)/m``, in nm/ps.

    The forces are those at the current positions and in the current state of the context. Only the
    forces of ``groups`` are used, which are the integration force groups of the integrator. The
    kick is zero for massless particles.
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
    Return the momentum-reversed velocities for a state ``(x(t), v)`` of a leapfrog integrator.

    The positions ``x(t)`` are those of the context. A leapfrog integrator keeps the velocity half a
    step behind the positions, ``v = v(t - dt/2)``. Its synchronous velocity is ``v + dt F(x)/2m``.
    In OpenMM, this applies to the ``LangevinMiddleIntegrator``, the ``LangevinIntegrator`` and the
    ``VerletIntegrator``. The first of them is used by
    :func:`~protonica.integrator.createCpHMDIntegrator` for the structural sampling.

    The trajectory of such an integrator through ``x(t)`` runs backwards if it starts from the
    velocity ``-v(t + dt/2) = -(v(t - dt/2) + dt F(x(t))/m)``. This is the synchronous velocity,
    negated and converted back to a half-step velocity. This map is the time reversal of the
    integrator. It is an involution, as a momentum flip must be. The friction and the noise of the
    Langevin integrators are symmetric under it.

    Negating only the stored half-step velocity is not a time reversal. The synchronous velocity of
    every degree of freedom would then be off by ``dt F/m``. On average, this adds a kinetic energy
    of ``dt^2 <F^2>/(2m)`` per reversal. At 2 fs, this is about a tenth of ``kT/2`` for the bending
    of a hydrogen or the stretching of a heavy atom. With an attempt every few dozen steps, a solute
    is heated faster than the thermostat removes the heat, until the integration fails.

    Parameters
    ----------
    context : openmm.Context
        The context at the positions ``x(t)``. Its global parameters must select the protonation
        state in which the integrator makes its next step, because the forces of this Hamiltonian
        are needed.
    velocities : numpy.ndarray or openmm.unit.Quantity
        The stored velocities ``v(t - dt/2)``. Without a unit, they are in nm/ps.
    stepSize : openmm.unit.Quantity
        The time step of the integrator.
    masses : numpy.ndarray, optional
        The masses of the particles in daltons. If they are not given, they are read from the System
        of the context.
    groups : int, default=-1
        The force groups that the integrator integrates. The default is all groups.

    Returns
    -------
    openmm.unit.Quantity
        The reversed velocities, in nm/ps. For massless particles (virtual sites) they are ``-v``.
    """
    return -(_nm_per_ps(velocities) + leapfrogKick(context, stepSize, masses, groups)) * (u.nanometer / u.picosecond)


# ============================================================
# Suspension of barostats and thermostats
# ============================================================
#
# Both are Forces that act through the updateContextState hook of OpenMM, which a standard
# integrator calls once per step. The barostat attempts a volume move there, and the thermostat its
# velocity collisions. Neither of them may act during an NCMC switch. The two functions below keep
# them inactive while a switch runs (see NCMCDriver.run).

# The Monte Carlo barostats of OpenMM. They are looked up by name, so that the tuple is also valid
# for versions of OpenMM in which one of them does not exist yet. Looking for the methods
# getFrequency and setFrequency instead would not work, because CMMotionRemover has both methods and
# is not a barostat.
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
    Keep every Monte Carlo barostat in the System of a Context inactive during a ``with`` block.

    An NCMC switch must run at fixed volume. A barostat that samples the box during the
    conformational sampling must therefore be suspended for the switch and resumed afterwards. Three
    things would go wrong if it stayed active:

    * A volume move scales the positions of the centers of all molecules. This also moves the atoms
      that the freeze mask of the NCMC propagator holds fixed (see
      :func:`protonica.integrator.setFrozenAtoms`). The titrating residues would then move during
      the switch, and the distances between the sites would change. The probability of forming a
      proposal is the same in the forward and the reverse direction only if these distances stay the
      same. ``PairTransferMove`` has no term for a difference.
    * :class:`NCMCDriver` accumulates the protocol work only from the change of the potential energy
      at fixed coordinates. It has no ``P dV`` or ``N kT ln(V'/V)`` term. If the box changed during
      the switch, the accumulated work would not be the work that the acceptance criterion needs.
    * The switch would no longer be a deterministic, volume-preserving map of phase space whose time
      reversal has the work ``-W``. The momentum flip after a rejection is exact only for such a map
      (Nilmeier et al., PNAS 2011).

    The volume is the same before and after the move, so the isobaric-isothermal ensemble needs no
    further correction. The ``PV`` terms of the two states cancel. The acceptance at fixed volume,
    which :class:`protonica.titration.TitrationManager` evaluates, is therefore also correct with a
    barostat.

    To suspend a barostat, its frequency is set to zero. This works in an existing Context without
    ``Context.reinitialize``, because the barostat reads its frequency at every attempt. The
    frequency is restored in a ``finally`` clause, both after a normal exit and after an exception.
    A barostat that was already disabled (frequency 0) is not changed.

    Parameters
    ----------
    context : openmm.Context
        The context whose ``System`` is searched for barostats. Its forces are changed in place for
        the duration of the block.

    Yields
    ------
    list of openmm.Force
        The barostats that were suspended. The list is empty in an NVT simulation. The ``with``
        statement returns it for callers that want to report or check it.

    Notes
    -----
    This function handles the barostats that are part of OpenMM. It cannot recognize a pressure
    coupling that is implemented in another way, for example by steps of a ``CustomIntegrator``. The
    NCMC propagator must not contain such steps.

    The propagator from :func:`protonica.integrator.createCpHMDIntegrator` has no
    ``addUpdateContextState`` step, so a barostat cannot act during its steps even without this
    function. The function is needed for a propagator at index 1 that was supplied by the user. If
    this is a standard OpenMM integrator, or a ``CustomIntegrator`` with ``addUpdateContextState``,
    the barostat could otherwise change the box during the switch. The function
    :func:`suspendThermostats` does the same for the velocity collisions of a thermostat.
    """
    system = context.getSystem()
    suspended: List[Tuple[mm.Force, int]] = []

    # The change is made inside the try block, because an interrupt can arrive at the moment when
    # the call that makes the change returns. The same is done wherever a switch changes something
    # that it has to restore.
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
    Keep every Andersen thermostat in the System of a Context inactive during a ``with`` block.

    The momenta during a switch must come from the switch alone. An active ``AndersenThermostat``
    would draw new momenta from the Maxwell-Boltzmann distribution at some points of the protocol.
    This would be wrong for two reasons:

    * The propagation is a deterministic, time-reversible velocity-Verlet kernel, and the treatment
      of a rejected move in :meth:`NCMCMove.reject` is exact only because of this. A rejected move
      returns to ``x_0`` with reversed momenta, because the reverse switch is the exact time
      reversal of the forward one (Nilmeier et al., PNAS 2011). Velocity collisions at unspecified
      points of the protocol are not part of this construction. The accumulated work would then
      belong to a switch that the acceptance criterion does not describe.
    * The freeze mask of the NCMC propagator multiplies the velocity kicks by ``mobile``. A frozen
      atom therefore keeps the momentum that it had in the structural sampling, and it leaves an
      accepted switch with the position and the velocity that it had before. A collision would
      overwrite this momentum. The solute would then continue with velocities that do not come from
      its own dynamics.

    The temperature is controlled during the structural sampling at index 0, by the Langevin
    integrator of :func:`protonica.integrator.createCpHMDIntegrator`. The switch is short and its
    propagator is NVE by design, so nothing is lost if the thermostat is suspended during the
    switch.

    To suspend the thermostat, the global parameter ``AndersenCollisionFrequency`` is set to zero.
    This disables the collisions in an existing Context, because the collision probability per step
    is calculated from this parameter at every attempt. The parameter is restored in a ``finally``
    clause, both after a normal exit and after an exception. A thermostat whose collision frequency
    is already zero is not changed.

    Parameters
    ----------
    context : openmm.Context
        The context whose ``System`` is searched for thermostats. Its parameter for the collision
        frequency is changed for the duration of the block.

    Yields
    ------
    list of openmm.Force
        The thermostats that were suspended, as returned by the ``with`` statement. The list is
        empty in the usual case, in which only the Langevin integrator controls the temperature.

    Notes
    -----
    The Andersen thermostat is the only thermostat that OpenMM implements as a Force. It is
    therefore the only one that can act through the ``updateContextState`` hook. Langevin and
    Nose-Hoover thermostats are part of the integrator. If such an integrator is used at index 1,
    the switch always has a thermostat. This is a choice of the propagator, and this function cannot
    undo it.

    As with :func:`suspendBarostats`, the propagator from
    :func:`protonica.integrator.createCpHMDIntegrator` already keeps a thermostat out of the switch,
    because it has no ``addUpdateContextState`` step. This function does the same for a propagator
    at index 1 that was supplied by the user.
    """
    system = context.getSystem()
    forces = [system.getForce(index) for index in range(system.getNumForces())]
    thermostats = [force for force in forces if isinstance(force, mm.AndersenThermostat)]

    # The collision frequency is a single global parameter, which the thermostat of the System uses.
    # It is therefore read and written once and not for each force.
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
    Accumulate the nonequilibrium work of a switching protocol.

    The work is stored in the energy unit of OpenMM (kilojoules per mole).
    """

    W: u.Quantity = field(default_factory=lambda: 0.0 * u.kilojoule_per_mole)

    def add(self, dW: u.Quantity) -> None:
        """
        Add a contribution to the work.

        Parameters
        ----------
        dW : openmm.unit.Quantity
            The contribution to add.
        """
        self.W += dW

    def value(self) -> u.Quantity:
        """
        Return the accumulated work.

        Returns
        -------
        work : openmm.unit.Quantity
        """
        return self.W

    def reset(self) -> None:
        """Reset the accumulated work to zero."""
        self.W = 0.0 * u.kilojoule_per_mole


# ============================================================
# Propagation kernel
# ============================================================

@dataclass(frozen=True)
class PropagationKernel:
    """
    Defines the MD propagation between the perturbation steps of an NCMC switch.

    Attributes
    ----------
    stepsPerSegment : int, default=50
        The number of MD steps in each segment, that is, per update of λ. The default of 50,
        together with ``NCMCDriver.numSegments = 400``, gives a switch of about 40 ps. This length
        was validated and gives a usable acceptance rate. A smaller number makes the switch faster
        and lowers the acceptance rate.
    segmentOrder : str, default=SEGMENT_ORDER_SYMMETRIC
        The position of the λ update in the segment. With
        :data:`~protonica.integrator.SEGMENT_ORDER_SYMMETRIC`, a segment propagates half its steps,
        perturbs at fixed coordinates, and propagates the other half. The switch is then the same
        program when it is read backwards, and the reverse move of the chain is the exact time
        reversal of the forward switch. This order needs an even ``stepsPerSegment``.

        With :data:`~protonica.integrator.SEGMENT_ORDER_PERTURB_FIRST`, a segment perturbs first and
        then propagates all of its steps. This is the original order. Its reverse move is the time
        reversal of the forward switch only up to one propagation block, which is moved from one end
        of the switch to the other.
    """

    stepsPerSegment: int = 50
    segmentOrder: str = SEGMENT_ORDER_SYMMETRIC

    def __post_init__(self):
        # The class is frozen, so that a kernel that was checked here cannot become invalid by a
        # later assignment. An odd number of steps with the symmetric order would otherwise be
        # noticed only during a switch.
        object.__setattr__(self, "stepsPerSegment", int(self.stepsPerSegment))
        splitPropagation(self.stepsPerSegment, self.segmentOrder)   # checks both values

    @property
    def split(self) -> Tuple[int, int]:
        """The number of MD steps before and after the perturbation, ``(before, after)``."""
        return splitPropagation(self.stepsPerSegment, self.segmentOrder)


# ============================================================
# NCMC driver
# ============================================================

def _refuseStaleVirtualSites(context: mm.Context, propagator, propagationSteps: int, stepped: bool) -> None:
    """
    Refuse a switch in which forces would be evaluated at outdated positions of virtual sites.

    The reference implementation of ``CustomIntegrator`` in OpenMM (Reference and CPU platforms)
    places virtual sites only at the end of a ``step()`` call. This is a problem for two propagators
    of this package. The plain one makes its closing half-kick after the drift of the call. The
    unrolled on-device program drifts many times per call. In both cases, the M sites of a four-site
    water would still be at their old positions when the forces for the new positions are evaluated.
    The switch would then heat the system or end in NaN coordinates.

    The following cases are not refused:

    - the stepped program (:func:`protonica.integrator.steppedSwitchNeeded`), which is exact on
      these platforms
    - a GPU platform, which places virtual sites when it applies constraints
    - a standard OpenMM integrator, which places the virtual sites itself
    - a switch that does not propagate
    """
    if propagationSteps <= 0 or stepped:
        return
    if context.getPlatform().getName() not in LATE_VIRTUAL_SITE_PLATFORMS:
        return
    if hasVirtualSites(context.getSystem()) and isOwnPropagator(propagator):    # one from the caller is not refused
        raise ValueError(
            "This System has virtual sites, for example of a four-site water. On the "
            f"{context.getPlatform().getName()} platform, OpenMM only updates them at the end of each integrator "
            "call. This NCMC propagator would therefore calculate forces with old positions of the virtual "
            "sites, and the switch would heat the system or end with NaN coordinates. Create the simulation with "
            "CpHSimulation, whose propagator makes one MD step per call for such a System "
            "(protonica.integrator.steppedSwitchNeeded). You can also run on a GPU platform, or use an "
            "integrator of OpenMM for the switch.")


@dataclass
class NCMCDriver:
    """
    Runs a nonequilibrium switching protocol.

    Each segment propagates, perturbs λ at fixed coordinates while the work increment is recorded,
    and propagates again. The relaxation of the coordinates does no work::

        propagate dynamics       (the first half of the segment, at the current λ)
        compute U_old            (at the current λ)
        update parameters        (perturb λ_i -> λ_j, at fixed coordinates)
        compute U_new            (at the new λ)
        W += U_new − U_old       (the work increment)
        propagate dynamics       (the second half of the segment, at the new λ)

    The ``segmentOrder`` of the kernel defines how the propagation is divided. By default, the two
    parts are equal (:data:`~protonica.integrator.SEGMENT_ORDER_SYMMETRIC`). The whole switch is
    then a palindrome, and its reverse move is its exact time reversal. In the original order
    (:data:`~protonica.integrator.SEGMENT_ORDER_PERTURB_FIRST`), the segment begins with the
    perturbation and its work, and the whole propagation follows.

    The protocol can run in two ways. The propagator at
    :data:`~protonica.integrator.NCMC_INTEGRATOR_INDEX` decides which one is used:

    - The propagator that :class:`~protonica.cphsimulation.CpHSimulation` builds contains the whole
      segment in its own program. The switch is then one ``step()`` call per segment. For a System
      with virtual sites on a CPU platform, it is one call per MD step (see
      :meth:`protonica.integrator.OnDeviceSwitch.calls`).
    - A compound integrator that was assembled by the caller cannot be rebuilt for the protocol.
      This class then drives it segment by segment from Python.

    On a deterministic platform, both ways give the same work and the same trajectory to within
    round-off. The first one needs three fewer evaluations of forces and energies per segment. The
    two potential energies for the work come from evaluations that the propagation performs anyway,
    and not from additional ones. See ``protonica.integrator._createNCMCPropagator``.
    """

    propagationKernel: PropagationKernel = field(default_factory=PropagationKernel)

    # 400 perturbation steps with stepsPerSegment=50 give the validated switch of about 40 ps.
    numSegments: int = 400

    def __post_init__(self):
        if self.numSegments < 1:
            raise ValueError(
                f"numSegments must be at least 1 (got {self.numSegments}). With numSegments=1 the switch is "
                "instantaneous, with a single lambda step from 0 to 1."
            )

    def lambdaSchedule(self) -> List[float]:
        """
        Return a linear λ schedule.

        Returns
        -------
        schedule : list[float]
            The λ values from 0 to 1, including both ends.
        """

        return [i / self.numSegments for i in range(self.numSegments + 1)]

    def run(self, context: mm.Context, compoundIntegrator: mm.CompoundIntegrator,
            applyAt, arm=None) -> u.Quantity:
        """
        Run the NCMC switching protocol, in which ``applyAt(lam)`` applies the perturbation.

        The switching integrator (index 1) runs through the λ schedule. In each segment, it
        propagates the steps before the perturbation. The instantaneous change of the energy by the
        perturbation is then recorded as protocol work, and the remaining steps are propagated.
        ``PropagationKernel.segmentOrder`` defines how the steps are divided.

        The caller supplies the perturbation ``applyAt(lam)``, which brings the system to the
        fraction ``lam`` of the switch. The perturbation from :class:`NCMCMove` sets the global
        parameters of the switching sites through their
        :class:`~protonica.offsets.ProtonationLambdas`.

        At the end, the structural integrator (index 0) is always made the current integrator again,
        and the step count and the time of the context are restored. The switch is a Monte Carlo
        move, so its propagation must not advance the clock of the structural sampling.
        ``Simulation.currentStep`` is ``context.getStepCount()``. If nothing were restored, the step
        count and the time would also include the NCMC steps, even those of rejected switches.

        The whole switch runs at fixed volume, and only the protocol changes the momenta. A barostat
        or an Andersen thermostat of the system is suspended during the switch and resumed
        afterwards (see :func:`suspendBarostats` and :func:`suspendThermostats`). A run can
        therefore control the box or the temperature with these forces during the structural
        sampling. During the switch, the frozen atoms nevertheless stay frozen. The accumulated work
        is the work at fixed volume that the acceptance criterion needs. The switch is also
        time-reversible, as the treatment of a rejected move requires.

        Parameters
        ----------
        context : openmm.Context
            The context whose state is propagated and whose energy is read.
        compoundIntegrator : openmm.CompoundIntegrator
            The compound of two integrators. Its NCMC integrator (index 1) makes the steps of the
            switch.
        applyAt : callable
            ``applyAt(lam: float) -> None`` brings the system to the fraction ``lam`` of the switch.
            ``lam=0`` is the initial state and ``lam=1`` the target. The function is called once per
            segment at fixed coordinates, immediately before each work evaluation.
        arm : callable, optional
            ``arm() -> {global parameter name: (start, delta)}`` returns the edge of this move, in
            the affine form that the on-device program uses (see
            :func:`protonica.integrator.armNCMCSwitch`). It is supplied by :class:`NCMCMove`. The
            switch runs on the device if ``arm`` is given *and* the propagator contains the
            on-device switching program (see :func:`protonica.integrator.ncmcOnDeviceSwitch`). It
            then takes one ``step()`` for each segment, and ``applyAt`` is only used to set the end
            point ``lam = 0`` at the start. Otherwise, the switch is driven segment by segment from
            Python.

        Returns
        -------
        openmm.unit.Quantity
            The total accumulated protocol work.

        Raises
        ------
        ValueError
            If the propagator contains an on-device program for a different ``stepsPerSegment`` or
            ``segmentOrder`` than this driver uses. Such a program is unrolled inside the integrator
            and cannot be adapted at run time, so the integrator and its Context have to be built
            again for the new protocol. The error is also raised if the propagator contains such a
            program and no ``arm`` was given, because the loop from Python would then make a whole
            segment in place of a single MD step.
        """
        switch = ncmcOnDeviceSwitch(compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX))
        if switch is not None:
            baked = switch.stepsPerSegment
            if baked != self.propagationKernel.stepsPerSegment:
                raise ValueError(
                    "The on-device switching program of the NCMC propagator was written for "
                    f"stepsPerSegment={baked}, but this driver uses {self.propagationKernel.stepsPerSegment}. The "
                    "number of steps is part of the program, so it cannot be changed in an existing Context. "
                    "Create a new CpHSimulation with this driver."
                )
            if switch.segmentOrder != self.propagationKernel.segmentOrder:
                raise ValueError(
                    "The on-device switching program of the NCMC propagator was written for "
                    f"segmentOrder={switch.segmentOrder!r}, but this driver uses "
                    f"{self.propagationKernel.segmentOrder!r}. The order is part of the program. Create a new "
                    "CpHSimulation with this driver."
                )
            if arm is None:
                raise ValueError(
                    "The NCMC propagator has an on-device switching program, so one step() runs a whole segment "
                    "and also changes the switching parameters. It cannot be used in the loop over the segments, "
                    "which would call it numSegments times per segment. Run the switch with NCMCMove, which sets "
                    "the coefficients of the edge."
                )
            _refuseStaleVirtualSites(context, compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX),
                                     switch.stepsPerSegment, switch.stepped)
            return self._run_on_device(context, compoundIntegrator, applyAt, arm)

        lambdas = self.lambdaSchedule()
        _refuseStaleVirtualSites(context, compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX),
                                 sum(self.propagationKernel.split), stepped=False)

        # Save the step count and the time of the structural sampling before the switch. The
        # propagation steps of the switch belong to a Monte Carlo move and not to the production MD.
        # Both values are therefore always restored in the finally clause below, for accepted and
        # rejected moves and also after an error.
        step_count_before = context.getStepCount()
        time_before = context.getState().getTime()

        work = WorkAccumulator()

        # The switch runs at fixed volume and with its own momenta. Every barostat and every
        # Andersen thermostat is therefore inactive from here to the end of the protocol and is
        # resumed afterwards. Volume moves would displace the frozen atoms and add box work that the
        # accumulator does not measure. Velocity collisions would break the time reversal on which
        # the treatment of a rejected move depends.
        with suspendBarostats(context), suspendThermostats(context):

            try:
                compoundIntegrator.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)

                # Set lambda=0 before the first segment, so that the switch is correct even if the
                # caller left the context in another state. In production the context is already at
                # lambda=0. The call then changes nothing and adds nothing to the work.
                applyAt(lambdas[0])

                before, after = self.propagationKernel.split
                for lam_i, lam_j in zip(lambdas[:-1], lambdas[1:]):

                    # The first part of the propagation in this segment, at the current lambda. It
                    # does no protocol work. With the perturb-first order, it is empty.
                    if before > 0:
                        compoundIntegrator.step(before)

                    # The perturbation. Lambda advances from lam_i to lam_j at fixed coordinates,
                    # and the work increment U_{lam_j}(x) - U_{lam_i}(x) is recorded. This is the
                    # only step that does protocol work. The coordinates do not move here, between
                    # the two propagation blocks.
                    U_old = context.getState(getEnergy=True).getPotentialEnergy()

                    applyAt(lam_j)

                    U_new = context.getState(getEnergy=True).getPotentialEnergy()

                    work.add(U_new - U_old)

                    # The rest of the propagation, at the new lambda. It does no protocol work.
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
        Run the whole switch inside the propagator.

        The number of steps is given by :meth:`~protonica.integrator.OnDeviceSwitch.calls`. The
        protocol is the same as in the loop of :meth:`run`. A segment propagates, perturbs at fixed
        coordinates, adds ``U_new - U_old`` to the work, and propagates at the new lambda. Here, all
        of this is part of the program of the propagator (see
        ``protonica.integrator._createNCMCPropagator``). The energies for the work therefore come
        from force evaluations that the propagation performs anyway, and not from three additional
        ones per segment.

        Everything that the loop guarantees also holds here. The barostat and the thermostat are
        suspended, the structural integrator and the clock of the context are restored in every
        case, and the switch ends exactly at the target vertex.

        The parameters are the same as for :meth:`run`. ``arm`` supplies the edge coefficients of
        the move, and ``applyAt`` sets the end point ``lam = 0`` before the switch starts.
        """
        propagator = compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)

        step_count_before = context.getStepCount()
        time_before = context.getState().getTime()

        with suspendBarostats(context), suspendThermostats(context):
            try:
                compoundIntegrator.setCurrentIntegrator(NCMC_INTEGRATOR_INDEX)
                # Set lambda=0, exactly as the loop of run() does. This has to be done before arm()
                # is called. For the sites that do not switch, arm() reads the current values from
                # the context and keeps them, so the context must already be in its starting state.
                applyAt(0.0)
                armNCMCSwitch(propagator, arm(), self.numSegments)

                # One step of the integrator is one whole segment. In the stepped program for
                # virtual sites, it is one propagation step (see OnDeviceSwitch.calls). Only a few
                # steps are made in each call, as in Simulation.step(), because Python can react to
                # an interrupt only between two calls.
                switch = ncmcOnDeviceSwitch(propagator)
                left, atOnce = switch.calls(self.numSegments), 50 if switch.stepped else 1
                while left > 0:
                    compoundIntegrator.step(min(left, atOnce))
                    left -= atOnce

                work = readNCMCWork(propagator)
            finally:
                compoundIntegrator.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
                context.setStepCount(step_count_before)
                context.setTime(time_before)

        return work * u.kilojoule_per_mole


# ============================================================
# The NCMC engine
# ============================================================

#: The possible treatments of the velocities after a rejected move (see :meth:`NCMCMove.reject`).
_REJECTION_VELOCITIES = ("reverse", "reinitialize")


class NCMCEngine:
    """
    Defines how a titration move is carried out with nonequilibrium candidate Monte Carlo (NCMC).

    The engine defines the length of the switch, the atoms that are held fixed while it runs, and
    the treatment of the velocities after a rejection. It is only a description. It contains no
    ``Context`` and no state of a run, so the same engine can be used for several simulations. An
    engine cannot be changed after its creation. To change a setting, create another engine. Each
    simulation gets its own driver from the engine, with which it runs its moves
    (:meth:`createDriver`).

    Parameters
    ----------
    perturbationSteps : int, optional
        The number of steps in which the protonation state is switched (``numSegments`` of the
        driver). The default is 400. With a single step, the switch is instantaneous.
    propagationSteps : int, optional
        The number of MD steps for each perturbation step (``stepsPerSegment`` of the kernel). The
        default is 50. Together with 400 perturbation steps, this is a switch of 40 ps at a time
        step of 2 fs. The number must be even with the symmetric order. With zero, nothing relaxes
        during the switch.
    freeze : {None, "titratable", "solute"}, default=None
        The atoms that are held fixed during a switch, so that only the others relax around the
        changing charges (see :func:`~protonica.integrator.selectFrozenAtoms`):

        * ``None`` holds nothing. The residue, the protein and the water all relax, which dissipates
          the least work. This is meant for moves of single sites.
          :class:`~protonica.cphsimulation.CpHSimulation` refuses it with a move set that proposes
          proton transfers (``pairProbability`` above zero).
        * ``"titratable"`` holds only the residues with a titratable site. This is the smallest
          selection with which the proposal of a transfer stays valid, because the move set pairs
          the sites by the positions of their titrating hydrogens.
        * ``"solute"`` holds every atom that is not water.

        The choice does not affect what is sampled. It never requires a new calibration either,
        because the reference energies come from alchemical free energy calculations on a model
        compound and not from a switch. However, it changes how far from reversible the switch is,
        and therefore the dissipated work and how often a switch is accepted.

        The dynamics between the moves always move every atom. After an accepted move, the atoms
        that are not held fixed stay where the switch has moved them, although the clock of the
        simulation does not advance during the switch. Without a topology, a simulation cannot
        resolve the selection, and nothing is held fixed.
    rejectionVelocities : {"reverse", "reinitialize"}, default="reverse"
        The method that keeps the velocities in equilibrium. With ``"reverse"``, a rejected move
        reverses them, which is the momentum flip of NCMC. With ``"reinitialize"``, every move draws
        new ones from the Maxwell-Boltzmann distribution, including the accepted moves (see
        :meth:`NCMCMove.reject`).
    segmentOrder : str, optional
        The position of the perturbation in a segment. The default is
        :data:`~protonica.integrator.SEGMENT_ORDER_SYMMETRIC`, with half of the propagation before
        the perturbation and half after it. The other value is
        :data:`~protonica.integrator.SEGMENT_ORDER_PERTURB_FIRST`.
    driver : NCMCDriver, optional
        A driver from the caller, for a protocol that the numbers of steps and the order cannot
        describe. It can be a subclass, for example. The driver is used as it is, by every
        simulation that gets this engine. It cannot be combined with ``perturbationSteps``,
        ``propagationSteps`` and ``segmentOrder``, which are then read from it.

    Raises
    ------
    TypeError
        If ``perturbationSteps`` or ``propagationSteps`` is not a whole number, or if ``driver`` is
        not an :class:`NCMCDriver`.
    ValueError
        In the following cases:

        - ``perturbationSteps`` or ``propagationSteps`` is out of range, or ``propagationSteps`` is
          odd with the symmetric order.
        - ``freeze``, ``rejectionVelocities`` or ``segmentOrder`` is not one of the values above.
        - ``driver`` is given together with a number of steps or the order.
    """

    __slots__ = ("_numSegments", "_kernel", "_driver", "_freeze", "_rejectionVelocities")

    def __init__(self, perturbationSteps: Optional[int] = None, propagationSteps: Optional[int] = None,
                 freeze: Optional[str] = None, rejectionVelocities: str = "reverse",
                 segmentOrder: Optional[str] = None, driver: Optional["NCMCDriver"] = None) -> None:
        if not (freeze is None or isinstance(freeze, str)) or freeze not in FREEZE_SELECTIONS:
            raise ValueError(f"Unknown freeze selection {freeze!r}. Use 'solute', 'titratable' or None.")
        if not isinstance(rejectionVelocities, str) or rejectionVelocities not in _REJECTION_VELOCITIES:
            raise ValueError(f"rejectionVelocities must be 'reverse' or 'reinitialize', got {rejectionVelocities!r}.")
        numSegments, kernel = None, None
        if driver is not None:
            if not isinstance(driver, NCMCDriver):
                raise TypeError(f"driver must be an NCMCDriver, not a {type(driver).__name__}.")
            if perturbationSteps is not None or propagationSteps is not None or segmentOrder is not None:
                raise ValueError("Pass either driver, or perturbationSteps, propagationSteps and segmentOrder, "
                                 "but not both. A driver has its own values for these settings.")
        else:
            numSegments = self._count(perturbationSteps, "perturbationSteps", default=400, least=1)
            steps = self._count(propagationSteps, "propagationSteps", default=50, least=0)
            order = SEGMENT_ORDER_SYMMETRIC if segmentOrder is None else segmentOrder
            if order == SEGMENT_ORDER_SYMMETRIC and steps % 2:
                raise ValueError(
                    f"propagationSteps={steps} is odd, but a time-symmetric segment has the same number of steps "
                    "before and after each perturbation. Use an even number. An odd number is only possible with "
                    f"the original order, segmentOrder={SEGMENT_ORDER_PERTURB_FIRST!r}.")
            kernel = PropagationKernel(stepsPerSegment=steps, segmentOrder=order)   # checks the order
        set_ = object.__setattr__
        set_(self, "_numSegments", numSegments)
        set_(self, "_kernel", kernel)
        set_(self, "_driver", driver)
        set_(self, "_freeze", freeze)
        set_(self, "_rejectionVelocities", rejectionVelocities)

    @staticmethod
    def _count(value: Any, name: str, default: int, least: int) -> int:
        """Return a number of steps as an integer, or the default if it is ``None``.

        An error is raised if it is not a whole number, or if it is smaller than ``least``."""
        return default if value is None else checkedCount(value, name, least)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("An engine cannot be changed after it was created. Create a new one instead.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("An engine cannot be changed after it was created. Create a new one instead.")

    # ------------------------------------------------------------------ settings of the engine

    @property
    def driver(self) -> Optional["NCMCDriver"]:
        """The driver that was passed as ``driver=``, or ``None`` if the engine was created from the
        numbers of steps."""
        return self._driver

    @property
    def perturbationSteps(self) -> int:
        """The number of perturbation steps of a switch. If the caller has passed a driver, this is
        the number of the driver."""
        return self._numSegments if self._driver is None else int(self._driver.numSegments)

    @property
    def propagationSteps(self) -> int:
        """The number of MD steps for each perturbation step."""
        return self._propagationKernel.stepsPerSegment

    @property
    def segmentOrder(self) -> str:
        """The position of the perturbation in a segment."""
        return self._propagationKernel.segmentOrder

    @property
    def freeze(self) -> Optional[str]:
        """The atoms that are held fixed during a switch, given as ``"solute"``, ``"titratable"`` or
        ``None``."""
        return self._freeze

    @property
    def rejectionVelocities(self) -> str:
        """The method that keeps the velocities in equilibrium, ``"reverse"`` or ``"reinitialize"``."""
        return self._rejectionVelocities

    @property
    def referenceModel(self) -> str:
        """
        The model of the reference energies that belong to this engine, ``"charge_accumulation"``.

        In this model, the uniform background of the Ewald sum takes up the charge that a move adds
        or removes. A simulation uses this name to find its bundled table, which is the file
        ``protonica/data/reference_energies/<force field>_<water>/<referenceModel>.json``.
        """
        return "charge_accumulation"

    @property
    def _propagationKernel(self) -> "PropagationKernel":
        return self._kernel if self._driver is None else self._driver.propagationKernel

    # ------------------------------------------------------------------ driver for a simulation

    def createDriver(self) -> "NCMCDriver":
        """
        Return the driver for the moves of a simulation.

        A driver that was passed as ``driver=`` is returned as it is, and every call returns the
        same object. Otherwise, each call creates a new :class:`NCMCDriver` from the numbers of
        steps and the order. Two simulations with the same engine then do not share a driver. This
        matters because a driver is an ordinary object. Code that replaces or wraps the driver of
        one simulation must not affect another simulation.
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
        # The engine is created again from its arguments. It can therefore be copied, or pickled and
        # sent to another process, although its attributes cannot be assigned.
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
# NCMC move
# ============================================================

class NCMCMove:
    """
    Runs the NCMC switch for a single proposal of new protonation states.

    This class is the interface between the titration module and the NCMC switching protocol. When a
    move has been decided, it also sets the velocities in the way that keeps the Monte Carlo chain
    in equilibrium (see :meth:`reject`).

    Parameters
    ----------
    context : openmm.Context
        The context of the simulation. The switch changes its parameters and coordinates.
    compoundIntegrator : openmm.CompoundIntegrator
        The compound of two integrators (index 0 = MD, index 1 = NCMC propagator).
    lambdas : ProtonationLambdas
        The map that owns the global parameters of the switching sites (see
        :mod:`protonica.offsets`). The switch interpolates these parameters with
        ``Context.setParameter``. It does not write any parameters of single particles, and it does
        not call ``updateParametersInContext``.
    driver : NCMCDriver, optional
        The driver of the switching protocol. If it is not given, a default :class:`NCMCDriver` is
        created.
    rejectionVelocities : {"reverse", "reinitialize"}, default="reverse"
        The treatment of the velocities (see :meth:`reject`). With ``"reverse"``, the stored momenta
        are reversed when a move is rejected. This is the standard momentum flip of NCMC. With
        ``"reinitialize"``, new velocities are drawn from the Maxwell-Boltzmann distribution after
        every move, whether it was accepted or rejected. This is a Gibbs move of the velocities. It
        makes the flip unnecessary, and it requires ``temperature``.
    temperature : openmm.unit.Quantity, optional
        The temperature of the Maxwell-Boltzmann distribution for ``"reinitialize"``. It is
        required, and only used, if ``rejectionVelocities == "reinitialize"``.
    rng : random.Random, optional
        The generator that provides the seed each time new velocities are drawn with
        ``"reinitialize"``. A simulation passes its own generator, so that its ``seed`` also
        determines these velocities. With ``None``, OpenMM draws a new seed each time.

    Raises
    ------
    ValueError
        If ``rejectionVelocities`` is not one of the allowed values, or if it is ``"reinitialize"``
        and no ``temperature`` is given.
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
                "rejectionVelocities='reinitialize' needs a temperature to draw the velocities from the "
                "Maxwell-Boltzmann distribution."
            )
        if lambdas is None:
            raise ValueError(
                "NCMCMove needs a ProtonationLambdas, the map of parameter offsets that drives the switch. "
                "CpHSimulation creates it and passes it on through TitrationManager."
            )
        self.context = context
        self.compoundIntegrator = compoundIntegrator
        self.driver = driver or NCMCDriver()
        self.rejectionVelocities = rejectionVelocities
        self.temperature = temperature
        self.rng = rng
        self._lambdas = lambdas
        #: The stored state and the reversed velocities of the last switch. They are used if it is
        #: rejected.
        self._reversal = None
        self._masses = None
        structural = compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX)
        #: Whether the structural integrator keeps half-step velocities. A rejection then uses the
        #: time reversal of this integrator.
        self._leapfrog = isinstance(structural, LEAPFROG_INTEGRATORS)
        #: Whether the last switch started from converted (synchronous) velocities. accept() then
        #: converts them back.
        self._converted = False
        if not self._leapfrog and not isinstance(structural, mm.CustomIntegrator):
            warnings.warn(
                f"NCMCMove assumes that the velocities of the structural integrator {type(structural).__name__} "
                "belong to the same time as the positions. The switch uses them without a conversion, and a "
                "rejection negates them. For a leapfrog integrator, or one with extended variables such as a "
                "Nose-Hoover chain, this is not the time reversal, and rejections heat the system.", stacklevel=2)

    def _structural(self) -> mm.Integrator:
        return self.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX)

    def _converts(self) -> bool:
        """
        Return whether a switch has to convert the velocities.

        This is the case if the structural integrator keeps half-step velocities and the propagator
        of the switch keeps synchronous ones (velocity Verlet). The propagator of the relaxation in
        the hybrid engine has a thermostat (LFMiddle) and also keeps half-step velocities. It is
        recognized by its friction variable.
        """
        if not self._leapfrog:
            return False
        propagator = self.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
        if isinstance(propagator, mm.CustomIntegrator):
            names = {propagator.getGlobalVariableName(i) for i in range(propagator.getNumGlobalVariables())}
            return NCMC_FRICTION_VARIABLE not in names
        return not isinstance(propagator, LEAPFROG_INTEGRATORS)

    def _kick(self) -> np.ndarray:
        """Return the kick ``dt F/m`` of the structural integrator at the current positions and
        state, in nm/ps."""
        if self._masses is None:
            self._masses = particleMasses(self.context)
        structural = self._structural()
        return leapfrogKick(self.context, structural.getStepSize(), self._masses,
                             structural.getIntegrationForceGroups())

    def _set_velocities(self, velocities) -> None:
        """Set the velocities and project them onto the constraints, with the tolerance of the
        structural integrator."""
        self.context.setVelocities(velocities)
        self.context.applyVelocityConstraints(self._structural().getConstraintTolerance())

    def _reversed(self, velocities) -> u.Quantity:
        """
        Return the momentum-reversed velocities for the structural sampling.

        For a leapfrog integrator, this is its time reversal ``-(v + dt F/m)``, with the forces at
        the current positions and in the current state of the context
        (:func:`leapfrogReversedVelocities`). For any other integrator, it is ``-v``.
        """
        if self._leapfrog:
            return -(_nm_per_ps(velocities) + self._kick()) * (u.nanometer / u.picosecond)
        return -_nm_per_ps(velocities) * (u.nanometer / u.picosecond)

    def run(self, proposal):
        """
        Run the NCMC switch for one proposal and return the work and a snapshot from before the
        switch.

        The current ``(positions, velocities, box)`` are stored first. Then the switching protocol
        runs. It interpolates the global parameters of each site in the proposal along the edge from
        the old to the new state.

        The switch propagates with velocity Verlet, whose velocities are synchronous with the
        positions. The velocities of a leapfrog structural integrator are half a step behind
        (:data:`LEAPFROG_INTEGRATORS`). The switch therefore starts from ``v_0 + dt F(x_0)/2m``, and
        :meth:`accept` converts the velocities at the end point back. A propagator with a thermostat
        (LFMiddle) keeps half-step velocities, so nothing is converted for it. It is recognized by
        its friction variable. Any other ``CustomIntegrator`` is assumed to keep synchronous
        velocities.

        If the switch fails, the stored coordinates are restored, and the global parameters are set
        back to the vertices of the old states. The error is then raised again. A switch that fails
        halfway therefore does not leave the Context in a fractional protonation state.

        If the switch succeeds, the Context is left in the switched state, with the new charges, the
        propagated coordinates and synchronous velocities. The caller then calls :meth:`accept` to
        keep it or :meth:`reject` to undo it.

        Parameters
        ----------
        proposal : Proposal
            The change of the protonation states, given by its ``sites``, ``oldStates`` and
            ``newStates``.

        Returns
        -------
        work : openmm.unit.Quantity
            The accumulated protocol work of the switch.
        cachedState : tuple
            The snapshot ``(positions, velocities, box)`` that was taken before the switch. It has
            to be passed to :meth:`reject` if the move is rejected.
        """
        plan = list(zip(proposal.sites, proposal.oldStates, proposal.newStates))

        def applyAt(lam: float) -> None:
            # Set the global parameters of each switching site to their interpolated values. The
            # offsets that were registered at build time turn them into the parameters of the
            # particles and the 1-4 pairs.
            for siteIndex, fromState, toState in plan:
                for name, value in self._lambdas.interpolated(
                        siteIndex, fromState, toState, lam).items():
                    self.context.setParameter(name, value)

        def arm():
            # The same edges, in the affine form that an on-device propagator uses. Every global
            # parameter follows value(lam) = start + lam*delta for the whole switch. The program can
            # therefore be fixed at build time. A move then needs two writes per global parameter,
            # and not one call of Context.setParameter per global parameter and segment. The sites
            # outside the proposal keep their current values (delta = 0). They must still be listed,
            # because they would otherwise keep the edge of the previous move.
            coefficients = {name: (self.context.getParameter(name), 0.0)
                            for name in self._lambdas.names()}
            for siteIndex, fromState, toState in plan:
                coefficients.update(
                    self._lambdas.edge(siteIndex, fromState, toState))
            return coefficients

        cached = cacheState(self.context)
        # The synchronous starting velocities and the momentum reversal of a rejection both need the
        # forces at x_0 in the old state. The context has this state now, but not after the switch.
        reverse = self.rejectionVelocities == "reverse"

        try:
            # The conversion of the starting velocities is the first change that the switch makes.
            # It is made inside the try block, so that it is undone with the rest if the switch does
            # not finish.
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
            # Undo the whole switch, and not only the change of the coordinates. The protocol may
            # have failed when the global parameters were partway along the edge. This is a
            # fractional (unphysical) protonation state that is recorded nowhere. The parameters are
            # therefore set back to the vertices of the old states. The Context then matches the
            # currentState of the sites again, which the caller has not changed. An interrupt counts
            # as a failure here, which is the reason for BaseException. Otherwise, a state or
            # checkpoint that is saved when an interrupted run ends would contain a switch that was
            # never decided.
            restoreState(self.context, cached)
            applyAt(0.0)
            self._converted = False
            self._reversal = None
            raise

        return work, cached

    def abandon(self, cachedState) -> None:
        """
        Restore the coordinates from before the switch, for a move that was not decided.

        Such a move is neither accepted nor rejected, because an error or an interrupt has arrived
        between the switch and the decision. The chain stops at this point. The positions, the
        velocities and the box from before the switch are restored as they were, and the velocities
        are not treated in any other way. The caller has to set the global parameters back to the
        old states. :class:`~protonica.titration.TitrationManager` does both.

        Parameters
        ----------
        cachedState : tuple or None
            The snapshot that :meth:`run` returned, or ``None`` if :meth:`run` did not return. In
            the second case, :meth:`run` has already undone its switch.
        """
        self._converted = False
        self._reversal = None
        if cachedState is not None:
            restoreState(self.context, cachedState)

    def accept(self, proposal, cachedState):
        """
        Finish an accepted switch.

        The Context is already in the switched state after :meth:`run`. If the velocities were
        converted for the switch, they are now converted back. The leapfrog structural integrator
        gets them as ``v - dt F(x)/2m``, with the forces at the end point in the new state. If there
        was no conversion, nothing has to be done. This is the case for any other structural
        integrator, and for a propagator with a thermostat, whose velocities are already half-step
        velocities.

        With ``rejectionVelocities="reinitialize"``, new velocities are drawn instead, as after a
        rejection. The reason is given in :meth:`reject`.

        The :class:`~protonica.titration.TitrationManager` finishes every accepted move in this way,
        whichever engine ran it. The move of the hybrid engine is applied to the explicit system at
        this point. Code that runs a switch and keeps its end point must also call this method.
        """
        self._reversal = None
        converted, self._converted = self._converted, False
        if self.rejectionVelocities == "reinitialize":
            self._redrawVelocities()
        elif converted:
            velocities = (self.context.getState(getVelocities=True).getVelocities(asNumpy=True)
                          .value_in_unit(u.nanometer / u.picosecond))
            self._set_velocities((velocities - 0.5 * self._kick()) * (u.nanometer / u.picosecond))

    def _redrawVelocities(self) -> None:
        """Draw new velocities from the Maxwell-Boltzmann distribution.

        Each draw gets a new seed from the generator of the simulation. If the seed were always the
        same, the velocities after every move would be the same as well."""
        if self.rng is None:
            self.context.setVelocitiesToTemperature(self.temperature)
        else:
            self.context.setVelocitiesToTemperature(self.temperature, self.rng.randrange(1, 2**31))

    def reject(self, cachedState):
        """
        Restore the system after a rejected move, with reversed or new velocities.

        The candidate was created by a deterministic, time-reversible switching protocol. It would
        therefore not be correct to restore only the state ``(x_0, v_0)`` from before the switch,
        because this would not preserve the equilibrium distribution. The momenta need a separate
        treatment (Nilmeier et al., PNAS 2011). The positions are always restored to ``x_0``. The
        velocities are then set according to ``self.rejectionVelocities``:

        * ``"reverse"`` reverses the velocities. This is the standard momentum flip of NCMC. It is
          required for detailed balance if the velocities are carried over from move to move and are
          not drawn again. The result is projected onto the constraints. The reversal depends on the
          structural integrator:

          - A leapfrog integrator (:data:`LEAPFROG_INTEGRATORS`) keeps its velocity half a step
            behind the positions. The ``LangevinMiddleIntegrator`` of
            :func:`~protonica.integrator.createCpHMDIntegrator` is one of them. The reversal is the
            time reversal of the integrator at ``x_0``, ``-(v_0 + dt F(x_0)/m)``
            (:func:`leapfrogReversedVelocities`). This is the synchronous starting velocity of the
            switch, negated and converted back, with the forces of the old state. It is computed
            before the switch. If the snapshot does not come from a switch of this move, it is
            computed here, from the restored positions and the state of the context.
          - For any other integrator, the reversal is ``-v_0``.

        * ``"reinitialize"`` draws new velocities from the Maxwell-Boltzmann distribution at
          ``self.temperature``. :meth:`accept` does the same after an accepted move. New velocities
          after every move make the momentum flip unnecessary. This is a Gibbs move of the
          velocities. It would not be enough to draw new velocities only after the rejected moves. A
          switch is accepted more often from some velocities than from others, so the velocities
          after the accepted moves do not have the equilibrium distribution. The reversed velocities
          of the rejected moves are needed to complete it.

        Parameters
        ----------
        cachedState : tuple
            The snapshot ``(positions, velocities, box vectors)`` from :func:`cacheState`, taken
            before the switch.
        """
        self._converted = False
        positions, velocities, box = cachedState
        self.context.setPeriodicBoxVectors(*box)                    # undo a change of the box by a barostat
        self.context.setPositions(positions)
        if self.rejectionVelocities == "reverse":
            reversal = self._reversal
            self._reversal = None
            if reversal is not None and reversal[0] is cachedState:
                self._set_velocities(reversal[1])                   # computed at x_0 before the switch
            else:
                self._set_velocities(self._reversed(velocities))
        else:
            self._redrawVelocities()

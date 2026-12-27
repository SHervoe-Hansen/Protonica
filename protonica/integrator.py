"""
integrator.py: Provides the CompoundIntegrator for constant-pH molecular dynamics (CpHMD)
simulations in OpenMM. It combines the integrator of the structural sampling with the propagator of
the nonequilibrium candidate Monte Carlo (NCMC) switches. The module also contains the functions
that hold a selection of atoms fixed during each NCMC switch.

The NCMC propagator runs a whole switching segment. Its program contains the dynamics, the change of
lambda and the accumulation of the protocol work. A segment is therefore a single ``step()`` call,
and the energies for the work come from force evaluations that the propagation performs anyway.

By default, a segment propagates half its steps, perturbs lambda at fixed coordinates, and
propagates the other half. The switch is then the same program when it is read backwards. The
reverse move of the chain is therefore the exact time reversal of the forward move (see
:data:`SEGMENT_ORDER_SYMMETRIC`).

The program is written for one propagation length, one segment order and one set of global
parameters. It can be built only when the sites and the protocol are both known, so
:class:`~protonica.cphsimulation.CpHSimulation` builds it with :func:`rebuildWithNCMCSwitch`. The
compound that :func:`createCpHMDIntegrator` returns contains the plain propagator. The costs and
benefits of the program are described at ``_createNCMCPropagator``, and in the theory documentation
on the page "Delivering the switch: parameter offsets" (``docs/theory/parameter-offsets.md``).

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

import weakref
from functools import lru_cache
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple
from openmm import unit as u
from openmm import (AndersenThermostat, CompoundIntegrator, LangevinMiddleIntegrator, CustomIntegrator,
                    OpenMMException, Vec3)


# Indices of the two integrators in the CompoundIntegrator of a CpHMD simulation. Every such
# compound has this order, not only the one that is built below. CpHSimulation also accepts a
# CompoundIntegrator that was assembled by the caller, so CpHSimulation, the NCMC driver and the
# caller must all use the same order. Import these constants instead of writing the numbers.

#: Index of the MD integrator for the structural sampling in a CpHMD ``CompoundIntegrator``.
MD_INTEGRATOR_INDEX = 0

#: Index of the propagator of the NCMC switches in a CpHMD ``CompoundIntegrator``.
NCMC_INTEGRATOR_INDEX = 1

# Global variables of the NCMC propagator that belong to the on-device switching program. ncmc_work
# is the accumulated protocol work (kJ/mol). NCMCDriver also uses this variable to recognize a
# propagator that contains the program. The other variables store the state of the program. In
# addition, there are two variables for every global parameter that can be switched, "<name>_start"
# and "<name>_delta" (see _createNCMCPropagator).

#: Name of the global integrator variable with the accumulated NCMC protocol work, in kJ/mol.
NCMC_WORK_VARIABLE = "ncmc_work"

#: Name of the global integrator variable with the number of segments completed so far.
NCMC_INDEX_VARIABLE = "ncmc_index"

#: Name of the global integrator variable with the number of segments in the switch.
NCMC_SEGMENTS_VARIABLE = "ncmc_nseg"

#: Name of the global integrator variable with the protocol coordinate, ``ncmc_index / ncmc_nseg``.
NCMC_LAMBDA_VARIABLE = "ncmc_lambda"

#: Name of the global integrator variable with the ``stepsPerSegment`` for which the program was
#: unrolled.
NCMC_STEPS_PER_SEGMENT_VARIABLE = "ncmc_steps_per_segment"

#: Name of the global integrator variable with the friction (1/ps) of a propagator that has a
#: thermostat. The variable exists only if the propagator was built with ``propagatorFriction``. The
#: hybrid engine uses such a propagator for the relaxation after an accepted move.
NCMC_FRICTION_VARIABLE = "ncmc_friction"

#: Name of the global integrator variable that counts the started propagation steps of a stepped
#: program, one per ``step()`` call (see ``stepped`` in ``_createNCMCPropagator``). A program with
#: this variable is a stepped program.
NCMC_SUBSTEP_VARIABLE = "ncmc_substep"

#: Name of the global integrator variable with the number of propagation steps in the switch of a
#: stepped program, ``numSegments * stepsPerSegment``. It is set by :func:`armNCMCSwitch`.
NCMC_SUBSTEPS_VARIABLE = "ncmc_nsub"

#: Name of the per-DOF variable with the freeze mask of the switching propagator. The value is 1.0
#: for a degree of freedom (DOF) that relaxes during a switch and 0.0 for a frozen one.
NCMC_MOBILE_VARIABLE = "mobile"

#: Name of the global integrator variable with the segment order of the program. The value is 1.0
#: for :data:`SEGMENT_ORDER_SYMMETRIC` and 0.0 for :data:`SEGMENT_ORDER_PERTURB_FIRST`.
NCMC_SYMMETRIC_VARIABLE = "ncmc_symmetric"

#: The default segment order. A segment propagates half its steps, perturbs lambda and records the
#: work at fixed coordinates, and propagates the other half. Every segment is then a palindrome, and
#: the switch is the same program when it is read backwards. The reverse move of the chain runs the
#: reversed protocol from the end point with reversed momenta. With this order, it is the exact time
#: reversal of the forward switch. The Metropolis test depends on this symmetry
#: (``docs/theory/ncmc-detailed-balance.md``).
SEGMENT_ORDER_SYMMETRIC = "symmetric"

#: The original segment order. A segment perturbs lambda first and then propagates all of its steps.
#: The reverse move is then the time reversal of the forward switch only up to one propagation
#: block, which is moved from one end of the switch to the other. A Crooks test with samples from
#: equilibrium cannot detect this difference. The misplaced block is a propagation at a fixed end
#: state and preserves the distribution of that state. The block biases the chain only through the
#: correlation between the end point of one move and the start of the next attempt. This bias is
#: small whenever the chain thermalizes again between the attempts. The order is kept for the hybrid
#: engine, whose instantaneous move must relax after its jump, and for reproducing earlier runs.
SEGMENT_ORDER_PERTURB_FIRST = "perturb-first"

#: The segment orders that ``_createNCMCPropagator`` and :class:`~protonica.ncmc.PropagationKernel`
#: accept.
SEGMENT_ORDERS = (SEGMENT_ORDER_SYMMETRIC, SEGMENT_ORDER_PERTURB_FIRST)


def splitPropagation(stepsPerSegment: int, segmentOrder: str) -> Tuple[int, int]:
    """
    Return the number of propagation steps before and after the perturbation of a segment.

    Parameters
    ----------
    stepsPerSegment : int
        The number of MD steps in the segment, ``>= 0``.
    segmentOrder : str
        One of :data:`SEGMENT_ORDERS`.

    Returns
    -------
    tuple of (int, int)
        ``(steps before the perturbation, steps after it)``. The sum of the two is
        ``stepsPerSegment``.

    Raises
    ------
    ValueError
        If the order is unknown or the number of steps is negative. The error is also raised for an
        odd number of steps with :data:`SEGMENT_ORDER_SYMMETRIC`. A segment is a palindrome only if
        the propagation has the same length on both sides of the perturbation, so an odd number of
        steps cannot be time-symmetric. Choose an even number, or use
        :data:`SEGMENT_ORDER_PERTURB_FIRST` to keep the original order.
    """
    if segmentOrder not in SEGMENT_ORDERS:
        raise ValueError(f"segmentOrder must be one of {SEGMENT_ORDERS}, got {segmentOrder!r}.")
    stepsPerSegment = int(stepsPerSegment)
    if stepsPerSegment < 0:
        raise ValueError(f"stepsPerSegment must not be negative (got {stepsPerSegment}).")
    if segmentOrder == SEGMENT_ORDER_PERTURB_FIRST:
        return 0, stepsPerSegment
    if stepsPerSegment % 2:
        raise ValueError(
            f"stepsPerSegment={stepsPerSegment} is odd, but the time-symmetric segment order "
            f"({SEGMENT_ORDER_SYMMETRIC!r}) needs the same number of propagation steps before and after the "
            "perturbation. Use an even number of steps per segment. An odd number is only possible with the "
            f"original order, segmentOrder={SEGMENT_ORDER_PERTURB_FIRST!r}, whose reverse move retraces the "
            "forward switch only up to one propagation block."
        )
    half = stepsPerSegment // 2
    return half, half


def _startVariable(globalName: str) -> str:
    """Return the name of the integrator variable with the value of a switched global parameter at
    ``lambda = 0``."""
    return f"{globalName}_start"


def _deltaVariable(globalName: str) -> str:
    """Return the name of the integrator variable with the value of a switched global parameter at
    ``lambda = 1``, minus its start value."""
    return f"{globalName}_delta"


#: Names of residues that are treated as solvent water. All other residues are solute in
#: ``selectFrozenAtoms(topology, "solute")``. If a force field uses another name for water, add it
#: here.
WATER_RESIDUE_NAMES = frozenset({
    "HOH", "WAT", "H2O", "SOL", "TIP", "TIP3", "TIP4", "TIP5",
    "SPC", "SPCE", "T3P", "T4P", "T5P", "TIP3P", "TIP4P", "TIP5P",
})


# noinspection PyUnresolvedReferences
#   openmm.unit creates its units (picoseconds, femtoseconds, ...) dynamically, so static analyzers
#   cannot find them. The references are valid at runtime.
def createCpHMDIntegrator(
        langevinTemperature: u.Quantity = 298.15 * u.kelvin,
        langevinFrictionCoefficient: u.Quantity = 1.0 / u.picoseconds,
        langevinStepSize: u.Quantity = 2.0 * u.femtoseconds,
        langevinConstraintTolerance: float = 1e-5,
        vvStepSize: u.Quantity = 2.0 * u.femtoseconds,
        vvConstraintTolerance: float = 1e-5,
        titrationSites: Optional[Sequence[Any]] = None,
        stepsPerSegment: Optional[int] = None,
        propagatorFriction: Optional[u.Quantity] = None,
        segmentOrder: str = SEGMENT_ORDER_SYMMETRIC,
        virtualSites: bool = False,
) -> CompoundIntegrator:
    """
    Create the ``CompoundIntegrator`` for constant-pH MD (CpHMD).

    The compound contains two integrators. Their order is always the same, so the user cannot mix up
    the indices.

    The integrator at index 0 is a ``LangevinMiddleIntegrator``. It runs the equilibrium molecular
    dynamics between the titration attempts, with the LFMiddle discretization (J. Phys. Chem. A
    2019, 123, 6056-6079).

    The integrator at index 1 is a ``CustomIntegrator``. It is only used to propagate the switching
    protocol of nonequilibrium candidate Monte Carlo (NCMC), and it has these properties:

    - It implements symplectic velocity Verlet, with RATTLE constraints on the positions and the
      velocities.
    - This function returns it as the plain propagator, which makes one MD step per ``step()``.
      Later, :class:`~protonica.cphsimulation.CpHSimulation` rebuilds it for the protocol in use
      (see :func:`rebuildWithNCMCSwitch`), and it then contains the whole NCMC segment. It advances
      the global parameters of the switching sites and accumulates the protocol work on the device,
      so one ``step()`` is one segment (see ``_createNCMCPropagator``).
    - It has a per-DOF freeze mask called ``mobile``. By default, all atoms are mobile. The atoms
      that are selected with :func:`setFrozenAtoms` are held fixed for the whole switch, so that
      only the others relax. The mask exists only on this integrator and does not affect the normal
      MD at index 0.
    - It has no ``addUpdateContextState`` step, so neither a barostat nor an Andersen thermostat can
      act during a switch (see the notes of ``_createNCMCPropagator``).

    The constraint tolerance can be set for each of the two integrators.

    Parameters
    ----------
    langevinTemperature : openmm.unit.Quantity, optional
        Target temperature of the Langevin thermostat. Default is 298.15 K.
    langevinFrictionCoefficient : openmm.unit.Quantity, optional
        Friction coefficient :math:`γ` of the Langevin integrator. Default is 1/ps.
    langevinStepSize : openmm.unit.Quantity, optional
        Time step of the Langevin integrator. Default is 2 fs.
    langevinConstraintTolerance : float, optional
        Constraint tolerance of the Langevin integrator. Default is 1e-5.
    vvStepSize : openmm.unit.Quantity, optional
        Time step of the velocity-Verlet integrator for NCMC. Default is 2 fs.
    vvConstraintTolerance : float, optional
        Constraint tolerance of the velocity-Verlet integrator for NCMC. Default is 1e-5.
    titrationSites : sequence of TitrationSite, optional
        The titratable residues that the switch drives. They are only used to derive the names of
        the global parameters that :class:`~protonica.offsets.ProtonationLambdas` registers for
        them. There is no need to pass this argument. It is set by
        :class:`~protonica.cphsimulation.CpHSimulation` through :func:`rebuildWithNCMCSwitch`, when
        both the sites and the protocol are known.
    stepsPerSegment : int, optional
        The ``PropagationKernel.stepsPerSegment`` of the switch. The program of the integrator
        contains the propagation this many times. The number can therefore not be changed later, and
        the propagator works only with a matching :class:`~protonica.ncmc.NCMCDriver`. This argument
        is set together with ``titrationSites``, for the same reason.
    virtualSites : bool, default=False
        Write the switching program with one propagation step per ``step()`` call. A System with
        virtual sites needs this on a platform that places them only at the end of a call (see
        :func:`steppedSwitchNeeded`, and ``stepped`` in ``_createNCMCPropagator``).
    propagatorFriction : openmm.unit.Quantity, optional
        Use a Langevin propagator with this friction and the temperature ``langevinTemperature``. It
        has the LFMiddle discretization of the integrator at index 0 and acts only on the mobile
        degrees of freedom. ``None`` (the default) keeps the velocity-Verlet propagator, which an
        NCMC switch needs. Only the hybrid engine uses a friction. It relaxes the solvent after an
        accepted move with a thermostat, as Amber does. In this case,
        :class:`~protonica.cphsimulation.CpHSimulation` sets the friction through
        :func:`rebuildWithNCMCSwitch`. A friction that is given here has no effect on a simulation,
        because the propagator is rebuilt with the settings of the engine.
    segmentOrder : str, optional
        The position of the perturbation in a segment. With :data:`SEGMENT_ORDER_SYMMETRIC` (the
        default), a segment propagates half its steps, perturbs, and propagates the other half. This
        makes the switch exactly time-reversible, and it needs an even ``stepsPerSegment``. With
        :data:`SEGMENT_ORDER_PERTURB_FIRST`, a segment perturbs first and then propagates all of its
        steps. In a simulation, :class:`~protonica.cphsimulation.CpHSimulation` takes the order from
        the :class:`~protonica.ncmc.PropagationKernel` of the driver.

    Returns
    -------
    CompoundIntegrator
        The compound integrator, with the LFMiddle Langevin integrator at index 0 and the
        velocity-Verlet (RATTLE) integrator for NCMC at index 1. Use
        ``compound.setCurrentIntegrator(0 or 1)`` to change the active integrator.

    Raises
    ------
    ValueError
        In the following cases:

        - Only one of ``titrationSites`` and ``stepsPerSegment`` is given. The on-device switch
          needs both.
        - ``stepsPerSegment`` is negative.
        - ``segmentOrder`` is unknown.
        - ``segmentOrder`` is :data:`SEGMENT_ORDER_SYMMETRIC` and ``stepsPerSegment`` is odd (see
          :func:`splitPropagation`).

    Notes
    -----
    All integrators for CpHMD are created by this function, so that the order of the two integrators
    and their constraint tolerances are always consistent.

    The system can contain a barostat or an Andersen thermostat. They act during the structural
    sampling at index 0. The propagator, together with :func:`protonica.ncmc.suspendBarostats` and
    :func:`protonica.ncmc.suspendThermostats`, keeps them out of every switch. A switch therefore
    always runs at fixed volume and with its own momenta.

    Examples
    --------
    >>> integrator = createCpHMDIntegrator()
    >>> integrator.setCurrentIntegrator(0)   # structural-sampling MD
    >>> integrator.setCurrentIntegrator(1)   # NCMC switching propagation

    Pass the integrator to :class:`~protonica.cphsimulation.CpHSimulation`. It rebuilds the
    propagator for its protocol, so that the switch runs on the device.
    """
    # Langevin dynamics with the LFMiddle discretization, for the structural MD (index 0).
    structural = LangevinMiddleIntegrator(langevinTemperature, langevinFrictionCoefficient, langevinStepSize)
    structural.setConstraintTolerance(langevinConstraintTolerance)
    return _withPropagator(structural, vvStepSize, vvConstraintTolerance, titrationSites, stepsPerSegment,
                           propagatorFriction, segmentOrder, virtualSites)


def _withPropagator(structural: LangevinMiddleIntegrator, vvStepSize: u.Quantity, vvConstraintTolerance: float,
                    titrationSites: Optional[Sequence[Any]], stepsPerSegment: Optional[int],
                    propagatorFriction: Optional[u.Quantity], segmentOrder: str,
                    virtualSites: bool) -> CompoundIntegrator:
    """
    Create the compound of :func:`createCpHMDIntegrator` with a given structural integrator.

    The other arguments are the same as for :func:`createCpHMDIntegrator`. The compound owns the
    structural integrator from then on. All checks are made before that, and no error is raised
    afterwards.
    """
    if (titrationSites is None) != (stepsPerSegment is None):
        raise ValueError(
            "createCpHMDIntegrator needs both titrationSites and stepsPerSegment for the on-device switching "
            "propagator, or neither of them for the plain propagator, but got "
            f"titrationSites={'a sequence' if titrationSites is not None else None} and "
            f"stepsPerSegment={stepsPerSegment!r}. The program of the integrator contains stepsPerSegment "
            "propagation steps, so this number must be known when the integrator is created."
        )
    if stepsPerSegment is not None and stepsPerSegment < 0:
        raise ValueError(f"stepsPerSegment must not be negative (got {stepsPerSegment}).")
    if segmentOrder not in SEGMENT_ORDERS:
        raise ValueError(f"segmentOrder must be one of {SEGMENT_ORDERS}, got {segmentOrder!r}.")
    if stepsPerSegment is not None:
        splitPropagation(stepsPerSegment, segmentOrder)      # refuses an odd number with the symmetric order

    # ============================================================
    # NCMC switching propagator (velocity Verlet + RATTLE, with a freeze mask)
    # ============================================================
    switching_globals: Sequence[str] = ()
    if titrationSites is not None:
        # This import is not at the top of the module. There, it would load the parameter offsets
        # for every caller, including those that build only the plain propagator. There is no
        # circular import to avoid, because offsets imports only titration_data, which does not need
        # this module.
        from .offsets import ProtonationLambdas
        switching_globals = ProtonationLambdas(titrationSites).names()

    ncmcIntegrator = _createNCMCPropagator(vvStepSize, vvConstraintTolerance,
                                            switching_globals=switching_globals,
                                            stepsPerSegment=stepsPerSegment,
                                            friction=propagatorFriction,
                                            temperature=structural.getTemperature(),
                                            segmentOrder=segmentOrder,
                                            stepped=virtualSites)

    cphmd_compound = CompoundIntegrator()
    # addIntegrator() appends, so the order of these calls determines the two indices.
    cphmd_compound.addIntegrator(structural)      # index MD_INTEGRATOR_INDEX (0)
    cphmd_compound.addIntegrator(ncmcIntegrator)  # index NCMC_INTEGRATOR_INDEX (1)
    return cphmd_compound


def _createNCMCPropagator(
        stepsize: u.Quantity,
        constraint_tolerance: float,
        switching_globals: Sequence[str] = (),
        stepsPerSegment: Optional[int] = None,
        friction: Optional[u.Quantity] = None,
        temperature: Optional[u.Quantity] = None,
        segmentOrder: str = SEGMENT_ORDER_SYMMETRIC,
        stepped: bool = False,
) -> CustomIntegrator:
    """
    Build the propagator of the NCMC switches (velocity Verlet + RATTLE, with a freeze mask).

    The per-DOF variable ``mobile`` multiplies the velocity kicks and the position drift. Its
    default is 1.0 for every degree of freedom (DOF). A particle with ``mobile`` set to 0 is held
    fixed. It does not drift, and the forces do not change its velocity, but the NCMC protocol can
    still change its charge. With the default mask, the integrator is plain velocity Verlet with
    RATTLE and identical to a propagator without a mask. Use :func:`setFrozenAtoms` to set the mask.

    If ``switching_globals`` and ``stepsPerSegment`` are given, the program also contains a whole
    NCMC segment. One ``step()`` is then one segment, and :class:`~protonica.ncmc.NCMCDriver` runs a
    switch with one call per segment. With the default :data:`SEGMENT_ORDER_SYMMETRIC`, the program
    is::

        <velocity Verlet + RATTLE>  x stepsPerSegment/2
        ncmc_work   = ncmc_work - energy          # U(lambda_k, x_k)
        ncmc_index  = ncmc_index + 1
        ncmc_lambda = ncmc_index/ncmc_nseg        # exactly 1.0 on the last segment
        <g = g_start + ncmc_lambda*g_delta>       # one step per switching global
        ncmc_work   = ncmc_work + energy          # U(lambda_k+1, x_k)
        <velocity Verlet + RATTLE>  x stepsPerSegment/2

    With :data:`SEGMENT_ORDER_PERTURB_FIRST`, the perturbation comes first, and the whole
    propagation follows it.

    A perturbation changes the Hamiltonian and not the phase-space point, so the switch is the
    composition of the propagations at the successive values of lambda. The symmetric program is the
    same when it is read backwards. It has half a block at the final lambda, full blocks at the
    intermediate values, and half a block at the initial lambda. If the reversed protocol is run
    from the end point with reversed momenta, it therefore retraces the forward switch exactly and
    ends at the starting point with reversed momenta. The perturb-first program propagates a full
    block at every lambda except the initial one, and its reversed protocol does so at every lambda
    except the final one. The two differ by one block, which is moved from one end of the switch to
    the other.

    Parameters
    ----------
    stepsize : openmm.unit.Quantity
        The integration time step.
    constraint_tolerance : float
        The constraint tolerance of the SHAKE and RATTLE projections.
    switching_globals : sequence of str, optional
        All global parameters of the ``NonbondedForce`` that the switch can drive, as returned by
        ``ProtonationLambdas.names()``. Each of them gets two integrator variables, ``<name>_start``
        and ``<name>_delta``. They are set once per move by :class:`~protonica.ncmc.NCMCMove`.
    stepsPerSegment : int, optional
        The number of propagation steps per segment. The program contains the propagation step this
        many times.
    friction, temperature : openmm.unit.Quantity, optional
        If a friction is given, each propagation step is a Langevin step at ``temperature``. It uses
        the same LFMiddle discretization as the ``LangevinMiddleIntegrator`` of OpenMM. The kicks,
        the drifts and the Ornstein-Uhlenbeck update of the velocities are all multiplied by
        ``mobile``, so frozen atoms do not move and keep their velocities. Only the hybrid engine
        uses this, for the relaxation after an accepted move, whose work is discarded. An NCMC
        switch keeps the deterministic velocity Verlet.
    segmentOrder : str, optional
        Either :data:`SEGMENT_ORDER_SYMMETRIC` (the default) or :data:`SEGMENT_ORDER_PERTURB_FIRST`.
        An odd ``stepsPerSegment`` is refused with the symmetric order (see
        :func:`splitPropagation`).
    stepped : bool, default=False
        Write the on-device program with one propagation step per ``step()`` call instead of one
        segment per call. A System with virtual sites needs this, for example one with a four-site
        water such as OPC or TIP4P-Ew. The reason is given in the notes below. The argument is
        ignored without ``stepsPerSegment``. It is also ignored if ``stepsPerSegment`` is 0, because
        nothing then moves between the force evaluations.

    Returns
    -------
    CustomIntegrator
        The propagator of the switches. It can be added to a ``CompoundIntegrator`` at
        :data:`NCMC_INTEGRATOR_INDEX`.

    Notes
    -----
    Some details of the on-device program are essential and easily changed by accident. They are
    explained here.

    The propagation is unrolled and not written as a loop. For each step of the program,
    ``CustomIntegrator`` decides whether a force evaluation must also compute the potential energy.
    It computes both if any path from this step reaches a read of ``energy`` before the forces
    become invalid again. This includes the path that continues in the next call. The analysis of
    OpenMM takes this path into account explicitly ("we also need to consider two full passes
    through the algorithm", ``openmmapi/src/CustomIntegratorUtilities.cpp``).

    A program with a single propagation step therefore computes the energy in *every* step. This was
    measured to be about 25 % slower, which cancels the whole gain of running the switch on the
    device. In the unrolled program, only the last propagation step before a perturbation can reach
    the accumulation of the work. Exactly two evaluations per segment then include the energy, and
    all others compute only the forces. A counter for the steps, or a ``while`` block around the
    propagation, does not achieve this.

    The energy is read twice, between two propagation blocks. The first read costs nothing. It needs
    the energy at ``(lambda_k, x_k)``, which the last force evaluation before it has already
    computed. With the symmetric order, this evaluation belongs to the last step of the preceding
    half block. With the perturb-first order, it belongs to the last step of the previous segment.
    The second read is at the new lambda and the same coordinates, and the next velocity kick needs
    this evaluation anyway. The work therefore needs no additional force evaluation. With either
    order, the switch costs as much as its molecular dynamics.

    The ``stepped`` program is needed for virtual sites. The reference implementation of
    ``CustomIntegrator`` in OpenMM places virtual sites only at the end of each ``step()`` call, and
    not after an update of the positions within the call. The CPU platform uses this implementation
    as well. The GPU platforms (CUDA, OpenCL and HIP) are not affected, because they place virtual
    sites whenever the program applies constraints.

    On the other platforms, every force evaluation after the first drift of a call uses virtual
    sites that belong to the positions at the start of the call. In a four-site water, the massless
    M site carries the whole negative charge. The forces are therefore wrong from the second step of
    a call on, and a segment of tens of steps ends in NaN coordinates. Even a program with a single
    velocity-Verlet step per call heats the system, because its closing kick is evaluated after the
    drift.

    The ``stepped`` program therefore makes one propagation step per call and evaluates every force
    before the only drift of the call. A call first closes the previous step with its second
    half-kick. It then applies the perturbation if one is due, and it opens the next step with the
    first half-kick and the drift. The arithmetic is the same as in the unrolled program and in the
    same order, but it is divided differently into calls. For a system without virtual sites, the
    two trajectories agree to round-off. The switch takes ``numSegments * stepsPerSegment + 1``
    calls, and the last one only closes the last step (:meth:`OnDeviceSwitch.calls`).

    In the ``stepped`` program, the perturbation is in an ``if`` block that depends on the step
    counter. OpenMM then computes the energy with every force evaluation, for the reason given
    above. The stepped switch is therefore more expensive than the unrolled one, and it is built
    only where it is needed (:func:`steppedSwitchNeeded`). This is the case for a System with
    virtual sites if the platform places them late or is not named.

    Lambda is calculated as ``ncmc_index/ncmc_nseg`` and not accumulated as a sum. In the last
    segment, an integer is divided by the same integer, and the result is exactly 1.0. A start value
    is 0 or 1 and a delta is -1, 0 or +1, so ``start + 1.0*delta`` is then exactly the target
    vertex. The sum ``lambda += dlambda`` would drift by a few ulp and leave the Context in a
    fractional protonation state.

    The program has no ``addUpdateContextState`` step, and none must be added. In this step, a Force
    can update the Context between two time steps. A Monte Carlo barostat attempts its volume moves
    there, and an Andersen thermostat its velocity collisions. Without the step, neither of them can
    act while this propagator runs. The standard integrators of OpenMM, in contrast, update the
    context state at every step.

    The switch has to run at fixed volume and with its own momenta. A volume move would displace the
    atoms that the ``mobile`` mask holds fixed, and it would add box work that
    :class:`~protonica.ncmc.NCMCDriver` does not measure. A velocity collision would overwrite the
    momenta that the mask preserves. It would also break the time reversal on which the treatment of
    a rejected move depends. For propagators that were not built by this module, the driver ensures
    the same with :func:`protonica.ncmc.suspendBarostats` and
    :func:`protonica.ncmc.suspendThermostats`.
    """
    integrator = CustomIntegrator(stepsize)
    integrator.setConstraintTolerance(constraint_tolerance)

    # Freeze mask per DOF, with 1 for a DOF that relaxes during the switch and 0 for a frozen one.
    # By default, everything is mobile.
    integrator.addPerDofVariable(NCMC_MOBILE_VARIABLE, 1.0)
    # Temporary variable with the positions after the drift and before the constraints. The velocity
    # correction of SHAKE below needs them.
    integrator.addPerDofVariable('x1', 0.0)

    # Only stepsPerSegment decides whether the program is built. A system in which every site has a
    # single state has no global parameters to switch. This occurs only in degenerate test systems,
    # but they must also get the program that was requested. They must not silently get the plain
    # propagator. _withPropagator has already refused a call with only one of the two arguments.
    on_device = stepsPerSegment is not None
    langevin = friction is not None
    if langevin:
        if temperature is None:
            raise ValueError("A thermostatted propagator needs a temperature.")
        for name, value in _thermostatVariables(friction, temperature).items():
            integrator.addGlobalVariable(name, value)
        integrator.addGlobalVariable('a', 0.0)
        integrator.addGlobalVariable('b', 0.0)
    if on_device:
        before, after = splitPropagation(stepsPerSegment, segmentOrder)
        integrator.addGlobalVariable(NCMC_WORK_VARIABLE, 0.0)
        integrator.addGlobalVariable(NCMC_INDEX_VARIABLE, 0.0)
        integrator.addGlobalVariable(NCMC_SEGMENTS_VARIABLE, 1.0)
        integrator.addGlobalVariable(NCMC_LAMBDA_VARIABLE, 0.0)
        integrator.addGlobalVariable(NCMC_STEPS_PER_SEGMENT_VARIABLE, float(stepsPerSegment))
        integrator.addGlobalVariable(NCMC_SYMMETRIC_VARIABLE,
                                     1.0 if segmentOrder == SEGMENT_ORDER_SYMMETRIC else 0.0)
        for name in switching_globals:
            integrator.addGlobalVariable(_startVariable(name), 0.0)   # value at lambda = 0
            integrator.addGlobalVariable(_deltaVariable(name), 0.0)   # value at lambda = 1, minus the start value
    else:
        before, after = 0, 1                                         # the plain propagator

    if langevin:
        # The Ornstein-Uhlenbeck coefficients are computed from dt in every call, because dt can be
        # changed.
        integrator.addComputeGlobal('a', f'exp(-{NCMC_FRICTION_VARIABLE}*dt)')
        integrator.addComputeGlobal('b', 'sqrt(1 - a*a)')

    def perturbation() -> None:
        """Advance lambda at fixed coordinates and accumulate the work ``U(new) - U(old)``."""
        # Both energies are read at fixed coordinates between two propagation blocks (see Notes).
        # The first one is already cached from the last force evaluation. The second one is the
        # evaluation that the next velocity kick needs anyway.
        integrator.addComputeGlobal(NCMC_WORK_VARIABLE, f'{NCMC_WORK_VARIABLE} - energy')
        integrator.addComputeGlobal(NCMC_INDEX_VARIABLE, f'{NCMC_INDEX_VARIABLE} + 1')
        integrator.addComputeGlobal(NCMC_LAMBDA_VARIABLE,
                                    f'{NCMC_INDEX_VARIABLE}/{NCMC_SEGMENTS_VARIABLE}')
        for name in switching_globals:
            integrator.addComputeGlobal(
                name,
                f'{_startVariable(name)} + {NCMC_LAMBDA_VARIABLE}*{_deltaVariable(name)}')
        integrator.addComputeGlobal(NCMC_WORK_VARIABLE, f'{NCMC_WORK_VARIABLE} + energy')

    def propagation_step() -> None:
        """Add one MD step to the program, either velocity Verlet with RATTLE or the LFMiddle
        Langevin step."""
        if langevin:
            # LFMiddle, as in the LangevinMiddleIntegrator. The order is kick, half drift,
            # thermostat, half drift, and then SHAKE with the velocity correction. Every update is
            # masked, so a frozen DOF keeps its position and its velocity.
            integrator.addComputePerDof('v', 'v + mobile*dt*f/m')
            integrator.addConstrainVelocities()
            integrator.addComputePerDof('x', 'x + mobile*0.5*dt*v')
            integrator.addComputePerDof('v', 'v + mobile*((a - 1)*v + b*sqrt(kT/m)*gaussian)')
            integrator.addComputePerDof('x', 'x + mobile*0.5*dt*v')
            integrator.addComputePerDof('x1', 'x')
            integrator.addConstrainPositions()
            integrator.addComputePerDof('v', 'v + mobile*(x - x1)/dt')
            return

        # First half-kick of the velocities, for mobile DOFs only.
        integrator.addComputePerDof('v', 'v + mobile*0.5*dt*f/m')

        # Full step of the positions, for mobile DOFs only.
        integrator.addComputePerDof('x', 'x + mobile*dt*v')

        # Save the unconstrained positions, then apply the SHAKE constraints.
        integrator.addComputePerDof('x1', 'x')
        integrator.addConstrainPositions()

        # The RATTLE step corrects the velocities for the displacement by SHAKE, (x - x1)/dt, and
        # applies the second half-kick. Both act on mobile DOFs only. Without the term (x - x1)/dt,
        # the velocities of constrained atoms would be inconsistent with the constraints on the
        # positions. This matters here, because rigid water is exactly what relaxes during each
        # switch.
        integrator.addComputePerDof('v', 'v + mobile*((x - x1)/dt + 0.5*dt*f/m)')
        integrator.addConstrainVelocities()

    if on_device and stepped and stepsPerSegment > 0:
        # One propagation step per call. Every force is evaluated before the only drift of the call,
        # so each evaluation uses the virtual sites that OpenMM placed at the end of the previous
        # call (see Notes).
        integrator.addGlobalVariable(NCMC_SUBSTEP_VARIABLE, 0.0)
        integrator.addGlobalVariable(NCMC_SUBSTEPS_VARIABLE, 0.0)
        integrator.addGlobalVariable('ncmc_due', 0.0)
        if not langevin:
            # From the second call on, close the previous velocity-Verlet step. This is its second
            # half-kick, with the forces at the positions after its drift, and the velocity
            # constraint.
            integrator.beginIfBlock(f'{NCMC_SUBSTEP_VARIABLE} > 0.5')
            integrator.addComputePerDof('v', 'v + mobile*0.5*dt*f/m')
            integrator.addConstrainVelocities()
            integrator.endBlock()
        # Apply the perturbation if the next one is due before this step. Perturbation k comes after
        # (k*stepsPerSegment + before) propagation steps, as in the unrolled program.
        integrator.addComputeGlobal(
            'ncmc_due',
            f'delta({NCMC_SUBSTEP_VARIABLE} - {NCMC_INDEX_VARIABLE}*{int(stepsPerSegment)} - {int(before)})'
            f'*step({NCMC_SEGMENTS_VARIABLE} - {NCMC_INDEX_VARIABLE} - 0.5)')
        integrator.beginIfBlock('ncmc_due > 0.5')
        perturbation()
        integrator.endBlock()
        # Open the next step if the switch has steps left. The last call only closes the last step.
        integrator.beginIfBlock(f'{NCMC_SUBSTEP_VARIABLE} < {NCMC_SUBSTEPS_VARIABLE} - 0.5')
        if langevin:
            propagation_step()                   # LFMiddle evaluates its only force before it drifts
        else:
            integrator.addComputePerDof('v', 'v + mobile*0.5*dt*f/m')
            integrator.addComputePerDof('x', 'x + mobile*dt*v')
            integrator.addComputePerDof('x1', 'x')
            integrator.addConstrainPositions()
            integrator.addComputePerDof('v', 'v + mobile*(x - x1)/dt')
        integrator.endBlock()
        integrator.addComputeGlobal(NCMC_SUBSTEP_VARIABLE, f'{NCMC_SUBSTEP_VARIABLE} + 1')
        return integrator

    # The propagation is written out once for every MD step, which is a single step in the plain
    # propagator. The order is the block before the perturbation, the perturbation with its work at
    # fixed coordinates, and the block after it. With the symmetric order, the two blocks are equal
    # and the segment is a palindrome. With the perturb-first order, the first block is empty and
    # the propagation follows the perturbation and its work.
    for _ in range(before):
        propagation_step()

    if on_device:
        perturbation()

    for _ in range(after):
        propagation_step()

    return integrator


class OnDeviceSwitch(NamedTuple):
    """Describes the switching program of a propagator, as returned by :func:`ncmcOnDeviceSwitch`."""

    #: The ``stepsPerSegment`` for which the program was unrolled.
    stepsPerSegment: int
    #: The global parameters that the program can drive.
    driveable: FrozenSet[str]
    #: The segment order of the program, one of :data:`SEGMENT_ORDERS`.
    segmentOrder: str
    #: Whether the program makes one propagation step per ``step()`` call instead of one segment.
    #: This is the ``stepped`` program of ``_createNCMCPropagator`` for Systems with virtual sites.
    stepped: bool = False

    def calls(self, numSegments: int) -> int:
        """Return the number of ``step()`` calls for a switch of ``numSegments`` segments.

        This is one call per segment. A stepped program needs one call per propagation step and one
        more to close the last step."""
        return numSegments * self.stepsPerSegment + 1 if self.stepped else numSegments


#: Platforms whose ``CustomIntegrator`` places virtual sites only at the end of each ``step()``
#: call. This is OpenMM's reference implementation, which the CPU platform uses as well. The GPU
#: platforms place virtual sites whenever a program applies constraints, so the unrolled switch is
#: exact there.
LATE_VIRTUAL_SITE_PLATFORMS = ("Reference", "CPU")


def hasVirtualSites(system: Any) -> bool:
    """Return whether ``system`` has virtual sites, such as the M site of a four-site water."""
    return any(system.isVirtualSite(i) for i in range(system.getNumParticles()))


def steppedSwitchNeeded(system: Any, platform: Any = None) -> bool:
    """
    Return whether the NCMC switch for ``system`` must be the stepped program.

    This is the program that ``_createNCMCPropagator`` writes with ``stepped``. It is needed if the
    System has virtual sites and ``platform`` places them only at the end of a ``step()`` call
    (:data:`LATE_VIRTUAL_SITE_PLATFORMS`). It is also used if the System has virtual sites and no
    platform is named. OpenMM then chooses the platform, and the stepped program is exact on all of
    them.
    """
    if not hasVirtualSites(system):
        return False
    return platform is None or platform.getName() in LATE_VIRTUAL_SITE_PLATFORMS


def ncmcOnDeviceSwitch(
        ncmcIntegrator: Any) -> Optional[OnDeviceSwitch]:
    """
    Return a description of the on-device switching program of a propagator.

    :class:`~protonica.ncmc.NCMCDriver` uses this function to decide how it runs a switch. If the
    propagator has no such program, lambda and the work have to be advanced from Python.

    Parameters
    ----------
    ncmcIntegrator : openmm.Integrator
        The propagator at :data:`NCMC_INTEGRATOR_INDEX`. The result is ``None`` for everything that
        is not a ``CustomIntegrator`` with the program. Examples are a standard integrator of
        OpenMM, a propagator that was written by the caller, and the plain propagator from
        :func:`createCpHMDIntegrator` before :class:`~protonica.cphsimulation.CpHSimulation`
        rebuilds it.

    Returns
    -------
    OnDeviceSwitch or None
        The ``stepsPerSegment`` for which the program was unrolled, the global parameters that it
        can drive, and its segment order. ``None`` if the propagator has no such program.
    """
    try:
        names = {ncmcIntegrator.getGlobalVariableName(i)
                 for i in range(ncmcIntegrator.getNumGlobalVariables())}
    except AttributeError:                       # not a CustomIntegrator
        return None
    if NCMC_WORK_VARIABLE not in names:
        return None
    stepsPerSegment = int(round(
        ncmcIntegrator.getGlobalVariableByName(NCMC_STEPS_PER_SEGMENT_VARIABLE)))
    suffix = _startVariable("")
    driveable = frozenset(name[:-len(suffix)] for name in names if name.endswith(suffix))
    # A program without this variable comes from a version that had only the perturb-first order.
    symmetric = (NCMC_SYMMETRIC_VARIABLE in names
                 and ncmcIntegrator.getGlobalVariableByName(NCMC_SYMMETRIC_VARIABLE) > 0.5)
    return OnDeviceSwitch(stepsPerSegment, driveable,
                          SEGMENT_ORDER_SYMMETRIC if symmetric else SEGMENT_ORDER_PERTURB_FIRST,
                          NCMC_SUBSTEP_VARIABLE in names)


def rebuildWithNCMCSwitch(compoundIntegrator: Any,
                          titrationSites: Sequence[Any],
                          stepsPerSegment: int,
                          thermostat: bool = False,
                          segmentOrder: str = SEGMENT_ORDER_SYMMETRIC,
                          virtualSites: bool = False,
                          system: Any = None,
                          structural: Optional[LangevinMiddleIntegrator] = None
                          ) -> Optional[CompoundIntegrator]:
    """
    Rebuild a compound integrator so that its propagator contains the on-device switching program.

    The program is unrolled for one value of ``stepsPerSegment`` and contains one compute step for
    each global parameter that is switched. It can therefore be built only when the titration sites
    and the protocol are known. This is the case when
    :class:`~protonica.cphsimulation.CpHSimulation` is created, but not yet when the caller builds
    the integrator. ``CpHSimulation`` calls this function before the ``Context`` exists. Every
    switch then runs on the device, and the caller does not have to ask for it.

    Only a compound integrator from :func:`createCpHMDIntegrator` is rebuilt. It is recognized by
    its ``LangevinMiddleIntegrator`` and its propagator (:func:`isOwnPropagator`). Everything that a
    caller can set on the two integrators is copied:

    - the temperature, the friction, the step sizes and the constraint tolerances
    - the kinetic-energy expression of the propagator
    - the integration force groups, with one set for both integrators (:func:`compoundForceGroups`)
    - the random number seed, with one seed for both integrators (:func:`compoundRandomSeed`)

    The program itself is written again for the protocol. Its variables, the thermostat of the
    propagator and the freeze mask are not copied. :class:`~protonica.cphsimulation.CpHSimulation`
    sets the freeze mask on the new propagator.

    Any other compound is not changed. Its switches are driven segment by segment from Python (see
    :meth:`protonica.ncmc.NCMCDriver.run`).

    Parameters
    ----------
    compoundIntegrator : openmm.CompoundIntegrator
        The compound integrator to rebuild, normally the one from :func:`createCpHMDIntegrator`. It
        must not be bound to a ``Context`` yet.
    titrationSites : sequence of TitrationSite
        The sites whose global parameters the switch drives. They are used to derive the names that
        :class:`~protonica.offsets.ProtonationLambdas` registers for them.
    stepsPerSegment : int
        The ``PropagationKernel.stepsPerSegment`` of the driver. It is written into the program.
    thermostat : bool, default=False
        Give the propagator the Langevin thermostat of the structural integrator, with the same
        temperature and friction. The hybrid engine needs this for the relaxation after an accepted
        move. See ``propagatorFriction`` in :func:`createCpHMDIntegrator`.
    segmentOrder : str, optional
        The ``PropagationKernel.segmentOrder`` of the driver. It is written into the program. See
        :func:`createCpHMDIntegrator`.
    virtualSites : bool, default=False
        Write the program with one propagation step per call. A System with virtual sites needs this
        on a platform that places them late (see :func:`steppedSwitchNeeded`, and ``stepped`` in
        ``_createNCMCPropagator``).
    system : openmm.System, optional
        The System that the integrator will propagate. An ``AndersenThermostat`` in it shares the
        random number seed of the integrators (:func:`compoundRandomSeed`).
    structural : openmm.LangevinMiddleIntegrator, optional
        The integrator from which ``compoundIntegrator`` was made (:func:`compoundFromLangevin`).
        This object itself, and not a copy, becomes the structural integrator of the new compound.
        The settings that a script changes on it then have an effect on the dynamics. The compound
        then owns the integrator. The compound itself is kept for as long as the script keeps the
        integrator.

    Returns
    -------
    openmm.CompoundIntegrator or None
        A new compound integrator with the program. ``None`` if the given one was not built by
        :func:`createCpHMDIntegrator`, because it cannot be reproduced faithfully.

    Raises
    ------
    ValueError
        If the two integrators have different random number seeds (:func:`compoundRandomSeed`) or
        integrate different force groups (:func:`compoundForceGroups`).
    """
    settings = _factorySettings(compoundIntegrator)
    if settings is None:
        return None
    seed = compoundRandomSeed(compoundIntegrator, system)
    groups = compoundForceGroups(compoundIntegrator)
    given = structural
    if structural is None:
        structural = LangevinMiddleIntegrator(settings["langevinTemperature"],
                                              settings["langevinFrictionCoefficient"],
                                              settings["langevinStepSize"])
        structural.setConstraintTolerance(settings["langevinConstraintTolerance"])
    rebuilt = _withPropagator(structural, settings["vvStepSize"], settings["vvConstraintTolerance"],
                              titrationSites, stepsPerSegment,
                              settings["langevinFrictionCoefficient"] if thermostat else None,
                              segmentOrder, virtualSites)
    if given is not None:
        # The compound now owns the integrator and deletes it together with itself. A script may
        # keep the integrator after its simulation is gone, and would then have an object that
        # points to freed memory. A finalizer of the integrator therefore keeps the compound for as
        # long as the integrator exists.
        #
        # A table in this module would do the same, but only until the module is reloaded. The
        # finalizer does not run when Python ends (atexit = False), because an exit function of the
        # script may still use the integrator. The compound must not have a reference back to the
        # integrator, because neither of them would then ever be deleted. A copy of an integrator,
        # or a pickled one, is not part of a compound.
        weakref.finalize(given, id, rebuilt).atexit = False
    # Copy the settings of the two integrators for which the factory function has no argument.
    # Otherwise, a request of the caller would be lost without a message. Examples are a random
    # number seed, and force groups, which change the dynamics.
    propagator = rebuilt.getIntegrator(NCMC_INTEGRATOR_INDEX)
    structural.setIntegrationForceGroups(groups)
    propagator.setIntegrationForceGroups(groups)
    propagator.setKineticEnergyExpression(
        compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX).getKineticEnergyExpression())
    structural.setRandomNumberSeed(seed)
    propagator.setRandomNumberSeed(seed)
    return rebuilt


def refuseIntegratorInUse(integrator: Any) -> None:
    """
    Refuse an integrator that belongs to a simulation or has belonged to one.

    An OpenMM integrator can only be used for one simulation.

    Raises
    ------
    ValueError
        If the integrator is bound to a ``Context``, or if it is part of a compound integrator,
        whether or not the simulation of this compound still exists. A copy of such an integrator is
        accepted. An integrator whose ``Context`` no longer exists cannot be recognized here, so it
        is accepted as well. OpenMM refuses it later, when the next ``Context`` is created. If this
        ``Context`` happens to be at the same place in memory as the old one, OpenMM accepts the
        integrator and runs with it.
    """
    # thisown has to be checked first. If the compound of an integrator no longer exists, the
    # integrator must not be used in any other way.
    if integrator.thisown:
        try:
            integrator.step(0)
        except OpenMMException:                  # "This Integrator is not bound to a context!"
            return
    raise ValueError(
        "The integrator belongs to another simulation, which may no longer exist or may not have been completed. "
        f"An OpenMM integrator can only be used for one simulation. Create a new {type(integrator).__name__} for "
        "this one.")


def compoundFromLangevin(integrator: LangevinMiddleIntegrator) -> CompoundIntegrator:
    """
    Create the compound integrator for constant-pH MD from a standard ``LangevinMiddleIntegrator``.

    With this function, a script can create its integrator as in any other OpenMM script and pass it
    to :class:`~protonica.cphsimulation.CpHSimulation`. The structural integrator of the compound
    gets the temperature, friction, step size, constraint tolerance, integration force groups and
    random number seed of the given integrator. The propagator of the switches gets the same step
    size and constraint tolerance.

    The given integrator is only read here, and the compound contains a copy of it. Later, the
    simulation builds the compound with which it runs, and there it uses the given integrator in
    place of the copy (``structural`` of :func:`rebuildWithNCMCSwitch`).

    Parameters
    ----------
    integrator : openmm.LangevinMiddleIntegrator
        The integrator for the structural dynamics. It must not be bound to a ``Context`` yet.

    Returns
    -------
    openmm.CompoundIntegrator
        A compound as from :func:`createCpHMDIntegrator`, with the settings of ``integrator``.
    """
    compound = createCpHMDIntegrator(
        langevinTemperature=integrator.getTemperature(),
        langevinFrictionCoefficient=integrator.getFriction(),
        langevinStepSize=integrator.getStepSize(),
        langevinConstraintTolerance=integrator.getConstraintTolerance(),
        vvStepSize=integrator.getStepSize(),
        vvConstraintTolerance=integrator.getConstraintTolerance())
    structural = compound.getIntegrator(MD_INTEGRATOR_INDEX)
    structural.setIntegrationForceGroups(integrator.getIntegrationForceGroups())
    structural.setRandomNumberSeed(integrator.getRandomNumberSeed())
    return compound


def followStructuralIntegrator(compoundIntegrator: CompoundIntegrator, stepSize: bool) -> None:
    """
    Adapt the propagator of a compound from this module to its structural integrator.

    A script may have changed the structural integrator since the compound was built, for example
    its temperature or its step size. A propagator with a thermostat, as in the relaxation of the
    hybrid engine, takes over the current temperature and friction. With ``stepSize``, every
    propagator also takes over the current step size and constraint tolerance. The random number
    seed and the force groups stay those with which the ``Context`` was created.

    Parameters
    ----------
    compoundIntegrator : openmm.CompoundIntegrator
        The compound integrator, bound to its ``Context``.
    stepSize : bool
        Whether the two integrators have the same step size and constraint tolerance, as in a
        compound from :func:`compoundFromLangevin`. In :func:`createCpHMDIntegrator`, each of them
        has its own.
    """
    structural = compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX)
    propagator = compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    if stepSize:
        if propagator.getStepSize() != structural.getStepSize():
            propagator.setStepSize(structural.getStepSize())
        if propagator.getConstraintTolerance() != structural.getConstraintTolerance():
            propagator.setConstraintTolerance(structural.getConstraintTolerance())
    names = {propagator.getGlobalVariableName(i) for i in range(propagator.getNumGlobalVariables())}
    if NCMC_FRICTION_VARIABLE in names:
        for name, value in _thermostatVariables(structural.getFriction(), structural.getTemperature()).items():
            if propagator.getGlobalVariableByName(name) != value:
                propagator.setGlobalVariableByName(name, value)


def _thermostatVariables(friction: u.Quantity, temperature: u.Quantity) -> Dict[str, float]:
    """Return the global variables of a propagator with a thermostat, which are the friction (1/ps)
    and the thermal energy (kJ/mol)."""
    return {NCMC_FRICTION_VARIABLE: friction.value_in_unit(u.picosecond ** -1),
            'kT': (u.MOLAR_GAS_CONSTANT_R * temperature).value_in_unit(u.kilojoule_per_mole)}


def hasFreezeMask(integrator: Any) -> bool:
    """Return whether an integrator has the per-atom variable that :func:`setFrozenAtoms` writes.

    The propagator of :func:`createCpHMDIntegrator` has it. A propagator that was written by the
    caller may have it as well."""
    return isinstance(integrator, CustomIntegrator) and any(
        integrator.getPerDofVariableName(i) == NCMC_MOBILE_VARIABLE for i in range(integrator.getNumPerDofVariables()))


def _program(integrator: CustomIntegrator) -> List[Tuple[Any, ...]]:
    """Return the steps of a program, each with its type, its variable and its expression."""
    return [tuple(integrator.getComputationStep(i)) for i in range(integrator.getNumComputations())]


@lru_cache(maxsize=None)
def _plainProgram() -> List[Tuple[Any, ...]]:
    """Return the program of a propagator that has no switch and no thermostat."""
    return _program(_createNCMCPropagator(1.0 * u.femtoseconds, 1e-6))


def isOwnPropagator(integrator: Any) -> bool:
    """
    Return whether a switching propagator was written by this module.

    The result is ``False`` for a propagator from the caller, even if it has a freeze mask. A
    propagator with a switch or a thermostat is recognized by the variables that belong to them. The
    plain propagator has no such variables and is recognized by its program. If the program is a
    different one, the propagator belongs to the caller.
    """
    if not hasFreezeMask(integrator):
        return False
    names = {integrator.getGlobalVariableName(i) for i in range(integrator.getNumGlobalVariables())}
    return bool(names & {NCMC_WORK_VARIABLE, NCMC_FRICTION_VARIABLE}) or _program(integrator) == _plainProgram()


def _factorySettings(compoundIntegrator: Any) -> Optional[Dict[str, Any]]:
    """
    Return the arguments with which :func:`createCpHMDIntegrator` built a compound, or ``None``.

    The arguments are read from the two integrators of the compound. The result is ``None`` for any
    other object. This function also distinguishes a compound that was built by this module from one
    that was assembled by the caller. A compound from this module has a ``LangevinMiddleIntegrator``
    at :data:`MD_INTEGRATOR_INDEX` and a propagator that was written by this module at
    :data:`NCMC_INTEGRATOR_INDEX` (:func:`isOwnPropagator`).

    Only such a compound is rebuilt, and the rules of :func:`compoundRandomSeed` and
    :func:`compoundForceGroups` apply only to it. Any other compound belongs to the caller and is
    left as it is.
    """
    if not isinstance(compoundIntegrator, CompoundIntegrator):
        return None
    if compoundIntegrator.getNumIntegrators() != 2:
        return None
    md_integrator = compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX)
    ncmcIntegrator = compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    if not isinstance(md_integrator, LangevinMiddleIntegrator) or not isOwnPropagator(ncmcIntegrator):
        return None                              # not the pair that createCpHMDIntegrator builds
    return dict(
        langevinTemperature=md_integrator.getTemperature(),
        langevinFrictionCoefficient=md_integrator.getFriction(),
        langevinStepSize=md_integrator.getStepSize(),
        langevinConstraintTolerance=md_integrator.getConstraintTolerance(),
        vvStepSize=ncmcIntegrator.getStepSize(),
        vvConstraintTolerance=ncmcIntegrator.getConstraintTolerance(),
    )


def isOwnCompound(compoundIntegrator: Any) -> bool:
    """
    Return whether a compound integrator was built by this module.

    This is a compound from :func:`createCpHMDIntegrator`, or one that :func:`rebuildWithNCMCSwitch`
    has made from it. The result is ``False`` for a compound that was assembled by the caller.
    """
    return _factorySettings(compoundIntegrator) is not None


def isDerivedSeed(seed: int) -> bool:
    """
    Return whether a random number seed was derived by a simulation from its own seed.

    An integrator, an Andersen thermostat or a barostat gets such a seed if no seed was set on it.
    If one of them is copied after a run and given to another simulation, that simulation does not
    use this seed but derives its own. All derived seeds are below -2**30, so that they can be
    distinguished from the seeds that a script sets.
    """
    return seed < -2**30


def compoundRandomSeed(compoundIntegrator: Any, system: Any = None) -> int:
    """
    Return the random number seed of a compound integrator from :func:`createCpHMDIntegrator`.

    The two integrators and an ``AndersenThermostat`` of the System share this seed. They cannot be
    seeded separately, because they draw from common generators:

    - On the Reference platform, there is one generator for all of them. Each of them seeds it when
      the Context is created, so the last one decides, which is the propagator.
    - On the CPU platform, the Langevin integrator has its own generator. All the others share one,
      as on the Reference platform.
    - On the GPU platforms, there is one generator per Context. OpenMM refuses to create the Context
      if the integrators and an Andersen thermostat have different seeds. Zero is the default in
      OpenMM and means that a new seed is drawn, but in this comparison it counts as a seed like any
      other.

    A seed that is set on only one of them can therefore have no effect on the Reference platform,
    and it raises an error on the GPU platforms. For this reason, the rebuilt compound has one seed,
    and :class:`~protonica.cphsimulation.CpHSimulation` sets it on all of them. If the caller sets a
    seed on either integrator or on the thermostat, it is used for all.

    A seed that another simulation has derived (:func:`isDerivedSeed`) does not count as a seed that
    was set.

    These rules apply to a compound that is built and rebuilt by this module. A compound that was
    assembled by the caller is not rebuilt, and OpenMM uses its seeds as they are. The result is
    then 0.

    Parameters
    ----------
    compoundIntegrator : openmm.CompoundIntegrator
        The compound integrator.
    system : openmm.System, optional
        The System that the compound will propagate. The seed of an ``AndersenThermostat`` is read
        from it.

    Returns
    -------
    int
        The seed, or 0 if none is set. With 0, a new seed is drawn for every Context.

    Raises
    ------
    ValueError
        If two different seeds are set on the integrators and the thermostat.
    """
    if _factorySettings(compoundIntegrator) is None:
        return 0
    seeds = {}
    for index in range(compoundIntegrator.getNumIntegrators()):
        seed = compoundIntegrator.getIntegrator(index).getRandomNumberSeed()
        if seed != 0 and not isDerivedSeed(seed):
            seeds[f"integrator {index}"] = seed
    for index, force in enumerate(system.getForces() if system is not None else ()):
        if isinstance(force, AndersenThermostat):
            seed = force.getRandomNumberSeed()
            if seed != 0 and not isDerivedSeed(seed):
                seeds[f"the Andersen thermostat (force {index})"] = seed
    if len(set(seeds.values())) > 1:
        raise ValueError(
            "Different random number seeds are set ("
            + ", ".join(f"{piece}: {seed}" for piece, seed in seeds.items())
            + "), but the integrators and an Andersen thermostat of one simulation must have the same seed. The "
            "Reference platform uses one generator for all of them, and the GPU platforms refuse to create a "
            "Context with different seeds. Set the seed on only one of them, or the same seed on each.")
    return next(iter(seeds.values()), 0)


def seedAndersenThermostats(system: Any, seed: int) -> None:
    """
    Set the random number seed of the integrators on every ``AndersenThermostat`` of a System.

    This is needed on the GPU platforms. They refuse to create a Context if the thermostat and the
    integrators have different seeds (see :func:`compoundRandomSeed`). On the other platforms, the
    seed of the integrators determines the collisions, whatever the seed of the thermostat is.

    Parameters
    ----------
    system : openmm.System
        The System, before its Context is created.
    seed : int
        The seed from :func:`compoundRandomSeed`. If it is 0 (no seed is set), nothing is changed.
    """
    if seed == 0:
        return
    for force in system.getForces():
        if isinstance(force, AndersenThermostat):
            force.setRandomNumberSeed(seed)


def seedBarostats(system: Any, seed: int) -> None:
    """
    Set the random number seed of the integrators on every barostat of a System that has no seed.

    A barostat draws its box moves on the host, from a generator that it seeds when the Context is
    created. On the Reference platform, the integrators seed this generator again after the
    barostat. The same happens on the CPU platform with the compound integrator of this module. The
    seed of the integrators then determines the box moves, whatever the seed of the barostat is (see
    :func:`compoundRandomSeed`).

    In all other cases, the seed of the barostat determines the box moves. If this seed is 0, the
    barostat draws a new one for every Context. A run in which everything else is seeded could then
    still not be repeated.

    A seed that the caller has set on a barostat is kept. A seed that another simulation has derived
    (:func:`isDerivedSeed`) is replaced.

    Parameters
    ----------
    system : openmm.System
        The System, before its Context is created.
    seed : int
        The seed of the integrators. If it is 0 (no seed is set), nothing is changed.
    """
    if seed == 0:
        return
    for force in system.getForces():
        if not isinstance(force, AndersenThermostat) and hasattr(force, "setRandomNumberSeed"):
            own = force.getRandomNumberSeed()
            if own == 0 or isDerivedSeed(own):
                force.setRandomNumberSeed(seed)


def compoundForceGroups(compoundIntegrator: Any) -> Optional[int]:
    """
    Return the force groups that a compound from :func:`createCpHMDIntegrator` integrates.

    These are the force groups of its structural integrator. Its propagator integrates the same
    ones. The groups of the propagator define the forces that move the atoms during a switch. They
    also define the forces whose energy the on-device program counts as work. Both must be the
    forces that the dynamics sample, because the acceptance criterion would otherwise compare two
    different systems. The rebuilt propagator therefore gets the groups of the structural
    integrator.

    If the propagator was set to other groups than the structural integrator, it is refused. If it
    still has OpenMM's default, which is every group, it gets those of the structural integrator.

    Parameters
    ----------
    compoundIntegrator : openmm.CompoundIntegrator
        The compound integrator.

    Returns
    -------
    int or None
        The groups as the bit mask of OpenMM. ``None`` for a compound that was not built by this
        module. Such a compound is not rebuilt, and its integrators keep the groups that they have.

    Raises
    ------
    ValueError
        If the propagator was set to other groups than the structural integrator.
    """
    if _factorySettings(compoundIntegrator) is None:
        return None
    structural = compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).getIntegrationForceGroups()
    propagator = compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX).getIntegrationForceGroups()
    every_group = CustomIntegrator(0.001).getIntegrationForceGroups()

    def named(mask):
        return "{" + ", ".join(str(group) for group in range(32) if mask >> group & 1) + "}"

    if propagator not in (structural, every_group):
        raise ValueError(
            f"The structural integrator uses the force groups {named(structural)}, but the switching propagator "
            f"uses {named(propagator)}. A switch must use the same forces as the dynamics, both for the motion "
            "and for the work. Set the groups only on the structural integrator, or set the same groups on both.")
    return structural


def armNCMCSwitch(ncmcIntegrator: Any,
                  edgeCoefficients: Mapping[str, Tuple[float, float]],
                  numSegments: int) -> None:
    """
    Prepare a propagator with the on-device program for one switch.

    The function writes the edge of every switched global parameter as a pair ``(start, delta)``.
    The ``addComputeGlobal`` steps of the program later compute ``value(lam) = start + lam*delta``
    from it. The function also sets the accumulated work and the segment counter to zero, and it
    sets the length of the switch. After that, the switch consists of ``numSegments`` steps of the
    compound integrator. For a stepped program, it consists of ``numSegments * stepsPerSegment + 1``
    steps (:meth:`OnDeviceSwitch.calls`). These steps are made by ``NCMCDriver._run_on_device``.

    Parameters
    ----------
    ncmcIntegrator : openmm.CustomIntegrator
        The propagator at :data:`NCMC_INTEGRATOR_INDEX`, with the on-device program.
    edgeCoefficients : mapping of str to (float, float)
        ``{global parameter name: (start, delta)}`` for *every* global parameter that the program
        can drive, from :meth:`protonica.offsets.ProtonationLambdas.edge`. The parameters of a site
        that does not switch in this move get ``(its current value, 0.0)`` and do not change. A
        parameter that is left out would keep the edge of the previous move.
    numSegments : int
        The number of segments in the switch. The number of ``step()`` calls is given by
        :meth:`OnDeviceSwitch.calls`.

    Raises
    ------
    openmm.OpenMMException
        If the propagator was not built to drive one of the names in ``edgeCoefficients``. The
        integrator was then built from other titration sites than those of the switch.
    """
    for name, (start, delta) in edgeCoefficients.items():
        ncmcIntegrator.setGlobalVariableByName(_startVariable(name), float(start))
        ncmcIntegrator.setGlobalVariableByName(_deltaVariable(name), float(delta))
    ncmcIntegrator.setGlobalVariableByName(NCMC_WORK_VARIABLE, 0.0)
    ncmcIntegrator.setGlobalVariableByName(NCMC_INDEX_VARIABLE, 0.0)
    ncmcIntegrator.setGlobalVariableByName(NCMC_LAMBDA_VARIABLE, 0.0)
    ncmcIntegrator.setGlobalVariableByName(NCMC_SEGMENTS_VARIABLE, float(numSegments))
    switch = ncmcOnDeviceSwitch(ncmcIntegrator)
    if switch is not None and switch.stepped:
        ncmcIntegrator.setGlobalVariableByName(NCMC_SUBSTEP_VARIABLE, 0.0)
        ncmcIntegrator.setGlobalVariableByName(NCMC_SUBSTEPS_VARIABLE,
                                                float(numSegments * switch.stepsPerSegment))


def readNCMCWork(ncmcIntegrator: Any) -> float:
    """Return the protocol work accumulated by the on-device switch, as a plain number in kJ/mol."""
    return ncmcIntegrator.getGlobalVariableByName(NCMC_WORK_VARIABLE)


# ============================================================
# Selection of the frozen atoms and the per-DOF freeze mask
# ============================================================

#: The possible values of ``freeze``. In this order, they hold every atom that is not water, only
#: the titratable residues, or nothing fixed during a switch (see :func:`selectFrozenAtoms`).
FREEZE_SELECTIONS = ("solute", "titratable", None)


def selectFrozenAtoms(topology: Any, freeze: Optional[str],
                      titrationSites: Optional[Iterable[Any]] = None) -> Set[int]:
    """
    Return the indices of the atoms that are held fixed during the NCMC switch.

    Parameters
    ----------
    topology : openmm.app.Topology
        The topology of the system. It is used to distinguish the solvent water from the solute, and
        to find the atoms of a titratable residue.
    freeze : {"solute", "titratable", None}
        The atoms to hold fixed during each switch:

        * ``"solute"`` holds every atom that is not water. These are the protein, any ligands and
          the ions. Only the solvent water relaxes and responds to the change of the charges.
        * ``"titratable"`` holds only the residues with a titratable site. Everything else relaxes,
          including the rest of the protein, the ions and the water. This is the *smallest*
          selection with which a proposal that depends on the geometry stays valid, because the
          neighbor graph depends only on the positions of the titrating hydrogens.
        * ``None`` holds nothing, and the whole system relaxes around the changing charges. This is
          only allowed if no proposal depends on the geometry, which means that the move set cannot
          propose a proton transfer (see Notes).
    titrationSites : list of TitrationSite, optional
        Required if ``freeze == "titratable"``. The ``residueIndex`` of each site selects a residue
        to freeze. Ignored otherwise.

    Returns
    -------
    set of int
        The indices of the atoms to freeze, counted from zero. The set is empty for ``freeze=None``.

    Raises
    ------
    ValueError
        If ``freeze`` is an unknown string, or if it is ``"titratable"`` and ``titrationSites`` is
        missing. The error is also raised if the residue index of a titration site does not exist in
        ``topology``.

    Notes
    -----
    Frozen atoms are needed to make the *proposal* valid, and not the NCMC switch. The switch is a
    deterministic, volume-preserving and time-reversible map of phase space, whichever atoms are
    held fixed. The mobile atoms move under a Hamiltonian in which the frozen positions are fixed
    parameters, and the frozen coordinates are mapped to themselves. The argument for detailed
    balance therefore holds for every selection. So does the Jarzynski identity, which follows by
    conditioning on the frozen coordinates and averaging over their equilibrium distribution.

    The selection matters for a proposal whose probability depends on the geometry. Protonica has
    exactly one such proposal. :class:`~protonica.moves.MoveSet` pairs sites for a proton transfer
    by the minimum distance between their titrating hydrogens. The probability of a pair cancels
    between the forward and the reverse move only if the neighbor graph is the same at both ends of
    the switch. This is guaranteed if the titratable residues are frozen, but not with
    ``freeze=None``. Therefore, ``None`` is only allowed if no transfer can be proposed.

    This condition is not checked here, because this function knows only the topology. It is checked
    where the move set is known. :class:`~protonica.cphsimulation.CpHSimulation` does this when it
    is created, and :meth:`~protonica.titration.TitrationManager.runNCMCStage` does it in every
    sweep.
    """
    if freeze is None:
        return set()

    if freeze == "solute":
        frozen: Set[int] = set()
        for residue in topology.residues():
            if residue.name not in WATER_RESIDUE_NAMES:
                frozen.update(atom.index for atom in residue.atoms())
        return frozen

    if freeze == "titratable":
        if titrationSites is None:
            raise ValueError("freeze='titratable' needs titrationSites to find the residues of the sites.")
        residues_by_index = {residue.index: residue for residue in topology.residues()}
        frozen = set()
        for site in titrationSites:
            if site.residueIndex not in residues_by_index:
                raise ValueError(
                    f"A titration site has the residue index {site.residueIndex}, which is not in the topology "
                    f"({len(residues_by_index)} residues). The titration sites and the topology passed to "
                    "selectFrozenAtoms must come from the same system."
                )
            residue = residues_by_index[site.residueIndex]
            frozen.update(atom.index for atom in residue.atoms())
        return frozen

    raise ValueError(
        f"Unknown freeze selection {freeze!r}. Use 'solute', 'titratable' or None."
    )


def setFrozenAtoms(
        ncmcIntegrator: CustomIntegrator,
        frozenIndices: Iterable[int],
        numParticles: int,
) -> None:
    """
    Set the per-DOF freeze mask of an NCMC propagator from :func:`createCpHMDIntegrator`.

    Parameters
    ----------
    ncmcIntegrator : openmm.CustomIntegrator
        The switching propagator, for example
        ``compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)``. It must have the per-DOF
        variable ``mobile``. The values that are set before the integrator has a Context are the
        ones to which ``Context.reinitialize()`` goes back.
    frozenIndices : iterable of int
        The indices of the atoms to hold fixed. For these atoms ``mobile`` is 0. For every other
        atom it is 1, and the atom relaxes.
    numParticles : int
        The total number of particles in the system. The mask has one entry per particle.
    """
    frozen = set(frozenIndices)
    mobile = [
        Vec3(0.0, 0.0, 0.0) if i in frozen else Vec3(1.0, 1.0, 1.0)
        for i in range(numParticles)
    ]
    ncmcIntegrator.setPerDofVariableByName(NCMC_MOBILE_VARIABLE, mobile)

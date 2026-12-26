"""
integrator.py: Provides the CompoundIntegrator used to propagate structural sampling and
non-equilibrium candidate Monte Carlo (NCMC) dynamics for constant-pH molecular dynamics
(CpHMD) simulations in OpenMM, together with the utilities to freeze a selection of atoms
during each NCMC switch.

The NCMC propagator carries the whole switching segment -- the lambda advance and the protocol-work
accumulation as well as the dynamics -- so that a switch is a single ``step()`` call and the energies
the work is built from are the force evaluations the propagation already performs. By default a
segment propagates half its steps, perturbs lambda at fixed coordinates, and propagates the other
half, so that the switch read backwards is the same program and the reverse move the chain makes is
the exact time reversal of the forward one (see :data:`SEGMENT_ORDER_SYMMETRIC`). The program is
written for one propagation length, one segment order and one set of switching globals, so
:class:`~protonica.cphsimulation.CpHSimulation` builds it, through :func:`rebuildWithNCMCSwitch`, once
the sites and the protocol are both settled; what :func:`createCpHMDIntegrator` returns is the plain
propagator. See :func:`_createNCMCPropagator`, and "Delivering the switch: parameter offsets" in the
theory documentation (``docs/theory/parameter-offsets.md``) for what that costs and buys.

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


# Indices of the two integrators within a CpHMD CompoundIntegrator. They are the contract every
# such compound follows, not merely a property of the one built below: CpHSimulation accepts a
# caller's own CompoundIntegrator, so the ordering is an agreement between it, the NCMC driver,
# and the caller. Import these rather than writing the literals.

#: Index of the structural-sampling MD integrator within a CpHMD ``CompoundIntegrator``.
MD_INTEGRATOR_INDEX = 0

#: Index of the NCMC switching propagator within a CpHMD ``CompoundIntegrator``.
NCMC_INTEGRATOR_INDEX = 1

# Global variables the on-device switching program keeps on the NCMC propagator. ncmc_work is the
# accumulated protocol work (kJ/mol) and is also the marker by which NCMCDriver recognizes a
# propagator that carries the program at all; the rest are its state. Every switchable global
# additionally gets a "<name>_start" / "<name>_delta" pair (see _createNCMCPropagator).

#: Integrator global variable holding the accumulated NCMC protocol work, in kJ/mol.
NCMC_WORK_VARIABLE = "ncmc_work"

#: Integrator global variable holding the number of segments completed so far.
NCMC_INDEX_VARIABLE = "ncmc_index"

#: Integrator global variable holding the number of segments in the switch.
NCMC_SEGMENTS_VARIABLE = "ncmc_nseg"

#: Integrator global variable holding the protocol coordinate, ``ncmc_index / ncmc_nseg``.
NCMC_LAMBDA_VARIABLE = "ncmc_lambda"

#: Integrator global variable recording the ``stepsPerSegment`` the program was unrolled for.
NCMC_STEPS_PER_SEGMENT_VARIABLE = "ncmc_steps_per_segment"

#: Integrator global variable holding the friction (1/ps) of a thermostatted propagator; present only
#: on one built with ``propagatorFriction`` (the hybrid engine's post-acceptance relaxation).
NCMC_FRICTION_VARIABLE = "ncmc_friction"

#: Integrator global variable counting the propagation steps a STEPPED program has begun (one per
#: ``step()`` call; see ``stepped`` in :func:`_createNCMCPropagator`). Its presence marks such a program.
NCMC_SUBSTEP_VARIABLE = "ncmc_substep"

#: Integrator global variable holding the number of propagation steps in a stepped program's switch,
#: ``numSegments * stepsPerSegment``, written by :func:`armNCMCSwitch`.
NCMC_SUBSTEPS_VARIABLE = "ncmc_nsub"

#: Per-DOF variable carrying the switching propagator's freeze mask: 1.0 for a degree of freedom that
#: relaxes during a switch, 0.0 for a frozen one.
NCMC_MOBILE_VARIABLE = "mobile"

#: Integrator global variable recording the segment order the program was built with: 1.0 for
#: :data:`SEGMENT_ORDER_SYMMETRIC`, 0.0 for :data:`SEGMENT_ORDER_PERTURB_FIRST`.
NCMC_SYMMETRIC_VARIABLE = "ncmc_symmetric"

#: Segment order: propagate half the steps, perturb lambda (and record the work) at fixed
#: coordinates, propagate the other half. Every segment is then a palindrome, the switch read
#: backwards is the same program, and the chain's reverse move -- the reversed protocol from the
#: momentum-reversed end point -- is the exact time reversal of the forward switch, which is the
#: symmetry the Metropolis test rests on (``docs/theory/ncmc-detailed-balance.md``). The default.
SEGMENT_ORDER_SYMMETRIC = "symmetric"

#: Segment order: perturb lambda first, then propagate the whole segment. The original program. Its
#: reverse move is the time reversal of the forward switch only up to one propagation block moved
#: from one end of the switch to the other. An equilibrium-sampled Crooks test cannot see that
#: residual (the misplaced block is a propagation at a fixed end state, which preserves that state's
#: distribution); it biases the chain only through the correlation between one move's end point and
#: the next attempt's start, and is small whenever the chain re-thermalizes between attempts. Kept
#: for the hybrid engine, whose instantaneous move must relax AFTER its jump, and for reproducing
#: earlier runs.
SEGMENT_ORDER_PERTURB_FIRST = "perturb-first"

#: The segment orders :func:`_createNCMCPropagator` and :class:`~protonica.ncmc.PropagationKernel` accept.
SEGMENT_ORDERS = (SEGMENT_ORDER_SYMMETRIC, SEGMENT_ORDER_PERTURB_FIRST)


def splitPropagation(stepsPerSegment: int, segmentOrder: str) -> Tuple[int, int]:
    """
    Resolve a segment order into the propagation steps before and after the perturbation.

    Parameters
    ----------
    stepsPerSegment : int
        MD steps in the segment, ``>= 0``.
    segmentOrder : str
        One of :data:`SEGMENT_ORDERS`.

    Returns
    -------
    tuple of (int, int)
        ``(steps before the perturbation, steps after it)``; the two sum to ``stepsPerSegment``.

    Raises
    ------
    ValueError
        For an unknown order, a negative step count, or an odd step count under
        :data:`SEGMENT_ORDER_SYMMETRIC`: a segment is a palindrome only if the propagation on the
        two sides of its perturbation is the same length, so an odd count cannot be made
        time-symmetric. Choose an even count, or :data:`SEGMENT_ORDER_PERTURB_FIRST` to keep the
        original order.
    """
    if segmentOrder not in SEGMENT_ORDERS:
        raise ValueError(f"segmentOrder must be one of {SEGMENT_ORDERS}, got {segmentOrder!r}.")
    stepsPerSegment = int(stepsPerSegment)
    if stepsPerSegment < 0:
        raise ValueError(f"stepsPerSegment must be >= 0 (got {stepsPerSegment}).")
    if segmentOrder == SEGMENT_ORDER_PERTURB_FIRST:
        return 0, stepsPerSegment
    if stepsPerSegment % 2:
        raise ValueError(
            f"stepsPerSegment={stepsPerSegment} is odd, and the time-symmetric segment order "
            f"({SEGMENT_ORDER_SYMMETRIC!r}) needs the same number of propagation steps on both sides "
            f"of the perturbation. Use an even number of steps per segment, or "
            f"segmentOrder={SEGMENT_ORDER_PERTURB_FIRST!r} for the original perturb-then-propagate "
            f"segment (whose reverse move retraces the forward switch only up to one propagation block)."
        )
    half = stepsPerSegment // 2
    return half, half


def _startVariable(globalName: str) -> str:
    """Integrator variable holding a switching global's value at ``lambda = 0``."""
    return f"{globalName}_start"


def _deltaVariable(globalName: str) -> str:
    """Integrator variable holding a switching global's ``lambda = 1`` value minus its start."""
    return f"{globalName}_delta"


# Residue names treated as solvent water. Everything else is "solute" for the purposes of
# selectFrozenAtoms(topology, "solute"); extend if a force field uses another water name.
WATER_RESIDUE_NAMES = frozenset({
    "HOH", "WAT", "H2O", "SOL", "TIP", "TIP3", "TIP4", "TIP5",
    "SPC", "SPCE", "T3P", "T4P", "T5P", "TIP3P", "TIP4P", "TIP5P",
})


# noinspection PyUnresolvedReferences
#   openmm.unit builds its unit attributes (picoseconds, femtoseconds, ...) dynamically, so
#   static analyzers cannot resolve them; the references are valid at runtime.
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
    Construct the CompoundIntegrator used for constant-pH MD (CpHMD).

    This helper creates a two-integrator `CompoundIntegrator` that standardizes the
    simulation setup and prevents user-side indexing errors. The two integrators are:

    **Index 0 – `LangevinMiddleIntegrator`**
        - Used for equilibrium molecular dynamics between CpHMD protonation attempts.
        - Implements the LFMiddle discretization
          (J. Phys. Chem. A 2019, 123, 6056–6079).
        - Constraint tolerance can be configured.

    **Index 1 – Custom Velocity-Verlet (VV + RATTLE) Integrator**
        - Used exclusively for propagating the non-equilibrium candidate Monte Carlo
          (NCMC) switching protocol.
        - Implements symplectic velocity Verlet with RATTLE position and velocity
          constraints.
        - Carries the whole NCMC segment once :class:`~protonica.cphsimulation.CpHSimulation`
          has rebuilt it for the protocol in force (see :func:`rebuildWithNCMCSwitch`): it
          advances the switching sites' global parameters and accumulates the protocol work on
          the device, so one ``step()`` is one segment and a switch is a single call (see
          :func:`_createNCMCPropagator`). As returned from here it is the plain propagator, one
          ``step()`` per MD step.
        - Carries a per-DOF ``mobile`` freeze mask (default: all mobile). Pinning atoms
          via :func:`setFrozenAtoms` holds them fixed for the whole switch so only the
          chosen complement (the solvent) relaxes; the mask lives on this integrator only,
          so regular MD at index 0 is unaffected.
        - Deliberately omits ``addUpdateContextState``, so neither a barostat nor an
          Andersen thermostat can act during a switch (see the note under
          :func:`_createNCMCPropagator`).
        - Constraint tolerance can be configured.

    Parameters
    ----------
    langevinTemperature : openmm.unit.Quantity, optional
        Target temperature of the Langevin thermostat. Default is 298.15 K.
    langevinFrictionCoefficient : openmm.unit.Quantity, optional
        Friction coefficient :math:`γ` for the Langevin integrator. Default is 1/ps.
    langevinStepSize : openmm.unit.Quantity, optional
        Time step for the Langevin integrator. Default is 2 fs.
    langevinConstraintTolerance : float, optional
        Constraint tolerance applied to the Langevin integrator. Default is 1e-5.
    vvStepSize : openmm.unit.Quantity, optional
        Time step for the NCMC velocity-Verlet integrator. Default is 2 fs.
    vvConstraintTolerance : float, optional
        Constraint tolerance applied to the NCMC velocity-Verlet integrator. Default is 1e-5.
    titrationSites : sequence of TitrationSite, optional
        The titratable residues the switch will drive, used only to derive the names of the global
        parameters :class:`~protonica.offsets.ProtonationLambdas` will register for them. Supplied
        by :class:`~protonica.cphsimulation.CpHSimulation` through :func:`rebuildWithNCMCSwitch`,
        which is where the sites and the protocol are both known; there is no need to pass it here.
    stepsPerSegment : int, optional
        The ``PropagationKernel.stepsPerSegment`` the switch will use. The propagation is written
        out this many times in the integrator's program, so the value is baked in and the
        propagator can only be used with a matching :class:`~protonica.ncmc.NCMCDriver`. Supplied
        together with ``titrationSites``, and for the same reason.
    virtualSites : bool, default=False
        Write the switching program one propagation step per ``step()`` call, as a System with
        virtual sites needs on a platform that places them only at the end of a call
        (:func:`steppedSwitchNeeded`; ``stepped`` in :func:`_createNCMCPropagator`).
    propagatorFriction : openmm.unit.Quantity, optional
        Make the propagator a Langevin one (the LFMiddle discretization of index 0, at
        ``langevinTemperature``) with this friction, acting on the mobile degrees of freedom only.
        ``None`` (the default) keeps the velocity-Verlet propagator an NCMC switch needs. Only the
        hybrid engine's post-acceptance solvent relaxation asks for it, as Amber relaxes under its
        thermostat; :class:`~protonica.cphsimulation.CpHSimulation` supplies it through
        :func:`rebuildWithNCMCSwitch`. A friction given here does not reach a simulation: the
        propagator is rebuilt as the engine has it.
    segmentOrder : str, optional
        Where in a segment the perturbation sits: :data:`SEGMENT_ORDER_SYMMETRIC` (the default)
        propagates half the steps, perturbs, and propagates the other half, which makes the switch
        exactly time-reversible; :data:`SEGMENT_ORDER_PERTURB_FIRST` perturbs first and then
        propagates the whole segment. The symmetric order needs an even ``stepsPerSegment``.
        Supplied by :class:`~protonica.cphsimulation.CpHSimulation` from the driver's
        :class:`~protonica.ncmc.PropagationKernel`.

    Returns
    -------
    CompoundIntegrator
        A fully configured `CompoundIntegrator` with:
        - index 0: LFMiddle Langevin integrator
        - index 1: Velocity-Verlet (RATTLE) NCMC integrator
        Switch the active integrator using:
        ``compound.setCurrentIntegrator(0 or 1)``.

    Notes
    -----
    This function centralizes CpHMD integrator construction to ensure that:

    - the integrator ordering is always correct,
    - constraint tolerances are consistent,
    - users cannot accidentally misconfigure integrator indices,
    - NCMC propagation uses a clean, minimal, reproducible VV+RATTLE kernel,
    - the switch runs at fixed volume, with momenta of its own, even when the system
      carries a barostat or an Andersen thermostat.

    Both are perfectly welcome on a CpHMD system: they act during the structural sampling
    at index 0, and the propagator here, together with
    :func:`protonica.ncmc.suspendBarostats` and
    :func:`protonica.ncmc.suspendThermostats`, keeps them out of every switch.

    Raises
    ------
    ValueError
        If only one of ``titrationSites`` / ``stepsPerSegment`` is given (the on-device switch
        needs both), if ``stepsPerSegment`` is negative, if ``segmentOrder`` is unknown, or if
        it is :data:`SEGMENT_ORDER_SYMMETRIC` with an odd ``stepsPerSegment`` (see
        :func:`splitPropagation`).

    Examples
    --------
    >>> integrator = createCpHMDIntegrator()
    >>> integrator.setCurrentIntegrator(0)   # structural-sampling MD
    >>> integrator.setCurrentIntegrator(1)   # NCMC switching propagation

    Hand it to :class:`~protonica.cphsimulation.CpHSimulation`, which rebuilds the propagator for
    the protocol it is given so that the switch runs on the device.
    """
    # Langevin dynamics with LFMiddle discretization (index 0 -- structural MD)
    structural = LangevinMiddleIntegrator(langevinTemperature, langevinFrictionCoefficient, langevinStepSize)
    structural.setConstraintTolerance(langevinConstraintTolerance)
    return _withPropagator(structural, vvStepSize, vvConstraintTolerance, titrationSites, stepsPerSegment,
                           propagatorFriction, segmentOrder, virtualSites)


def _withPropagator(structural: LangevinMiddleIntegrator, vvStepSize: u.Quantity, vvConstraintTolerance: float,
                    titrationSites: Optional[Sequence[Any]], stepsPerSegment: Optional[int],
                    propagatorFriction: Optional[u.Quantity], segmentOrder: str,
                    virtualSites: bool) -> CompoundIntegrator:
    """
    The compound integrator of :func:`createCpHMDIntegrator`, whose arguments these are, around the
    structural integrator that is given. The compound owns it from then on, and nothing is refused
    after that.
    """
    if (titrationSites is None) != (stepsPerSegment is None):
        raise ValueError(
            "createCpHMDIntegrator needs both titrationSites and stepsPerSegment to build the "
            "on-device switching propagator, or neither for the plain one; got "
            f"titrationSites={'a sequence' if titrationSites is not None else None} and "
            f"stepsPerSegment={stepsPerSegment!r}. The propagation is unrolled "
            "stepsPerSegment times inside the integrator, so the protocol has to be known here."
        )
    if stepsPerSegment is not None and stepsPerSegment < 0:
        raise ValueError(f"stepsPerSegment must be >= 0 (got {stepsPerSegment}).")
    if segmentOrder not in SEGMENT_ORDERS:
        raise ValueError(f"segmentOrder must be one of {SEGMENT_ORDERS}, got {segmentOrder!r}.")
    if stepsPerSegment is not None:
        splitPropagation(stepsPerSegment, segmentOrder)      # rejects an odd symmetric segment

    # ============================================================
    # NCMC switching propagator (freeze-capable Velocity Verlet + RATTLE)
    # ============================================================
    switching_globals: Sequence[str] = ()
    if titrationSites is not None:
        # Imported here rather than at module scope: offsets imports titrationData, which has no
        # need of this module, and a top-level import would tie the integrator to the offset
        # machinery for every caller including those building the plain propagator.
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
    # addIntegrator appends, so the call order is what fixes the two indices.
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
    Build the NCMC switching propagator: Velocity Verlet + RATTLE with a per-DOF freeze mask.

    A per-DOF variable ``mobile`` (default 1.0 for every DOF) multiplies both the velocity
    kicks and the position drift, so setting a particle's ``mobile`` to 0 pins it: it neither
    drifts nor accumulates velocity from the forces, while its charges may still be perturbed
    by the NCMC protocol. With the mask left at its default the integrator is a plain VV+RATTLE
    kernel, identical to the unmasked propagator. Set the mask with :func:`setFrozenAtoms`.

    Given ``switching_globals`` and ``stepsPerSegment``, the program additionally carries a whole
    NCMC segment, so one ``step()`` is one segment and :class:`~protonica.ncmc.NCMCDriver` runs a
    switch with a single call. With the default :data:`SEGMENT_ORDER_SYMMETRIC`::

        <velocity Verlet + RATTLE>  x stepsPerSegment/2
        ncmc_work   = ncmc_work - energy          # U(lambda_k, x_k)
        ncmc_index  = ncmc_index + 1
        ncmc_lambda = ncmc_index/ncmc_nseg        # exactly 1.0 on the last segment
        <g = g_start + ncmc_lambda*g_delta>       # one step per switching global
        ncmc_work   = ncmc_work + energy          # U(lambda_k+1, x_k)
        <velocity Verlet + RATTLE>  x stepsPerSegment/2

    and with :data:`SEGMENT_ORDER_PERTURB_FIRST` the perturbation block comes first and the whole
    propagation follows it. The perturbation changes the Hamiltonian, not the phase-space point, so
    the switch is the composition of the propagations at successive lambda values. Read backwards,
    the symmetric program is itself (half a block at the final lambda, full blocks at the
    intermediate ones, half a block at the initial one), so the reversed protocol run from the
    momentum-reversed end point retraces the forward switch exactly and ends at the momentum-reversed
    start. The perturb-first program propagates a full block at every lambda but the initial one;
    its reversed protocol propagates at every lambda but the final one, and the two differ by one
    block moved from one end of the switch to the other.

    Parameters
    ----------
    stepsize : openmm.unit.Quantity
        Integration time step.
    constraint_tolerance : float
        Constraint tolerance for the SHAKE/RATTLE projections.
    switching_globals : sequence of str, optional
        Every ``NonbondedForce`` global parameter the switch may drive, i.e.
        ``ProtonationLambdas.names()``. Each gets a ``<name>_start`` / ``<name>_delta`` pair of
        integrator variables, written once per move by :class:`~protonica.ncmc.NCMCMove`.
    stepsPerSegment : int, optional
        Number of propagation steps per segment, written out that many times in the program.
    friction, temperature : openmm.unit.Quantity, optional
        Given a friction, each propagation step is a Langevin step instead -- the LFMiddle
        discretization OpenMM's ``LangevinMiddleIntegrator`` uses, at ``temperature`` -- with the
        kicks, drifts and the Ornstein-Uhlenbeck velocity update all masked by ``mobile``, so frozen
        atoms stay put and keep their velocities. For the hybrid engine's post-acceptance relaxation
        only, whose work is discarded; an NCMC switch keeps the deterministic velocity Verlet.
    segmentOrder : str, optional
        :data:`SEGMENT_ORDER_SYMMETRIC` (default) or :data:`SEGMENT_ORDER_PERTURB_FIRST`; see
        :func:`splitPropagation`, which also rejects an odd ``stepsPerSegment`` under the
        symmetric order.
    stepped : bool, default=False
        Write the on-device program one propagation step per ``step()`` call instead of one segment
        per call -- what a System with virtual sites (a four-site water such as OPC or TIP4P-Ew)
        needs; see "Virtual sites" below. Ignored without ``stepsPerSegment`` or when it is 0
        (nothing then moves between force evaluations).

    Returns
    -------
    CustomIntegrator
        The switching propagator, ready to be added to a ``CompoundIntegrator`` at
        :data:`NCMC_INTEGRATOR_INDEX`.

    Notes
    -----
    Three details of the on-device program are load-bearing and easy to undo by accident.

    **The propagation is unrolled, not looped.** ``CustomIntegrator`` decides per program step
    whether a force evaluation must also compute the potential energy, and errs on the side of
    computing both whenever any path from that step reaches an ``energy`` read before the forces
    are next invalidated -- including the path that wraps around into the next call, which OpenMM's
    analysis explicitly considers ("we also need to consider two full passes through the
    algorithm", ``openmmapi/src/CustomIntegratorUtilities.cpp``). A program containing a single
    propagation step therefore computes the energy on *every* step, which measures ~25% slower and
    cancels the whole saving. Written out, only the last propagation step of a segment can reach
    the work accumulation, so exactly two evaluations per segment carry the energy and the rest are
    pure force evaluations -- which is why a per-step counter and a ``while`` block around the
    propagation both fail where this succeeds.

    **The two energy reads sit between two propagation blocks.** The first is free: it reads the
    energy at ``(lambda_k, x_k)``, which the last force evaluation before it already computed (the
    preceding half block's last step under the symmetric order, the previous segment's last step
    under perturb-first). The second is the evaluation the next velocity kick needs anyway, at the
    new lambda and unchanged coordinates. So the work costs no force evaluation of its own, and the
    switch runs at the cost of its own molecular dynamics, whichever order is used.

    **Virtual sites.** OpenMM's reference implementation of ``CustomIntegrator``, which the CPU
    platform runs as well, places virtual sites at the end of each ``step()`` call only, not after a
    position update inside one (the GPU platforms -- CUDA, OpenCL, HIP -- place them whenever the
    program applies constraints, and are not affected). There, every force evaluation after the first
    drift of a call sees each virtual site where its parents were at the start of the call. For a
    four-site water the massless M site carries the whole negative charge: the forces are wrong from
    the second step of a call on, a segment of tens of steps blows up (NaN coordinates), and even a
    single velocity Verlet step per call heats the system, because its closing kick is evaluated after
    the drift. The ``stepped`` program therefore takes one propagation step per call and evaluates
    every force before that call's only drift: a call closes the previous step with its
    second half-kick, applies the perturbation when one is due, and opens the next step with the first
    half-kick and the drift. The arithmetic is the unrolled program's, in the same order -- for a
    system without virtual sites the two trajectories agree to round-off -- moved across call
    boundaries, so a switch of ``numSegments`` segments is ``numSegments * stepsPerSegment + 1``
    calls, the last one only closing the last step (:meth:`OnDeviceSwitch.calls`). The perturbation
    sits in an ``if`` block on the step counter, and OpenMM then computes the energy with every force
    evaluation (see the first note), so the stepped switch costs more than the unrolled one; it is
    built only where it is needed (:func:`steppedSwitchNeeded`): for a System with virtual sites on a
    platform that places them late, or on an unnamed one.

    **Lambda is ``ncmc_index/ncmc_nseg``, not an accumulated sum.** Integer over equal integer is
    exactly 1.0 on the last segment, and since a start is 0 or 1 and a delta is -1, 0 or +1,
    ``start + 1.0*delta`` is then exactly the target vertex. Accumulating ``lambda += dlambda``
    would drift by a few ulp and leave the Context at a fractional protonation state.

    The program below deliberately contains no ``addUpdateContextState`` step. That step is what
    lets a Force update the Context between time steps, and it is where a Monte Carlo barostat
    attempts its volume moves and an Andersen thermostat its velocity collisions, so leaving it
    out means neither can act while this propagator runs (unlike a stock OpenMM integrator, which
    updates the context state at every step). The switch has to run at fixed volume with momenta of
    its own: a volume move would displace the atoms the ``mobile`` mask pins and add box work that
    :class:`~protonica.ncmc.NCMCDriver` does not measure, and a velocity collision would overwrite
    the momenta the mask is there to preserve and break the time-reversal that the rejected-move
    protocol undoes. Do not add the step. :func:`protonica.ncmc.suspendBarostats` and
    :func:`protonica.ncmc.suspendThermostats` enforce the same invariants from the driver side,
    for propagators this module did not build.
    """
    integrator = CustomIntegrator(stepsize)
    integrator.setConstraintTolerance(constraint_tolerance)

    # Per-DOF freeze mask: 1 = relaxes during the switch, 0 = frozen. Default all-mobile.
    integrator.addPerDofVariable(NCMC_MOBILE_VARIABLE, 1.0)
    # Scratch: the unconstrained drifted positions, for the SHAKE velocity correction below.
    integrator.addPerDofVariable('x1', 0.0)

    # stepsPerSegment alone decides, so a system whose sites happen to own no globals (every site
    # single-state, which only arises in degenerate test systems) still gets the program it asked
    # for rather than silently falling back to the plain propagator. createCpHMDIntegrator has
    # already rejected one argument without the other.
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
            integrator.addGlobalVariable(_deltaVariable(name), 0.0)   # lambda = 1 value, minus it
    else:
        before, after = 0, 1                                         # the plain propagator

    if langevin:
        # The Ornstein-Uhlenbeck coefficients, from dt as it stands at each call (it can be reset).
        integrator.addComputeGlobal('a', f'exp(-{NCMC_FRICTION_VARIABLE}*dt)')
        integrator.addComputeGlobal('b', 'sqrt(1 - a*a)')

    def perturbation() -> None:
        """Advance lambda at fixed coordinates and accumulate the work ``U(new) - U(old)``."""
        # Both energy reads sit at fixed coordinates between two propagation blocks (see Notes): the
        # first is already cached from the last force evaluation before it, and the second is the
        # evaluation the next velocity kick needs anyway.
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
        """One MD step of the segment: velocity Verlet + RATTLE, or the LFMiddle Langevin step."""
        if langevin:
            # LFMiddle, as LangevinMiddleIntegrator: kick, half drift, thermostat, half drift, then
            # SHAKE with the velocity correction. Every update is masked, so a frozen DOF keeps its
            # position and its velocity.
            integrator.addComputePerDof('v', 'v + mobile*dt*f/m')
            integrator.addConstrainVelocities()
            integrator.addComputePerDof('x', 'x + mobile*0.5*dt*v')
            integrator.addComputePerDof('v', 'v + mobile*((a - 1)*v + b*sqrt(kT/m)*gaussian)')
            integrator.addComputePerDof('x', 'x + mobile*0.5*dt*v')
            integrator.addComputePerDof('x1', 'x')
            integrator.addConstrainPositions()
            integrator.addComputePerDof('v', 'v + mobile*(x - x1)/dt')
            return

        # first half-step velocity update (mobile DOFs only)
        integrator.addComputePerDof('v', 'v + mobile*0.5*dt*f/m')

        # full-step position update (mobile DOFs only)
        integrator.addComputePerDof('x', 'x + mobile*dt*v')

        # save the pre-constraint positions, then enforce SHAKE position constraints
        integrator.addComputePerDof('x1', 'x')
        integrator.addConstrainPositions()

        # RATTLE: reconcile the velocities with the SHAKE displacement ((x - x1)/dt), then apply
        # the second half-step kick -- both for mobile DOFs only. Omitting the (x - x1)/dt term
        # (as an earlier version did) leaves constrained atoms' velocities inconsistent with the
        # position constraint, which matters here because rigid solvent water is exactly what
        # relaxes during each switch.
        integrator.addComputePerDof('v', 'v + mobile*((x - x1)/dt + 0.5*dt*f/m)')
        integrator.addConstrainVelocities()

    if on_device and stepped and stepsPerSegment > 0:
        # One propagation step per call, every force evaluated before the call's only drift, so
        # that each sees the virtual sites OpenMM placed at the end of the previous call (see Notes).
        integrator.addGlobalVariable(NCMC_SUBSTEP_VARIABLE, 0.0)
        integrator.addGlobalVariable(NCMC_SUBSTEPS_VARIABLE, 0.0)
        integrator.addGlobalVariable('ncmc_due', 0.0)
        if not langevin:
            # Close the previous velocity Verlet step, from the second call on: its second half-kick,
            # at the forces of the positions it drifted to, and the velocity constraint.
            integrator.beginIfBlock(f'{NCMC_SUBSTEP_VARIABLE} > 0.5')
            integrator.addComputePerDof('v', 'v + mobile*0.5*dt*f/m')
            integrator.addConstrainVelocities()
            integrator.endBlock()
        # The perturbation, when the next one is due before this step: perturbation k comes after
        # k*stepsPerSegment + before propagation steps, as in the unrolled program.
        integrator.addComputeGlobal(
            'ncmc_due',
            f'delta({NCMC_SUBSTEP_VARIABLE} - {NCMC_INDEX_VARIABLE}*{int(stepsPerSegment)} - {int(before)})'
            f'*step({NCMC_SEGMENTS_VARIABLE} - {NCMC_INDEX_VARIABLE} - 0.5)')
        integrator.beginIfBlock('ncmc_due > 0.5')
        perturbation()
        integrator.endBlock()
        # Open the next step while the switch has steps left: the last call only closes.
        integrator.beginIfBlock(f'{NCMC_SUBSTEP_VARIABLE} < {NCMC_SUBSTEPS_VARIABLE} - 0.5')
        if langevin:
            propagation_step()                   # LFMiddle evaluates its one force before drifting
        else:
            integrator.addComputePerDof('v', 'v + mobile*0.5*dt*f/m')
            integrator.addComputePerDof('x', 'x + mobile*dt*v')
            integrator.addComputePerDof('x1', 'x')
            integrator.addConstrainPositions()
            integrator.addComputePerDof('v', 'v + mobile*(x - x1)/dt')
        integrator.endBlock()
        integrator.addComputeGlobal(NCMC_SUBSTEP_VARIABLE, f'{NCMC_SUBSTEP_VARIABLE} + 1')
        return integrator

    # The propagation is written out once per MD step (once, for the plain propagator): the block
    # before the perturbation, the perturbation and its work at FIXED coordinates, the block after.
    # Under the symmetric order the two blocks are equal and the segment is a palindrome; under
    # perturb-first the first block is empty and the segment is perturb -> work -> propagate.
    for _ in range(before):
        propagation_step()

    if on_device:
        perturbation()

    for _ in range(after):
        propagation_step()

    return integrator


class OnDeviceSwitch(NamedTuple):
    """What :func:`ncmcOnDeviceSwitch` reads back off a propagator carrying the switching program."""

    #: The ``stepsPerSegment`` the program was unrolled for.
    stepsPerSegment: int
    #: The global parameters the program can drive.
    driveable: FrozenSet[str]
    #: The segment order the program was built with, one of :data:`SEGMENT_ORDERS`.
    segmentOrder: str
    #: Whether the program takes one propagation step per ``step()`` call (``stepped`` in
    #: :func:`_createNCMCPropagator`, for Systems with virtual sites) rather than one segment.
    stepped: bool = False

    def calls(self, numSegments: int) -> int:
        """The ``step()`` calls a switch of ``numSegments`` segments takes: one per segment, or, for a
        stepped program, one per propagation step and one to close the last."""
        return numSegments * self.stepsPerSegment + 1 if self.stepped else numSegments


#: Platforms whose ``CustomIntegrator`` places virtual sites only at the end of each ``step()`` call:
#: OpenMM's reference implementation, which the CPU platform runs too. The GPU platforms place them
#: whenever a program applies constraints, so the unrolled switch is exact there.
LATE_VIRTUAL_SITE_PLATFORMS = ("Reference", "CPU")


def hasVirtualSites(system: Any) -> bool:
    """Whether ``system`` has any virtual site (a four-site water's M site, say)."""
    return any(system.isVirtualSite(i) for i in range(system.getNumParticles()))


def steppedSwitchNeeded(system: Any, platform: Any = None) -> bool:
    """
    Whether the NCMC switch over ``system`` must be the stepped program (``stepped`` in
    :func:`_createNCMCPropagator`): the System has virtual sites, and ``platform`` places them only at
    the end of a ``step()`` call (:data:`LATE_VIRTUAL_SITE_PLATFORMS`) or is not named -- OpenMM then
    chooses, and the stepped program is exact on every platform.
    """
    if not hasVirtualSites(system):
        return False
    return platform is None or platform.getName() in LATE_VIRTUAL_SITE_PLATFORMS


def ncmcOnDeviceSwitch(
        ncmcIntegrator: Any) -> Optional[OnDeviceSwitch]:
    """
    Describe the on-device switching program a propagator carries, if it carries one.

    :class:`~protonica.ncmc.NCMCDriver` calls this to decide whether it can run a switch with a
    single ``step()`` or has to drive it segment by segment from Python.

    Parameters
    ----------
    ncmcIntegrator : openmm.Integrator
        The propagator at :data:`NCMC_INTEGRATOR_INDEX`. Anything that is not a
        ``CustomIntegrator`` carrying the program (a stock OpenMM integrator, a caller's own
        propagator, or the plain one :func:`createCpHMDIntegrator` returns before
        :class:`~protonica.cphsimulation.CpHSimulation` rebuilds it) gives ``None``.

    Returns
    -------
    OnDeviceSwitch or None
        The ``stepsPerSegment`` the program was unrolled for, the global parameters it can
        drive, and its segment order; ``None`` if the propagator carries no such program.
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
    # A program without the marker predates the symmetric segment and is perturb-first.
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
    Rebuild a compound integrator so that its propagator carries the on-device switching program.

    The program is unrolled for one ``stepsPerSegment`` and carries one compute step per
    switching global, so it can only be built once the titration sites and the protocol are known.
    That is when :class:`~protonica.cphsimulation.CpHSimulation` is constructed rather than when the
    caller builds the integrator, so CpHSimulation calls this before the ``Context`` exists and
    every switch runs on the device without the caller having to ask for it.

    Only a compound integrator built by :func:`createCpHMDIntegrator` is rebuilt, recognized by its
    ``LangevinMiddleIntegrator`` and its propagator (:func:`isOwnPropagator`). What a caller can set
    on the two integrators is carried over: temperature, friction, step sizes and constraint
    tolerances, the propagator's kinetic-energy expression, the integration force groups
    (:func:`compoundForceGroups`: one set for both) and the random number seed
    (:func:`compoundRandomSeed`: one seed for both). The program itself is written anew for the
    protocol: its variables, the propagator's thermostat and the freeze mask (which
    :class:`~protonica.cphsimulation.CpHSimulation` sets once the Context exists) are not copied.
    Anything else is left untouched and drives its switches segment by segment from Python (see
    :meth:`protonica.ncmc.NCMCDriver.run`).

    Parameters
    ----------
    compoundIntegrator : openmm.CompoundIntegrator
        The compound integrator to rebuild, normally the one from :func:`createCpHMDIntegrator`.
        It must not yet be bound to a ``Context``.
    titrationSites : sequence of TitrationSite
        The sites whose global parameters the switch drives, used to derive the names
        :class:`~protonica.offsets.ProtonationLambdas` registers for them.
    stepsPerSegment : int
        The driver's ``PropagationKernel.stepsPerSegment``, written into the program.
    thermostat : bool, default=False
        Give the propagator the structural-MD integrator's Langevin thermostat (its temperature and
        friction), for the hybrid engine's post-acceptance relaxation. See
        :func:`createCpHMDIntegrator` (``propagatorFriction``).
    segmentOrder : str, optional
        The driver's ``PropagationKernel.segmentOrder``, written into the program. See
        :func:`createCpHMDIntegrator`.
    virtualSites : bool, default=False
        Write the program one propagation step per call, as a System with virtual sites needs on a
        platform that places them late (:func:`steppedSwitchNeeded`; ``stepped`` in
        :func:`_createNCMCPropagator`).
    system : openmm.System, optional
        The System the integrator will run. An ``AndersenThermostat`` in it shares the integrators'
        random number seed (:func:`compoundRandomSeed`).
    structural : openmm.LangevinMiddleIntegrator, optional
        The integrator that ``compoundIntegrator`` was wrapped from (:func:`compoundFromLangevin`).
        It becomes the structural integrator of the new compound itself, and not a copy of it, so
        that what a script sets on it reaches the dynamics. The compound owns it then, and is kept
        for as long as the script keeps the integrator.

    Returns
    -------
    openmm.CompoundIntegrator or None
        A new compound integrator carrying the program, or ``None`` if the one passed in was not
        built by :func:`createCpHMDIntegrator` and so cannot be reproduced faithfully.

    Raises
    ------
    ValueError
        If the two integrators carry different random number seeds (:func:`compoundRandomSeed`) or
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
        # The compound owns the integrator now, and deletes it with itself: a script that still holds the
        # integrator of a simulation that is gone would hold the name of freed memory. So a finalizer of
        # the integrator keeps the compound for as long as there is the integrator. (A table of this module
        # would do so until the module is reloaded. The finalizer does not run when Python ends, where an
        # exit function of the script may still ask the integrator something. No reference may lead from the
        # compound back to the integrator: the two would then stay for good. A copy of an integrator, or a
        # pickled one, is part of no compound.)
        weakref.finalize(given, id, rebuilt).atexit = False
    # What a caller can set on the two integrators and the factory has no argument for. Leaving
    # any of it behind would silently drop a request: a seed that was set, or force groups, which
    # change the dynamics.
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
    Refuse an integrator that a simulation has, or had: an OpenMM integrator serves one.

    Raises
    ------
    ValueError
        If the integrator is part of a compound integrator, whether or not its simulation is still
        there, or bound to a ``Context``. (A copy of it is free. One that was bound to a ``Context``
        which is gone looks free too. OpenMM refuses it when the next ``Context`` is made, or takes it and
        runs with it, if that one happens to lie where the old one did in memory.)
    """
    # (In this order: an integrator whose compound is gone must not be asked for anything else.)
    if integrator.thisown:
        try:
            integrator.step(0)
        except OpenMMException:                  # "This Integrator is not bound to a context!"
            return
    raise ValueError(
        f"The integrator is that of another simulation, or of one that is gone or could not be made: an OpenMM "
        f"integrator serves one simulation. Make a new {type(integrator).__name__} for this one.")


def compoundFromLangevin(integrator: LangevinMiddleIntegrator) -> CompoundIntegrator:
    """
    Wrap a stock ``LangevinMiddleIntegrator`` in the compound integrator constant-pH MD runs with.

    This is what lets a script build its integrator as any OpenMM script does and hand it to
    :class:`~protonica.cphsimulation.CpHSimulation`. The structural integrator of the compound
    takes the caller's temperature, friction, step size, constraint tolerance, integration force
    groups and random number seed; the switching propagator takes the same step size and
    tolerance. The caller's own object is read here and not used. The simulation puts it into the
    compound that it runs with, in the place of that copy (``structural`` of
    :func:`rebuildWithNCMCSwitch`).

    Parameters
    ----------
    integrator : openmm.LangevinMiddleIntegrator
        The integrator the structural dynamics are to run with. Not yet bound to a ``Context``.

    Returns
    -------
    openmm.CompoundIntegrator
        As from :func:`createCpHMDIntegrator`, configured like ``integrator``.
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
    Bring the propagator of a compound this module built in line with the structural integrator as it
    is now, which a script may have changed since: heated, or given another step size.

    A thermostatted propagator (the relaxation of the hybrid engine) takes its temperature and its
    friction, and with ``stepSize`` every propagator takes its step size and its constraint
    tolerance. The random number seed and the force groups are those the ``Context`` was made with.

    Parameters
    ----------
    compoundIntegrator : openmm.CompoundIntegrator
        The compound integrator, bound to its ``Context``.
    stepSize : bool
        Whether the two have one step size and one tolerance, as in a compound from
        :func:`compoundFromLangevin`. (:func:`createCpHMDIntegrator` takes one for each.)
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
    """The global variables that hold the friction (1/ps) and the thermal energy (kJ/mol) of a
    thermostatted propagator."""
    return {NCMC_FRICTION_VARIABLE: friction.value_in_unit(u.picosecond ** -1),
            'kT': (u.MOLAR_GAS_CONSTANT_R * temperature).value_in_unit(u.kilojoule_per_mole)}


def hasFreezeMask(integrator: Any) -> bool:
    """Whether an integrator has the per-atom variable that :func:`setFrozenAtoms` writes, as the propagator of
    :func:`createCpHMDIntegrator` has and one that a caller wrote may have."""
    return isinstance(integrator, CustomIntegrator) and any(
        integrator.getPerDofVariableName(i) == NCMC_MOBILE_VARIABLE for i in range(integrator.getNumPerDofVariables()))


def _program(integrator: CustomIntegrator) -> List[Tuple[Any, ...]]:
    """The steps of a program, each as its kind, its variable and its expression."""
    return [tuple(integrator.getComputationStep(i)) for i in range(integrator.getNumComputations())]


@lru_cache(maxsize=None)
def _plainProgram() -> List[Tuple[Any, ...]]:
    """The program of a propagator that carries no switch and no thermostat."""
    return _program(_createNCMCPropagator(1.0 * u.femtoseconds, 1e-6))


def isOwnPropagator(integrator: Any) -> bool:
    """
    Whether a switching propagator is one that this module wrote, and not a caller's with a freeze mask.

    One that carries a switch or a thermostat has the variables of that. The plain one has nothing but its
    program to be told by: whatever else moves the atoms is the caller's.
    """
    if not hasFreezeMask(integrator):
        return False
    names = {integrator.getGlobalVariableName(i) for i in range(integrator.getNumGlobalVariables())}
    return bool(names & {NCMC_WORK_VARIABLE, NCMC_FRICTION_VARIABLE}) or _program(integrator) == _plainProgram()


def _factorySettings(compoundIntegrator: Any) -> Optional[Dict[str, Any]]:
    """
    Return the arguments :func:`createCpHMDIntegrator` gave the two integrators of a compound it
    built, read back from them, or ``None`` for any other object.

    This is how a compound this module built is told from one a caller assembled: a
    ``LangevinMiddleIntegrator`` at :data:`MD_INTEGRATOR_INDEX` and, at
    :data:`NCMC_INTEGRATOR_INDEX`, a propagator that this module wrote (:func:`isOwnPropagator`).
    Only such a compound is rebuilt, and only to such a compound do the rules of
    :func:`compoundRandomSeed` and :func:`compoundForceGroups` apply; any other is the caller's and
    is left exactly as it is.
    """
    if not isinstance(compoundIntegrator, CompoundIntegrator):
        return None
    if compoundIntegrator.getNumIntegrators() != 2:
        return None
    md_integrator = compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX)
    ncmcIntegrator = compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    if not isinstance(md_integrator, LangevinMiddleIntegrator) or not isOwnPropagator(ncmcIntegrator):
        return None                              # not the pair createCpHMDIntegrator builds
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
    Whether a compound integrator is one that :func:`createCpHMDIntegrator` built, or
    :func:`rebuildWithNCMCSwitch` from one of those, and not one that a caller assembled.
    """
    return _factorySettings(compoundIntegrator) is not None


def isDerivedSeed(seed: int) -> bool:
    """
    Whether a random number seed is one that a simulation has derived from its own.

    An integrator, an Andersen thermostat and a barostat that no seed was set on get such a one. A copy of
    one that was in a run does not hand it on to the next simulation, which derives its own. So that they can
    be told from the seeds that a script sets, the derived ones all lie below -2**30.
    """
    return seed < -2**30


def compoundRandomSeed(compoundIntegrator: Any, system: Any = None) -> int:
    """
    Return the random number seed a compound integrator from :func:`createCpHMDIntegrator` runs
    with: the one seed its two integrators, and an ``AndersenThermostat`` of the System, share.

    What draws from the integrators' random stream cannot be seeded piece by piece. On the
    Reference platform all of it draws from one generator, which every piece seeds when the Context
    is created, so that the last one, the propagator, decides. On the CPU platform the Langevin
    integrator has a generator of its own and everything else shares that one. On the GPU platforms
    there is one generator per Context, and OpenMM refuses to create the Context when the
    integrators and an Andersen thermostat ask for different seeds, zero (OpenMM's default: a seed
    drawn afresh) counting as a seed like any other. A seed set on one piece alone therefore seeds
    nothing on the first platform and fails on the last, so the rebuilt compound takes one seed and
    :class:`~protonica.cphsimulation.CpHSimulation` puts it on every piece: a seed set on either
    integrator, or on the thermostat, seeds them all.

    A seed that another simulation derived (:func:`isDerivedSeed`) is not one that is set here.

    The rule is for the compound this module builds and rebuilds. A compound a caller assembled is
    not rebuilt, its seeds are OpenMM's to interpret, and it gives 0 here.

    Parameters
    ----------
    compoundIntegrator : openmm.CompoundIntegrator
        The compound integrator.
    system : openmm.System, optional
        The System it will run, for the seed of an ``AndersenThermostat`` in it.

    Returns
    -------
    int
        The seed, or 0 (a fresh seed for every Context) if none is set.

    Raises
    ------
    ValueError
        If two of the pieces carry different seeds (both set, and not the same).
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
            + "), and the integrators and an Andersen thermostat of one simulation run with one: the "
              "Reference platform seeds one generator for them all, and the GPU platforms refuse to "
              "create a Context from different seeds. Set the seed on one of them, or the same seed "
              "on each.")
    return next(iter(seeds.values()), 0)


def seedAndersenThermostats(system: Any, seed: int) -> None:
    """
    Give every ``AndersenThermostat`` of a System the integrators' random number seed.

    Needed on the GPU platforms, which refuse to create a Context whose thermostat and integrators
    ask for different seeds (see :func:`compoundRandomSeed`); on the others the integrators' seed
    decides the thermostat's collisions whatever the thermostat's own is.

    Parameters
    ----------
    system : openmm.System
        The System, before its Context is created.
    seed : int
        The seed from :func:`compoundRandomSeed`. With 0 (no seed set) nothing is changed.
    """
    if seed == 0:
        return
    for force in system.getForces():
        if isinstance(force, AndersenThermostat):
            force.setRandomNumberSeed(seed)


def seedBarostats(system: Any, seed: int) -> None:
    """
    Give every barostat of a System that has no random number seed of its own the integrators'.

    A barostat draws its box moves on the host, from a generator it seeds when the Context is
    created. On the Reference platform, and on the CPU platform under the compound integrator of
    this module, the integrators seed that generator again after it, so their seed decides the box
    moves whatever the barostat's is (see :func:`compoundRandomSeed`). Where nothing does, the
    barostat's seed decides them, and a barostat left at 0 draws a fresh one for every Context: a
    run that is seeded everywhere else would still not repeat. A seed the caller set on a barostat
    is kept, and one that another simulation derived (:func:`isDerivedSeed`) is not.

    Parameters
    ----------
    system : openmm.System
        The System, before its Context is created.
    seed : int
        The integrators' seed. With 0 (no seed set) nothing is changed.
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
    Return the force groups a compound integrator from :func:`createCpHMDIntegrator` integrates:
    those of its structural integrator, which its propagator integrates as well.

    The propagator's force groups are the forces a switch moves the atoms under, and the forces
    whose energy the on-device program counts as work. A switch has to do both under the forces the
    dynamics sample, or the acceptance criterion compares two different systems, so the rebuilt
    propagator takes the structural integrator's groups. A propagator set to other groups than the
    structural integrator's is refused; one left at OpenMM's default, every group, follows it.

    Parameters
    ----------
    compoundIntegrator : openmm.CompoundIntegrator
        The compound integrator.

    Returns
    -------
    int or None
        The groups as OpenMM's bit mask, or ``None`` for a compound this module did not build,
        which is not rebuilt and keeps whatever groups its integrators were given.

    Raises
    ------
    ValueError
        If the propagator was set to integrate other groups than the structural integrator.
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
            f"The structural integrator integrates the force groups {named(structural)} and the "
            f"switching propagator {named(propagator)}. A switch must move the atoms under, and "
            f"count the work of, the forces the dynamics sample: set the groups on the structural "
            f"integrator alone, or the same on both.")
    return structural


def armNCMCSwitch(ncmcIntegrator: Any,
                  edgeCoefficients: Mapping[str, Tuple[float, float]],
                  numSegments: int) -> None:
    """
    Prepare a propagator carrying the on-device program to run one switch.

    Writes each switching global's edge as the affine pair ``(start, delta)`` that the program's
    ``addComputeGlobal`` steps replay -- ``value(lam) = start + lam*delta`` -- then zeroes the work
    accumulator and the segment counter and sets the switch length. After this the switch is
    ``compoundIntegrator.step(numSegments)``, or ``numSegments * stepsPerSegment + 1`` calls for a
    stepped program (:meth:`OnDeviceSwitch.calls`); :meth:`protonica.ncmc.NCMCDriver._run_on_device`
    does exactly that.

    Parameters
    ----------
    ncmcIntegrator : openmm.CustomIntegrator
        The propagator at :data:`NCMC_INTEGRATOR_INDEX`, carrying the on-device program.
    edgeCoefficients : mapping of str to (float, float)
        ``{global parameter name: (start, delta)}`` for **every** global the program can drive, from
        :meth:`protonica.offsets.ProtonationLambdas.edge`. A site that is not switching this move
        gets ``(its current value, 0.0)`` so it stands still; leaving one out would let it keep the
        previous move's edge.
    numSegments : int
        Number of segments in the switch (the ``step()`` calls to come: :meth:`OnDeviceSwitch.calls`).

    Raises
    ------
    openmm.OpenMMException
        If a name in ``edgeCoefficients`` is not one the propagator was built to drive (which
        means the integrator was built from different titration sites than the switch is using).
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
    """Return the protocol work accumulated by the on-device switch, in kJ/mol (unitless float)."""
    return ncmcIntegrator.getGlobalVariableByName(NCMC_WORK_VARIABLE)


# ============================================================
# Freezing: selection resolution + per-DOF mask application
# ============================================================

#: What may be held fixed while a switch runs, the values of ``freeze``: every atom that is not
#: water, the titratable residues alone, or nothing (:func:`selectFrozenAtoms` resolves them).
FREEZE_SELECTIONS = ("solute", "titratable", None)


def selectFrozenAtoms(topology: Any, freeze: Optional[str],
                      titrationSites: Optional[Iterable[Any]] = None) -> Set[int]:
    """
    Resolve a freeze selection to the set of atom indices held fixed during the NCMC switch.

    Parameters
    ----------
    topology : openmm.app.Topology
        The system topology, used to tell solvent water from solute and to expand a
        titratable residue to its atoms.
    freeze : {"solute", "titratable", None}
        Which atoms to pin during each switch:

        * ``"solute"`` -- every non-water atom (the protein, any ligands, and ions), so
          only the solvent water responds to the charge change (the strict "only water
          relaxes" protocol).
        * ``"titratable"`` -- only the residues that host a titratable site; everything
          else, including bulk protein, ions, and water, relaxes. This is the *minimum*
          freeze that keeps a geometry-dependent proposal valid, since the neighbor graph
          depends only on the titrating hydrogens' positions being fixed.
        * ``None`` -- nothing is held fixed and the whole system relaxes around the changing
          charges. Legal only when no proposal reads the geometry, i.e. when the move set
          cannot produce a proton transfer (see Notes).
    titrationSites : list of TitrationSite, optional
        Required when ``freeze == "titratable"``: their ``residueIndex`` values select
        which residues to freeze. Ignored otherwise.

    Returns
    -------
    set of int
        Zero-based indices of the atoms to freeze; empty for ``freeze=None``.

    Raises
    ------
    ValueError
        If ``freeze`` is an unknown string, ``"titratable"`` is requested without
        ``titrationSites``, or a titration site references a residue index absent from
        ``topology``.

    Notes
    -----
    What freezing buys is *proposal* validity, not NCMC validity. The switch is a
    deterministic, volume-preserving, time-reversible map of phase space whichever atoms are
    pinned -- the mobile subsystem evolves under a Hamiltonian in which the frozen positions
    are fixed parameters, and the frozen coordinates get the identity map -- so the
    detailed-balance argument holds regardless of the selection. So does the Jarzynski
    identity, by conditioning on the frozen coordinates and averaging over their equilibrium
    distribution.

    What does depend on the selection is any proposal whose density reads the geometry.
    Protonica has exactly one: :class:`~protonica.moves.MoveSet` pairs sites for a proton
    transfer by the minimum distance between their titrating hydrogens, and that pairing
    probability cancels between the forward and reverse moves only if the graph is the same at
    both ends of the switch. Freezing the titratable residues guarantees that; ``freeze=None``
    does not, so it is legal only when no transfer can be proposed. That condition is enforced
    where the move set is known -- by :class:`~protonica.cphsimulation.CpHSimulation` at build
    time and by :meth:`~protonica.titration.TitrationManager.runNCMCStage` on every sweep --
    rather than here, since this function sees only the topology.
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
            raise ValueError("freeze='titratable' requires titrationSites to identify them.")
        residues_by_index = {residue.index: residue for residue in topology.residues()}
        frozen = set()
        for site in titrationSites:
            if site.residueIndex not in residues_by_index:
                raise ValueError(
                    f"Titration site references residue index {site.residueIndex}, which is not in "
                    f"the topology ({len(residues_by_index)} residues); the titration sites and the "
                    f"topology passed to selectFrozenAtoms must come from the same system."
                )
            residue = residues_by_index[site.residueIndex]
            frozen.update(atom.index for atom in residue.atoms())
        return frozen

    raise ValueError(
        f"Unknown freeze selection {freeze!r}; expected 'solute', 'titratable', or None."
    )


def setFrozenAtoms(
        ncmcIntegrator: CustomIntegrator,
        frozenIndices: Iterable[int],
        numParticles: int,
) -> None:
    """
    Write the per-DOF freeze mask onto an NCMC propagator from :func:`createCpHMDIntegrator`.

    Parameters
    ----------
    ncmcIntegrator : openmm.CustomIntegrator
        The switching propagator, e.g.
        ``compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)``. It must expose the
        ``mobile`` per-DOF variable. What is written before the integrator has a Context is what
        ``Context.reinitialize()`` goes back to.
    frozenIndices : iterable of int
        Atom indices to pin (``mobile = 0``); every other atom relaxes (``mobile = 1``).
    numParticles : int
        Total particle count in the system (the mask has one entry per particle).
    """
    frozen = set(frozenIndices)
    mobile = [
        Vec3(0.0, 0.0, 0.0) if i in frozen else Vec3(1.0, 1.0, 1.0)
        for i in range(numParticles)
    ]
    ncmcIntegrator.setPerDofVariableByName(NCMC_MOBILE_VARIABLE, mobile)

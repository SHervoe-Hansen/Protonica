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

from typing import Any, Dict, FrozenSet, Iterable, Mapping, NamedTuple, Optional, Sequence, Set, Tuple
from openmm import unit as u
from openmm import (AndersenThermostat, CompoundIntegrator, LangevinMiddleIntegrator, CustomIntegrator,
                    Vec3)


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

#: Integrator global variable recording the ``steps_per_segment`` the program was unrolled for.
NCMC_STEPS_PER_SEGMENT_VARIABLE = "ncmc_steps_per_segment"

#: Integrator global variable holding the friction (1/ps) of a thermostatted propagator; present only
#: on one built with ``propagator_friction`` (the hybrid engine's post-acceptance relaxation).
NCMC_FRICTION_VARIABLE = "ncmc_friction"

#: Integrator global variable counting the propagation steps a STEPPED program has begun (one per
#: ``step()`` call; see ``stepped`` in :func:`_createNCMCPropagator`). Its presence marks such a program.
NCMC_SUBSTEP_VARIABLE = "ncmc_substep"

#: Integrator global variable holding the number of propagation steps in a stepped program's switch,
#: ``n_segments * steps_per_segment``, written by :func:`armNCMCSwitch`.
NCMC_SUBSTEPS_VARIABLE = "ncmc_nsub"

#: Per-DOF variable carrying the switching propagator's freeze mask, and this module's signature
#: on a propagator: 1.0 for a degree of freedom that relaxes during a switch, 0.0 for a frozen one.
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


def splitPropagation(steps_per_segment: int, segment_order: str) -> Tuple[int, int]:
    """
    Resolve a segment order into the propagation steps before and after the perturbation.

    Parameters
    ----------
    steps_per_segment : int
        MD steps in the segment, ``>= 0``.
    segment_order : str
        One of :data:`SEGMENT_ORDERS`.

    Returns
    -------
    tuple of (int, int)
        ``(steps before the perturbation, steps after it)``; the two sum to ``steps_per_segment``.

    Raises
    ------
    ValueError
        For an unknown order, a negative step count, or an odd step count under
        :data:`SEGMENT_ORDER_SYMMETRIC`: a segment is a palindrome only if the propagation on the
        two sides of its perturbation is the same length, so an odd count cannot be made
        time-symmetric. Choose an even count, or :data:`SEGMENT_ORDER_PERTURB_FIRST` to keep the
        original order.
    """
    if segment_order not in SEGMENT_ORDERS:
        raise ValueError(f"segment_order must be one of {SEGMENT_ORDERS}, got {segment_order!r}.")
    steps_per_segment = int(steps_per_segment)
    if steps_per_segment < 0:
        raise ValueError(f"steps_per_segment must be >= 0 (got {steps_per_segment}).")
    if segment_order == SEGMENT_ORDER_PERTURB_FIRST:
        return 0, steps_per_segment
    if steps_per_segment % 2:
        raise ValueError(
            f"steps_per_segment={steps_per_segment} is odd, and the time-symmetric segment order "
            f"({SEGMENT_ORDER_SYMMETRIC!r}) needs the same number of propagation steps on both sides "
            f"of the perturbation. Use an even number of steps per segment, or "
            f"segment_order={SEGMENT_ORDER_PERTURB_FIRST!r} for the original perturb-then-propagate "
            f"segment (whose reverse move retraces the forward switch only up to one propagation block)."
        )
    half = steps_per_segment // 2
    return half, half


def _startVariable(global_name: str) -> str:
    """Integrator variable holding a switching global's value at ``lambda = 0``."""
    return f"{global_name}_start"


def _deltaVariable(global_name: str) -> str:
    """Integrator variable holding a switching global's ``lambda = 1`` value minus its start."""
    return f"{global_name}_delta"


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
        langevin_temperature: u.Quantity = 298.15 * u.kelvin,
        langevin_friction_coefficient: u.Quantity = 1.0 / u.picoseconds,
        langevin_stepsize: u.Quantity = 2.0 * u.femtoseconds,
        langevin_constraint_tolerance: float = 1e-5,
        vv_stepsize: u.Quantity = 2.0 * u.femtoseconds,
        vv_constraint_tolerance: float = 1e-5,
        titration_sites: Optional[Sequence[Any]] = None,
        steps_per_segment: Optional[int] = None,
        propagator_friction: Optional[u.Quantity] = None,
        segment_order: str = SEGMENT_ORDER_SYMMETRIC,
        virtual_sites: bool = False,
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
    langevin_temperature : openmm.unit.Quantity, optional
        Target temperature of the Langevin thermostat. Default is 298.15 K.
    langevin_friction_coefficient : openmm.unit.Quantity, optional
        Friction coefficient :math:`γ` for the Langevin integrator. Default is 1/ps.
    langevin_stepsize : openmm.unit.Quantity, optional
        Time step for the Langevin integrator. Default is 2 fs.
    langevin_constraint_tolerance : float, optional
        Constraint tolerance applied to the Langevin integrator. Default is 1e-5.
    vv_stepsize : openmm.unit.Quantity, optional
        Time step for the NCMC velocity-Verlet integrator. Default is 2 fs.
    vv_constraint_tolerance : float, optional
        Constraint tolerance applied to the NCMC velocity-Verlet integrator. Default is 1e-5.
    titration_sites : sequence of TitrationSite, optional
        The titratable residues the switch will drive, used only to derive the names of the global
        parameters :class:`~protonica.offsets.ProtonationLambdas` will register for them. Supplied
        by :class:`~protonica.cphsimulation.CpHSimulation` through :func:`rebuildWithNCMCSwitch`,
        which is where the sites and the protocol are both known; there is no need to pass it here.
    steps_per_segment : int, optional
        The ``PropagationKernel.steps_per_segment`` the switch will use. The propagation is written
        out this many times in the integrator's program, so the value is baked in and the
        propagator can only be used with a matching :class:`~protonica.ncmc.NCMCDriver`. Supplied
        together with ``titration_sites``, and for the same reason.
    virtual_sites : bool, default=False
        Write the switching program one propagation step per ``step()`` call, as a System with
        virtual sites needs on a platform that places them only at the end of a call
        (:func:`steppedSwitchNeeded`; ``stepped`` in :func:`_createNCMCPropagator`).
    propagator_friction : openmm.unit.Quantity, optional
        Make the propagator a Langevin one (the LFMiddle discretization of index 0, at
        ``langevin_temperature``) with this friction, acting on the mobile degrees of freedom only.
        ``None`` (the default) keeps the velocity-Verlet propagator an NCMC switch needs. Only the
        hybrid engine's post-acceptance solvent relaxation asks for it, as Amber relaxes under its
        thermostat; :class:`~protonica.cphsimulation.CpHSimulation` supplies it through
        :func:`rebuildWithNCMCSwitch`.
    segment_order : str, optional
        Where in a segment the perturbation sits: :data:`SEGMENT_ORDER_SYMMETRIC` (the default)
        propagates half the steps, perturbs, and propagates the other half, which makes the switch
        exactly time-reversible; :data:`SEGMENT_ORDER_PERTURB_FIRST` perturbs first and then
        propagates the whole segment. The symmetric order needs an even ``steps_per_segment``.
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
    :func:`protonica.ncmc.suspend_barostats` and
    :func:`protonica.ncmc.suspend_thermostats`, keeps them out of every switch.

    Raises
    ------
    ValueError
        If only one of ``titration_sites`` / ``steps_per_segment`` is given (the on-device switch
        needs both), if ``steps_per_segment`` is negative, if ``segment_order`` is unknown, or if
        it is :data:`SEGMENT_ORDER_SYMMETRIC` with an odd ``steps_per_segment`` (see
        :func:`splitPropagation`).

    Examples
    --------
    >>> integrator = createCpHMDIntegrator()
    >>> integrator.setCurrentIntegrator(0)   # structural-sampling MD
    >>> integrator.setCurrentIntegrator(1)   # NCMC switching propagation

    Hand it to :class:`~protonica.cphsimulation.CpHSimulation`, which rebuilds the propagator for
    the protocol it is given so that the switch runs on the device.
    """
    if (titration_sites is None) != (steps_per_segment is None):
        raise ValueError(
            "createCpHMDIntegrator needs both titration_sites and steps_per_segment to build the "
            "on-device switching propagator, or neither for the plain one; got "
            f"titration_sites={'a sequence' if titration_sites is not None else None} and "
            f"steps_per_segment={steps_per_segment!r}. The propagation is unrolled "
            "steps_per_segment times inside the integrator, so the protocol has to be known here."
        )
    if steps_per_segment is not None and steps_per_segment < 0:
        raise ValueError(f"steps_per_segment must be >= 0 (got {steps_per_segment}).")
    if segment_order not in SEGMENT_ORDERS:
        raise ValueError(f"segment_order must be one of {SEGMENT_ORDERS}, got {segment_order!r}.")
    if steps_per_segment is not None:
        splitPropagation(steps_per_segment, segment_order)      # rejects an odd symmetric segment

    # ============================================================
    # Langevin dynamics with LFMiddle discretization (index 0 -- structural MD)
    # ============================================================
    md_integrator = LangevinMiddleIntegrator(langevin_temperature, langevin_friction_coefficient, langevin_stepsize)
    md_integrator.setConstraintTolerance(langevin_constraint_tolerance)

    # ============================================================
    # NCMC switching propagator (freeze-capable Velocity Verlet + RATTLE)
    # ============================================================
    switching_globals: Sequence[str] = ()
    if titration_sites is not None:
        # Imported here rather than at module scope: offsets imports titration_data, which has no
        # need of this module, and a top-level import would tie the integrator to the offset
        # machinery for every caller including those building the plain propagator.
        from .offsets import ProtonationLambdas
        switching_globals = ProtonationLambdas(titration_sites).names()

    ncmc_integrator = _createNCMCPropagator(vv_stepsize, vv_constraint_tolerance,
                                            switching_globals=switching_globals,
                                            steps_per_segment=steps_per_segment,
                                            friction=propagator_friction,
                                            temperature=langevin_temperature,
                                            segment_order=segment_order,
                                            stepped=virtual_sites)

    cphmd_compound = CompoundIntegrator()
    # addIntegrator appends, so the call order is what fixes the two indices.
    cphmd_compound.addIntegrator(md_integrator)    # index MD_INTEGRATOR_INDEX (0)
    cphmd_compound.addIntegrator(ncmc_integrator)  # index NCMC_INTEGRATOR_INDEX (1)
    return cphmd_compound


def _createNCMCPropagator(
        stepsize: u.Quantity,
        constraint_tolerance: float,
        switching_globals: Sequence[str] = (),
        steps_per_segment: Optional[int] = None,
        friction: Optional[u.Quantity] = None,
        temperature: Optional[u.Quantity] = None,
        segment_order: str = SEGMENT_ORDER_SYMMETRIC,
        stepped: bool = False,
) -> CustomIntegrator:
    """
    Build the NCMC switching propagator: Velocity Verlet + RATTLE with a per-DOF freeze mask.

    A per-DOF variable ``mobile`` (default 1.0 for every DOF) multiplies both the velocity
    kicks and the position drift, so setting a particle's ``mobile`` to 0 pins it: it neither
    drifts nor accumulates velocity from the forces, while its charges may still be perturbed
    by the NCMC protocol. With the mask left at its default the integrator is a plain VV+RATTLE
    kernel, identical to the unmasked propagator. Set the mask with :func:`setFrozenAtoms`.

    Given ``switching_globals`` and ``steps_per_segment``, the program additionally carries a whole
    NCMC segment, so one ``step()`` is one segment and :class:`~protonica.ncmc.NCMCDriver` runs a
    switch with a single call. With the default :data:`SEGMENT_ORDER_SYMMETRIC`::

        <velocity Verlet + RATTLE>  x steps_per_segment/2
        ncmc_work   = ncmc_work - energy          # U(lambda_k, x_k)
        ncmc_index  = ncmc_index + 1
        ncmc_lambda = ncmc_index/ncmc_nseg        # exactly 1.0 on the last segment
        <g = g_start + ncmc_lambda*g_delta>       # one step per switching global
        ncmc_work   = ncmc_work + energy          # U(lambda_k+1, x_k)
        <velocity Verlet + RATTLE>  x steps_per_segment/2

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
    steps_per_segment : int, optional
        Number of propagation steps per segment, written out that many times in the program.
    friction, temperature : openmm.unit.Quantity, optional
        Given a friction, each propagation step is a Langevin step instead -- the LFMiddle
        discretization OpenMM's ``LangevinMiddleIntegrator`` uses, at ``temperature`` -- with the
        kicks, drifts and the Ornstein-Uhlenbeck velocity update all masked by ``mobile``, so frozen
        atoms stay put and keep their velocities. For the hybrid engine's post-acceptance relaxation
        only, whose work is discarded; an NCMC switch keeps the deterministic velocity Verlet.
    segment_order : str, optional
        :data:`SEGMENT_ORDER_SYMMETRIC` (default) or :data:`SEGMENT_ORDER_PERTURB_FIRST`; see
        :func:`splitPropagation`, which also rejects an odd ``steps_per_segment`` under the
        symmetric order.
    stepped : bool, default=False
        Write the on-device program one propagation step per ``step()`` call instead of one segment
        per call -- what a System with virtual sites (a four-site water such as OPC or TIP4P-Ew)
        needs; see "Virtual sites" below. Ignored without ``steps_per_segment`` or when it is 0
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
    boundaries, so a switch of ``n_segments`` segments is ``n_segments * steps_per_segment + 1``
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
    protocol undoes. Do not add the step. :func:`protonica.ncmc.suspend_barostats` and
    :func:`protonica.ncmc.suspend_thermostats` enforce the same invariants from the driver side,
    for propagators this module did not build.
    """
    integrator = CustomIntegrator(stepsize)
    integrator.setConstraintTolerance(constraint_tolerance)

    # Per-DOF freeze mask: 1 = relaxes during the switch, 0 = frozen. Default all-mobile.
    integrator.addPerDofVariable(NCMC_MOBILE_VARIABLE, 1.0)
    # Scratch: the unconstrained drifted positions, for the SHAKE velocity correction below.
    integrator.addPerDofVariable('x1', 0.0)

    # steps_per_segment alone decides, so a system whose sites happen to own no globals (every site
    # single-state, which only arises in degenerate test systems) still gets the program it asked
    # for rather than silently falling back to the plain propagator. createCpHMDIntegrator has
    # already rejected one argument without the other.
    on_device = steps_per_segment is not None
    langevin = friction is not None
    if langevin:
        if temperature is None:
            raise ValueError("A thermostatted propagator needs a temperature.")
        integrator.addGlobalVariable(NCMC_FRICTION_VARIABLE,
                                     friction.value_in_unit(u.picosecond ** -1))
        integrator.addGlobalVariable(
            'kT', (u.MOLAR_GAS_CONSTANT_R * temperature).value_in_unit(u.kilojoule_per_mole))
        integrator.addGlobalVariable('a', 0.0)
        integrator.addGlobalVariable('b', 0.0)
    if on_device:
        before, after = splitPropagation(steps_per_segment, segment_order)
        integrator.addGlobalVariable(NCMC_WORK_VARIABLE, 0.0)
        integrator.addGlobalVariable(NCMC_INDEX_VARIABLE, 0.0)
        integrator.addGlobalVariable(NCMC_SEGMENTS_VARIABLE, 1.0)
        integrator.addGlobalVariable(NCMC_LAMBDA_VARIABLE, 0.0)
        integrator.addGlobalVariable(NCMC_STEPS_PER_SEGMENT_VARIABLE, float(steps_per_segment))
        integrator.addGlobalVariable(NCMC_SYMMETRIC_VARIABLE,
                                     1.0 if segment_order == SEGMENT_ORDER_SYMMETRIC else 0.0)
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

    if on_device and stepped and steps_per_segment > 0:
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
        # k*steps_per_segment + before propagation steps, as in the unrolled program.
        integrator.addComputeGlobal(
            'ncmc_due',
            f'delta({NCMC_SUBSTEP_VARIABLE} - {NCMC_INDEX_VARIABLE}*{int(steps_per_segment)} - {int(before)})'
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

    #: The ``steps_per_segment`` the program was unrolled for.
    steps_per_segment: int
    #: The global parameters the program can drive.
    driveable: FrozenSet[str]
    #: The segment order the program was built with, one of :data:`SEGMENT_ORDERS`.
    segment_order: str
    #: Whether the program takes one propagation step per ``step()`` call (``stepped`` in
    #: :func:`_createNCMCPropagator`, for Systems with virtual sites) rather than one segment.
    stepped: bool = False

    def calls(self, n_segments: int) -> int:
        """The ``step()`` calls a switch of ``n_segments`` segments takes: one per segment, or, for a
        stepped program, one per propagation step and one to close the last."""
        return n_segments * self.steps_per_segment + 1 if self.stepped else n_segments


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
        ncmc_integrator: Any) -> Optional[OnDeviceSwitch]:
    """
    Describe the on-device switching program a propagator carries, if it carries one.

    :class:`~protonica.ncmc.NCMCDriver` calls this to decide whether it can run a switch with a
    single ``step()`` or has to drive it segment by segment from Python.

    Parameters
    ----------
    ncmc_integrator : openmm.Integrator
        The propagator at :data:`NCMC_INTEGRATOR_INDEX`. Anything that is not a
        ``CustomIntegrator`` carrying the program (a stock OpenMM integrator, a caller's own
        propagator, or the plain one :func:`createCpHMDIntegrator` returns before
        :class:`~protonica.cphsimulation.CpHSimulation` rebuilds it) gives ``None``.

    Returns
    -------
    OnDeviceSwitch or None
        The ``steps_per_segment`` the program was unrolled for, the global parameters it can
        drive, and its segment order; ``None`` if the propagator carries no such program.
    """
    try:
        names = {ncmc_integrator.getGlobalVariableName(i)
                 for i in range(ncmc_integrator.getNumGlobalVariables())}
    except AttributeError:                       # not a CustomIntegrator
        return None
    if NCMC_WORK_VARIABLE not in names:
        return None
    steps_per_segment = int(round(
        ncmc_integrator.getGlobalVariableByName(NCMC_STEPS_PER_SEGMENT_VARIABLE)))
    suffix = _startVariable("")
    driveable = frozenset(name[:-len(suffix)] for name in names if name.endswith(suffix))
    # A program without the marker predates the symmetric segment and is perturb-first.
    symmetric = (NCMC_SYMMETRIC_VARIABLE in names
                 and ncmc_integrator.getGlobalVariableByName(NCMC_SYMMETRIC_VARIABLE) > 0.5)
    return OnDeviceSwitch(steps_per_segment, driveable,
                          SEGMENT_ORDER_SYMMETRIC if symmetric else SEGMENT_ORDER_PERTURB_FIRST,
                          NCMC_SUBSTEP_VARIABLE in names)


def rebuildWithNCMCSwitch(compound_integrator: Any,
                          titration_sites: Sequence[Any],
                          steps_per_segment: int,
                          thermostat: bool = False,
                          segment_order: str = SEGMENT_ORDER_SYMMETRIC,
                          virtual_sites: bool = False,
                          system: Any = None) -> Optional[CompoundIntegrator]:
    """
    Rebuild a compound integrator so that its propagator carries the on-device switching program.

    The program is unrolled for one ``steps_per_segment`` and carries one compute step per
    switching global, so it can only be built once the titration sites and the protocol are known.
    That is when :class:`~protonica.cphsimulation.CpHSimulation` is constructed rather than when the
    caller builds the integrator, so CpHSimulation calls this before the ``Context`` exists and
    every switch runs on the device without the caller having to ask for it.

    Only a compound integrator built by :func:`createCpHMDIntegrator` is rebuilt, recognized by its
    ``LangevinMiddleIntegrator`` and the freeze mask its propagator carries. What a caller can set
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
    compound_integrator : openmm.CompoundIntegrator
        The compound integrator to rebuild, normally the one from :func:`createCpHMDIntegrator`.
        It must not yet be bound to a ``Context``.
    titration_sites : sequence of TitrationSite
        The sites whose global parameters the switch drives, used to derive the names
        :class:`~protonica.offsets.ProtonationLambdas` registers for them.
    steps_per_segment : int
        The driver's ``PropagationKernel.steps_per_segment``, written into the program.
    thermostat : bool, default=False
        Give the propagator the structural-MD integrator's Langevin thermostat (its temperature and
        friction), for the hybrid engine's post-acceptance relaxation. See
        :func:`createCpHMDIntegrator` (``propagator_friction``).
    segment_order : str, optional
        The driver's ``PropagationKernel.segment_order``, written into the program. See
        :func:`createCpHMDIntegrator`.
    virtual_sites : bool, default=False
        Write the program one propagation step per call, as a System with virtual sites needs on a
        platform that places them late (:func:`steppedSwitchNeeded`; ``stepped`` in
        :func:`_createNCMCPropagator`).
    system : openmm.System, optional
        The System the integrator will run. An ``AndersenThermostat`` in it shares the integrators'
        random number seed (:func:`compoundRandomSeed`).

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
    settings = _factorySettings(compound_integrator)
    if settings is None:
        return None
    if thermostat:
        settings["propagator_friction"] = settings["langevin_friction_coefficient"]
    seed = compoundRandomSeed(compound_integrator, system)
    groups = compoundForceGroups(compound_integrator)
    rebuilt = createCpHMDIntegrator(titration_sites=titration_sites,
                                    steps_per_segment=steps_per_segment,
                                    segment_order=segment_order, virtual_sites=virtual_sites, **settings)
    # What a caller can set on the two integrators and the factory has no argument for. Leaving
    # any of it behind would silently drop a request: a seed that was set, or force groups, which
    # change the dynamics.
    structural = rebuilt.getIntegrator(MD_INTEGRATOR_INDEX)
    propagator = rebuilt.getIntegrator(NCMC_INTEGRATOR_INDEX)
    structural.setIntegrationForceGroups(groups)
    propagator.setIntegrationForceGroups(groups)
    propagator.setKineticEnergyExpression(
        compound_integrator.getIntegrator(NCMC_INTEGRATOR_INDEX).getKineticEnergyExpression())
    structural.setRandomNumberSeed(seed)
    propagator.setRandomNumberSeed(seed)
    return rebuilt


def _factorySettings(compound_integrator: Any) -> Optional[Dict[str, Any]]:
    """
    Return the arguments :func:`createCpHMDIntegrator` gave the two integrators of a compound it
    built, read back from them, or ``None`` for any other object.

    This is how a compound this module built is told from one a caller assembled: a
    ``LangevinMiddleIntegrator`` at :data:`MD_INTEGRATOR_INDEX` and, at
    :data:`NCMC_INTEGRATOR_INDEX`, a propagator carrying the freeze mask, which is this module's
    signature. Only such a compound is rebuilt, and only to such a compound do the rules of
    :func:`compoundRandomSeed` and :func:`compoundForceGroups` apply; any other is the caller's and
    is left exactly as it is.
    """
    if not isinstance(compound_integrator, CompoundIntegrator):
        return None
    if compound_integrator.getNumIntegrators() != 2:
        return None
    md_integrator = compound_integrator.getIntegrator(MD_INTEGRATOR_INDEX)
    ncmc_integrator = compound_integrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    if not isinstance(md_integrator, LangevinMiddleIntegrator):
        return None                              # not the structural integrator this module builds
    try:
        if not any(ncmc_integrator.getPerDofVariableName(i) == NCMC_MOBILE_VARIABLE
                   for i in range(ncmc_integrator.getNumPerDofVariables())):
            return None
        return dict(
            langevin_temperature=md_integrator.getTemperature(),
            langevin_friction_coefficient=md_integrator.getFriction(),
            langevin_stepsize=md_integrator.getStepSize(),
            langevin_constraint_tolerance=md_integrator.getConstraintTolerance(),
            vv_stepsize=ncmc_integrator.getStepSize(),
            vv_constraint_tolerance=ncmc_integrator.getConstraintTolerance(),
        )
    except AttributeError:                       # not the pair createCpHMDIntegrator builds
        return None


def compoundRandomSeed(compound_integrator: Any, system: Any = None) -> int:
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

    The rule is for the compound this module builds and rebuilds. A compound a caller assembled is
    not rebuilt, its seeds are OpenMM's to interpret, and it gives 0 here.

    Parameters
    ----------
    compound_integrator : openmm.CompoundIntegrator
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
    if _factorySettings(compound_integrator) is None:
        return 0
    seeds = {}
    for index in range(compound_integrator.getNumIntegrators()):
        seed = compound_integrator.getIntegrator(index).getRandomNumberSeed()
        if seed != 0:
            seeds[f"integrator {index}"] = seed
    for index, force in enumerate(system.getForces() if system is not None else ()):
        if isinstance(force, AndersenThermostat) and force.getRandomNumberSeed() != 0:
            seeds[f"the Andersen thermostat (force {index})"] = force.getRandomNumberSeed()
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


def compoundForceGroups(compound_integrator: Any) -> Optional[int]:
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
    compound_integrator : openmm.CompoundIntegrator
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
    if _factorySettings(compound_integrator) is None:
        return None
    structural = compound_integrator.getIntegrator(MD_INTEGRATOR_INDEX).getIntegrationForceGroups()
    propagator = compound_integrator.getIntegrator(NCMC_INTEGRATOR_INDEX).getIntegrationForceGroups()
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


def armNCMCSwitch(ncmc_integrator: Any,
                  edge_coefficients: Mapping[str, Tuple[float, float]],
                  n_segments: int) -> None:
    """
    Prepare a propagator carrying the on-device program to run one switch.

    Writes each switching global's edge as the affine pair ``(start, delta)`` that the program's
    ``addComputeGlobal`` steps replay -- ``value(lam) = start + lam*delta`` -- then zeroes the work
    accumulator and the segment counter and sets the switch length. After this the switch is
    ``compound_integrator.step(n_segments)``, or ``n_segments * steps_per_segment + 1`` calls for a
    stepped program (:meth:`OnDeviceSwitch.calls`); :meth:`protonica.ncmc.NCMCDriver._run_on_device`
    does exactly that.

    Parameters
    ----------
    ncmc_integrator : openmm.CustomIntegrator
        The propagator at :data:`NCMC_INTEGRATOR_INDEX`, carrying the on-device program.
    edge_coefficients : mapping of str to (float, float)
        ``{global parameter name: (start, delta)}`` for **every** global the program can drive, from
        :meth:`protonica.offsets.ProtonationLambdas.edge`. A site that is not switching this move
        gets ``(its current value, 0.0)`` so it stands still; leaving one out would let it keep the
        previous move's edge.
    n_segments : int
        Number of segments in the switch (the ``step()`` calls to come: :meth:`OnDeviceSwitch.calls`).

    Raises
    ------
    openmm.OpenMMException
        If a name in ``edge_coefficients`` is not one the propagator was built to drive (which
        means the integrator was built from different titration sites than the switch is using).
    """
    for name, (start, delta) in edge_coefficients.items():
        ncmc_integrator.setGlobalVariableByName(_startVariable(name), float(start))
        ncmc_integrator.setGlobalVariableByName(_deltaVariable(name), float(delta))
    ncmc_integrator.setGlobalVariableByName(NCMC_WORK_VARIABLE, 0.0)
    ncmc_integrator.setGlobalVariableByName(NCMC_INDEX_VARIABLE, 0.0)
    ncmc_integrator.setGlobalVariableByName(NCMC_LAMBDA_VARIABLE, 0.0)
    ncmc_integrator.setGlobalVariableByName(NCMC_SEGMENTS_VARIABLE, float(n_segments))
    switch = ncmcOnDeviceSwitch(ncmc_integrator)
    if switch is not None and switch.stepped:
        ncmc_integrator.setGlobalVariableByName(NCMC_SUBSTEP_VARIABLE, 0.0)
        ncmc_integrator.setGlobalVariableByName(NCMC_SUBSTEPS_VARIABLE,
                                                float(n_segments * switch.steps_per_segment))


def readNCMCWork(ncmc_integrator: Any) -> float:
    """Return the protocol work accumulated by the on-device switch, in kJ/mol (unitless float)."""
    return ncmc_integrator.getGlobalVariableByName(NCMC_WORK_VARIABLE)


# ============================================================
# Freezing: selection resolution + per-DOF mask application
# ============================================================

def selectFrozenAtoms(topology: Any, freeze: Optional[str],
                      titration_sites: Optional[Iterable[Any]] = None) -> Set[int]:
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
    titration_sites : list of TitrationSite, optional
        Required when ``freeze == "titratable"``: their ``residue_index`` values select
        which residues to freeze. Ignored otherwise.

    Returns
    -------
    set of int
        Zero-based indices of the atoms to freeze; empty for ``freeze=None``.

    Raises
    ------
    ValueError
        If ``freeze`` is an unknown string, ``"titratable"`` is requested without
        ``titration_sites``, or a titration site references a residue index absent from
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
    Protonica has exactly one: :class:`~protonica.moves.Scheduler` pairs sites for a proton
    transfer by the minimum distance between their titrating hydrogens, and that pairing
    probability cancels between the forward and reverse moves only if the graph is the same at
    both ends of the switch. Freezing the titratable residues guarantees that; ``freeze=None``
    does not, so it is legal only when no transfer can be proposed. That condition is enforced
    where the move set is known -- by :class:`~protonica.cphsimulation.CpHSimulation` at build
    time and by :meth:`~protonica.titration.TitrationManager.run_ncmc_stage` on every sweep --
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
        if titration_sites is None:
            raise ValueError("freeze='titratable' requires titration_sites to identify them.")
        residues_by_index = {residue.index: residue for residue in topology.residues()}
        frozen = set()
        for site in titration_sites:
            if site.residue_index not in residues_by_index:
                raise ValueError(
                    f"Titration site references residue index {site.residue_index}, which is not in "
                    f"the topology ({len(residues_by_index)} residues); the titration sites and the "
                    f"topology passed to selectFrozenAtoms must come from the same system."
                )
            residue = residues_by_index[site.residue_index]
            frozen.update(atom.index for atom in residue.atoms())
        return frozen

    raise ValueError(
        f"Unknown freeze selection {freeze!r}; expected 'solute', 'titratable', or None."
    )


def setFrozenAtoms(
        ncmc_integrator: CustomIntegrator,
        frozen_indices: Iterable[int],
        num_particles: int,
) -> None:
    """
    Write the per-DOF freeze mask onto an NCMC propagator from :func:`createCpHMDIntegrator`.

    Parameters
    ----------
    ncmc_integrator : openmm.CustomIntegrator
        The switching propagator, e.g.
        ``compound_integrator.getIntegrator(NCMC_INTEGRATOR_INDEX)``. It must expose the
        ``mobile`` per-DOF variable and its Context must already exist.
    frozen_indices : iterable of int
        Atom indices to pin (``mobile = 0``); every other atom relaxes (``mobile = 1``).
    num_particles : int
        Total particle count in the system (the mask has one entry per particle).
    """
    frozen = set(frozen_indices)
    mobile = [
        Vec3(0.0, 0.0, 0.0) if i in frozen else Vec3(1.0, 1.0, 1.0)
        for i in range(num_particles)
    ]
    ncmc_integrator.setPerDofVariableByName(NCMC_MOBILE_VARIABLE, mobile)

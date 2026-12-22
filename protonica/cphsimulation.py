"""
cphsimulation.py: Provides the CpHSimulation class to run constant-pH molecular
dynamics (CpHMD) simulations in OpenMM.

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

import dataclasses
import math
import struct
import operator
import random
import secrets
import warnings
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np
from openmm.app import Simulation
import openmm as mm
from openmm import unit as u
from .titration_data import TitrationData
from .protonation import ProtonationController
from .titration import TitrationManager
from .moves import MoveSet
from .ncmc import NCMCDriver, NCMCEngine, PropagationKernel, _NOT_GIVEN
from .prescreen import InherentPKaPrescreen
from .stateterms import attachStateDependentTerms
from .titration_data import (SHIPPED_FORCE_FIELD, SHIPPED_REFERENCE_LABEL, foreignStateSources,
                             hasStateDependentTerms)
from .titration import referenceEnergyForceField, referenceEnergyPath
from .integrator import (selectFrozenAtoms, setFrozenAtoms, rebuildWithNCMCSwitch, steppedSwitchNeeded,
                         compoundRandomSeed, compoundForceGroups, seedAndersenThermostats,
                         seedBarostats,
                         compoundFromLangevin,
                         MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX,
                         NCMC_MOBILE_VARIABLE)
from .protonationbuilder import bindNonbondedExceptions
from .io import SWEEP_LOG_FORMAT, CpHMDLogWriter
from .offsets import GLOBAL_PREFIX, SITES_PARAMETER, ProtonationLambdas
from ._quantities import inUnit
from .hybrid import HybridGBEngine

# What a protonation global is set to before a checkpoint of unknown layout is loaded, so that one
# the checkpoint did not carry is told from one it did (see CpHSimulation.loadCheckpoint). No state
# and no lambda window puts a global there.
_NOT_IN_CHECKPOINT = -1.0e30

# How an OpenMM checkpoint begins (ContextImpl::createCheckpoint, unchanged from 8.2 to 8.5): these
# bytes, the platform's name, the number of particles, then every global parameter by name.
_CHECKPOINT_MAGIC = b"OpenMM Binary Checkpoint\n\x00"


def _checkpointParameters(data: bytes) -> Optional[Dict[str, float]]:
    """
    Return the global parameters a checkpoint holds, read from its head without loading it.

    ``None`` if the bytes are not laid out as OpenMM writes a checkpoint's head (a later version may
    change it; the caller then has to load the checkpoint to see what it holds). Reading the head
    first is what lets a checkpoint written for other titration sites be refused untouched: loading
    one adds the parameters this Context does not have to it for good.
    """
    def integer(offset):
        return struct.unpack_from("=i", data, offset)[0], offset + 4

    def text(offset):
        length, offset = integer(offset)
        if length < 0 or offset + length > len(data):
            raise ValueError("a string runs past the end")
        return data[offset:offset + length].decode("utf-8"), offset + length

    if not data.startswith(_CHECKPOINT_MAGIC):
        return None
    try:
        _platform, offset = text(len(_CHECKPOINT_MAGIC))
        _particles, offset = integer(offset)
        count, offset = integer(offset)
        if count < 0:
            return None
        parameters: Dict[str, float] = {}
        for _ in range(count):
            name, offset = text(offset)
            parameters[name] = struct.unpack_from("=d", data, offset)[0]
            offset += 8
        return parameters
    except (struct.error, ValueError, UnicodeDecodeError):
        return None


def _resolve_ncmc_driver(ncmcDriver, perturbationSteps, propagationSteps):
    """Resolve the NCMC switching protocol from a full driver or the scalar step-count shortcuts.

    Returns an :class:`~protonica.ncmc.NCMCDriver`, or ``None`` to accept the default. ``ncmcDriver``
    and the ``perturbationSteps`` / ``propagationSteps`` conveniences are mutually exclusive.
    """
    scalars_given = perturbationSteps is not None or propagationSteps is not None
    if ncmcDriver is not None:
        if scalars_given:
            raise ValueError(
                "Pass either ncmcDriver or perturbationSteps/propagationSteps, not both.")
        return ncmcDriver
    if not scalars_given:
        return None
    driver = NCMCDriver()
    if perturbationSteps is not None:
        if perturbationSteps < 1:
            raise ValueError(f"perturbationSteps must be >= 1, got {perturbationSteps}.")
        driver.numSegments = int(perturbationSteps)
    if propagationSteps is not None:
        if propagationSteps < 0:
            raise ValueError(f"propagationSteps must be >= 0, got {propagationSteps}.")
        if int(propagationSteps) % 2:
            raise ValueError(
                f"propagationSteps={propagationSteps} is odd, and the default time-symmetric NCMC "
                f"segment propagates the same number of steps before and after each perturbation. "
                f"Use an even number, or keep an odd count under the original perturb-first order by "
                f"passing ncmcDriver=NCMCDriver(numSegments=..., propagationKernel=PropagationKernel("
                f"stepsPerSegment={int(propagationSteps)}, segmentOrder='perturb-first')) instead "
                f"of the shortcuts.")
        driver.propagationKernel = PropagationKernel(stepsPerSegment=int(propagationSteps))
    return driver


def _resolveEngine(engine, freeze, rejectionVelocities, ncmcDriver, perturbationSteps,
                   propagationSteps, hybrid):
    """
    Settle how the moves of a simulation are carried out, from ``engine=`` or from the keywords it
    replaces, before anything is touched.

    While both exist they exclude each other: an engine says everything the six keywords say, and
    a keyword passed beside it would be one of two answers to the same question. With an engine,
    this returns the engine and what the body of the constructor reads: the ``freeze`` selection,
    the velocity protocol of a rejection, a driver of this simulation's own
    (:meth:`~protonica.ncmc.NCMCEngine.createDriver`) and the hybrid settings, if it is that
    engine. Without one it returns ``None`` for the engine and the keywords with their defaults
    filled in, for the constructor to go on as it always has.

    Returns
    -------
    tuple
        ``(engine, freeze, rejectionVelocities, ncmcDriver, hybrid)``.

    Raises
    ------
    TypeError
        If ``engine`` is neither an :class:`~protonica.ncmc.NCMCEngine` nor a
        :class:`~protonica.hybrid.HybridGBEngine`, or is passed together with a keyword it replaces.
    """
    replaced = [name for name, value in (("freeze", freeze), ("rejectionVelocities", rejectionVelocities))
                if value is not _NOT_GIVEN]
    replaced += [name for name, value in (("ncmcDriver", ncmcDriver), ("perturbationSteps", perturbationSteps),
                                          ("propagationSteps", propagationSteps), ("hybrid", hybrid))
                 if value is not None]
    if engine is None:
        if freeze is _NOT_GIVEN:
            freeze = hybrid.freeze if isinstance(hybrid, HybridGBEngine) else "solute"
        return (None, freeze, "reverse" if rejectionVelocities is _NOT_GIVEN else rejectionVelocities,
                ncmcDriver, hybrid)
    if not isinstance(engine, (NCMCEngine, HybridGBEngine)):
        raise TypeError(f"engine has to be an NCMCEngine or a HybridGBEngine, not {engine!r}.")
    if replaced:
        raise TypeError(
            f"engine= takes the place of {', '.join(replaced)}: pass the engine alone, with what "
            f"{'they say' if len(replaced) > 1 else 'it says'} among its own arguments.")
    if isinstance(engine, HybridGBEngine):
        return engine, engine.freeze, "reverse", None, engine
    return engine, engine.freeze, engine.rejectionVelocities, engine.createDriver(), None


def _checkFreezeAgainstMoveSet(freeze, moveSet):
    """Reject ``freeze=None`` when the move set can propose a geometry-dependent transfer.

    Nothing about NCMC needs atoms held fixed: the switch is a deterministic, volume-preserving,
    time-reversible map whatever the freeze selection (see
    :func:`protonica.integrator.selectFrozenAtoms`). What needs it is the *proposal*. The
    MoveSet pairs sites for a proton transfer on the minimum distance between their titrating
    hydrogens, and that pairing probability cancels between the forward and reverse moves only if
    the neighbor graph is identical at both ends of the switch. With nothing frozen the titrating
    hydrogens move as the charges change, the graph moves with them, and the cancellation --
    PairTransferMove's ``log_q = 0`` -- no longer holds.

    So ``freeze=None`` is legal exactly when no transfer can be proposed. This is the fail-fast
    half of that check, made against the move set handed to the constructor; the guarantee is
    :meth:`~protonica.titration.TitrationManager.runNCMCStage`, which inspects the proposals
    themselves and so also catches a ``pairProbability`` mutated afterwards or a move set of the
    caller's own.

    Raises
    ------
    ValueError
        If ``freeze`` is ``None`` and the move set is known to pair sites.
    """
    if freeze is not None:
        return
    # A move set of the caller's own may not expose pairProbability at all; there is nothing to
    # check here then, and runNCMCStage will catch it on the first sweep.
    pairProbability = (MoveSet().pairProbability if moveSet is None
                        else getattr(moveSet, "pairProbability", 0.0))
    if pairProbability:
        raise ValueError(
            f"freeze=None lets the whole system relax during the switch, which moves the "
            f"titrating hydrogens the MoveSet pairs sites by, so a proton transfer's pairing "
            f"probability no longer cancels between the forward and reverse moves. This "
            f"move set pairs with probability {pairProbability}"
            f"{' (the default)' if moveSet is None else ''}. Either pass "
            f"MoveSet(pairProbability=0.0) for a pure single-site titration, whose proposal "
            f"never reads the geometry, or keep freeze='titratable', which pins only the "
            f"residues hosting a site and so leaves the neighbor graph fixed while the rest of "
            f"the system relaxes."
        )


def _switchOnDevice(compoundIntegrator, titrationSites, driver, thermostat=False, virtualSites=False,
                    system=None):
    """Return the compound integrator to run with, its propagator carrying the NCMC segment.

    The switching program is unrolled for one ``stepsPerSegment`` and carries one compute step
    per switching global, so it cannot be built where the caller builds the integrator: neither the
    sites nor the protocol are settled until here. It is built here instead, before the ``Context``
    freezes, so that every switch runs on the device whether or not the caller knew to ask.

    A compound integrator this package did not build cannot be reproduced faithfully and is
    returned untouched, to be driven segment by segment from Python. With ``virtualSites`` (a System
    with virtual sites on a platform that places them only at the end of a call; see
    :func:`~protonica.integrator.steppedSwitchNeeded`) the program is written one propagation step
    per call, so that no force is evaluated at virtual sites OpenMM has not yet placed.
    """
    rebuilt = rebuildWithNCMCSwitch(compoundIntegrator, titrationSites,
                                    driver.propagationKernel.stepsPerSegment,
                                    thermostat=thermostat,
                                    segmentOrder=driver.propagationKernel.segmentOrder,
                                    virtualSites=virtualSites, system=system)
    return compoundIntegrator if rebuilt is None else rebuilt


def _checkedPH(pH: Any) -> Optional[float]:
    """Return a pH as a float (``None`` stays ``None``, the pH not being set), or refuse it."""
    if pH is None:
        return None
    refusal = TypeError(f"The pH has to be a number, not {pH!r}.")
    if isinstance(pH, (bool, str, bytes)):               # float() would take "7", and True as 1.0
        raise refusal
    try:
        value = float(pH)
    except (TypeError, ValueError, OverflowError):
        raise refusal from None
    if not math.isfinite(value):
        # Not a number makes every comparison of the acceptance false: a run that accepts nothing
        # and says nothing.
        raise ValueError(f"The pH has to be a finite number, not {pH!r}.")
    return value


def _resolveSeed(seed: Optional[int]) -> int:
    """Return the seed a simulation runs with: the one given, checked, or one drawn afresh.

    A seed drawn here has 48 bits: enough that two runs do not draw the same one, and short enough
    to be copied from a job's output into ``seed=`` (and to pass through JSON unharmed).
    """
    if seed is None:
        return secrets.randbits(48)
    refusal = TypeError(f"seed has to be a whole number, or None for one drawn afresh, not {seed!r}.")
    if isinstance(seed, bool):
        raise refusal
    try:
        seed = operator.index(seed)
    except TypeError:
        raise refusal from None
    if seed < 0:
        raise ValueError(f"seed has to be zero or larger, not {seed}.")
    return seed


def _seedStreams(seed: int) -> Tuple[random.Random, int]:
    """Derive what a simulation draws from, from its seed: the generator of its Monte Carlo
    decisions, and the random number seed of its dynamics (never 0, which OpenMM reads as "draw one").

    The two come from separate children of one ``numpy.random.SeedSequence``, so that neither
    repeats the other's numbers and two seeds that differ in one bit give unrelated streams.
    """
    decisions, dynamics = np.random.SeedSequence(seed).spawn(2)
    words = decisions.generate_state(4)                       # 128 bits, as 32-bit words
    generator = random.Random(sum(int(word) << (32 * i) for i, word in enumerate(words)))
    return generator, 1 + int(dynamics.generate_state(1)[0]) % (2**31 - 1)


class CpHSimulation(Simulation):
    """
    Constant-pH molecular dynamics simulation, extending :class:`openmm.app.Simulation`.

    A ``CpHSimulation`` couples ordinary structural MD to semi-grand-canonical protonation
    sampling: between blocks of MD it runs NCMC titration sweeps that (de)protonate the
    titratable sites at a fixed solution pH. :meth:`runCpHMD` is the top-level driver that
    interleaves the two and is the usual entry point once the system is set up.

    Typical use::

        integrator = LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 2*femtoseconds)
        sim = CpHSimulation(topology, system, integrator, titrationSites, pH=7.0, platform=platform)
        sim.context.setPositions(positions)
        sim.minimizeEnergy()                     # optional, as for any Simulation
        sim.context.setVelocitiesToTemperature(sim.temperature)
        sim.openProtonationLog("states.logbin", systemName="my_system")
        sim.runCpHMD(iterations=1000, mdStepsPerIteration=500)
        sim.closeProtonationLog()

    Collaborators, each owning one concern:

    * :attr:`protonation` -- :class:`~protonica.protonation.ProtonationController`, writes
      protonation-state parameter changes into the Context.
    * :attr:`titration` -- :class:`~protonica.titration.TitrationManager`, the Monte Carlo
      driver that proposes and accepts/rejects each NCMC titration move.
    * :attr:`nonbondedForce` -- the system's ``NonbondedForce``, whose per-particle and
      scaled 1-4 parameters the switching protocol interpolates.
    * :attr:`protonationLog` -- an optional crash-safe
      :class:`~protonica.io.CpHMDLogWriter` recording one frame per titration sweep.

    Standard OpenMM MD reporters attached to :attr:`reporters` fire during the MD portion of
    each iteration, exactly as for a plain :class:`~openmm.app.Simulation`. A trajectory file
    stores neither the pH nor the protonation states of its frames; wrap its reporter in a
    :class:`~protonica.reporters.FrameLogReporter` to have them written beside it, frame by frame.
    """

    def __init__(self, topology, system, integrator, titrationSites, *, platform=None,
                 platformProperties=None, moveSet=None, freeze: Optional[str] = _NOT_GIVEN,
                 referenceModel: Optional[str] = None,
                 forcefieldWater: str = "amber10_tip3p",
                 rejectionVelocities: str = _NOT_GIVEN,
                 ncmcDriver: Optional[NCMCDriver] = None,
                 perturbationSteps: Optional[int] = None,
                 propagationSteps: Optional[int] = None,
                 hybrid: Optional[HybridGBEngine] = None,
                 referenceEnergies: Optional[Dict[str, Any]] = None,
                 prescreen: Optional[InherentPKaPrescreen] = None,
                 pH: Optional[float] = None,
                 seed: Optional[int] = None,
                 engine: Any = None) -> None:
        """
        Construct a CpH simulation object.

        Parameters
        ----------
        topology : app.Topology
            System topology.
        system : openmm.System
            System containing forces, parameters, and constraints.
        integrator : openmm.LangevinMiddleIntegrator or openmm.CompoundIntegrator
            The integrator of the structural dynamics, built as in any OpenMM script: a
            ``LangevinMiddleIntegrator``. The simulation wraps it together with the propagator of
            the switches (:func:`~protonica.integrator.compoundFromLangevin`), taking over its
            temperature, friction, step size, constraint tolerance, force groups and random number
            seed; the object passed in is not used again, and the integrator in use is
            :attr:`integrator`.

            A ``CompoundIntegrator`` is taken too. It must contain **exactly two integrators**:
                index 0 → structural sampling MD
                index 1 → propagation integrator for NCMC segments
            One from :func:`~protonica.integrator.createCpHMDIntegrator` is rebuilt here, with its
            settings preserved, so that its propagator carries the whole switching segment and the
            switch runs on the device (see :func:`~protonica.integrator.rebuildWithNCMCSwitch`).
            A random number seed set on either of its integrators (``setRandomNumberSeed``) is put
            on both, on an ``AndersenThermostat`` of the System, because they cannot be seeded
            one by one (:func:`~protonica.integrator.compoundRandomSeed`), and on a barostat that
            has none; two different seeds are refused. Where none is set, the one derived from
            ``seed`` takes its place. The force groups set on its structural integrator are the
            propagator's too
            (:func:`~protonica.integrator.compoundForceGroups`).
            The rebuilt compound is the one bound to the ``Context`` and the one
            :attr:`compoundIntegrator` holds, so a reference kept to the integrator passed in is
            not the integrator in use. A compound assembled by the caller is used as it is, seeds
            and force groups included, and its switches are driven segment by segment from Python.
        titrationSites : list of TitrationSite
            Metadata for each titratable residue. Everything after it is passed by keyword.
        platform : openmm.Platform, optional
            Compute platform (CUDA, OpenCL, CPU).
        platformProperties : dict, optional
            Platform-specific configuration.
        freeze : {"solute", "titratable", None}, default="solute"
            Which atoms are held fixed during each NCMC switch (only the complement relaxes).
            ``"solute"`` freezes every non-water atom so only the solvent water responds to
            the charge change ("only water relaxes"). ``"titratable"`` freezes only the
            residues that host a titratable site -- the minimum that keeps a proton transfer's
            proposal valid, since the neighbor graph depends only on the titrating hydrogens
            being fixed -- letting bulk protein, ions, and water relax. ``None`` freezes
            nothing, and is accepted only when ``moveSet`` cannot propose a transfer
            (``pairProbability=0.0``), because with the hydrogens free the pairing probability
            no longer cancels forward against reverse; see
            :func:`protonica.integrator.selectFrozenAtoms`.

            The choice does not affect what is sampled, and never calls for a recalibration:
            ``Delta G_ref`` comes from alchemical lambda-window BAR on a model compound, not
            from a switch. It changes how far from reversible the switch runs, and so the work
            it dissipates and how often it is accepted. The mask is applied to the NCMC
            integrator (index 1) only, so regular MD moves everything. A named selection
            requires ``topology``; a topology-less context leaves nothing frozen.

            Under the hybrid engine (``hybrid``) there is no switch, and this is the selection
            held fixed during the solvent relaxation that follows an accepted move. The default
            ``"solute"`` is Amber's choice.
        referenceModel : str, optional
            Scheme selecting the reference-energy (Delta G_ref) file:
            ``"charge_accumulation"`` (Ewald background) is the calibrated default of the NCMC
            engine; ``"charge_neutralization_K+"`` (explicit K+ co-ion) is under construction and
            raises :class:`NotImplementedError`. The hybrid engine defaults to its own GB scheme,
            ``hybrid.referenceModel`` (e.g. ``"hybrid_obc1"``). Forwarded to
            :class:`TitrationManager`.
        forcefieldWater : str, default="amber10_tip3p"
            Force-field + water-model combination naming the reference-energy folder.
        rejectionVelocities : {"reverse", "reinitialize"}, default="reverse"
            Velocity protocol for a REJECTED NCMC move: ``"reverse"`` flips the momenta (the
            standard NCMC momentum flip) and ``"reinitialize"`` redraws them from the
            Maxwell-Boltzmann distribution. Forwarded to :class:`TitrationManager`.
        ncmcDriver : NCMCDriver, optional
            The nonequilibrium switching protocol (the charge path and its length). Defaults to
            ``NCMCDriver()``: ``numSegments`` perturbation steps (default 400), each embedded in
            ``stepsPerSegment`` MD propagation steps (default 50, half before and half after the
            perturbation, the time-symmetric segment of
            :data:`~protonica.integrator.SEGMENT_ORDER_SYMMETRIC`). Pass a configured
            ``NCMCDriver`` to change the switch length or the segment order, or use the
            ``perturbationSteps`` / ``propagationSteps`` shortcuts below. Forwarded to
            :class:`TitrationManager`.
        perturbationSteps : int, optional
            Convenience for the number of perturbation steps along the charge path
            (``NCMCDriver.numSegments``). Mutually exclusive with ``ncmcDriver``.
        propagationSteps : int, optional
            Convenience for the number of MD propagation steps per perturbation step
            (``PropagationKernel.stepsPerSegment``), an even number under the default
            time-symmetric segment order. Mutually exclusive with ``ncmcDriver``.
        hybrid : HybridGBEngine, optional
            Titrate by the hybrid explicit/implicit-solvent scheme of Amber (see
            :mod:`protonica.hybrid`) instead of NCMC: each move is decided on the Generalized Born
            energy change of the solute stripped of its solvent, instantaneously, and only an
            accepted move touches the explicit system -- its charges switch and the solvent
            relaxes for ``hybrid.relaxationSteps`` with the ``freeze`` selection held fixed.
            The switching-protocol arguments (``ncmcDriver``, ``perturbationSteps``,
            ``propagationSteps``) do not apply and must be left unset, and
            ``rejectionVelocities`` is unused (a rejected hybrid move changes nothing). Needs
            ``topology``.
        referenceEnergies : dict, optional
            An in-memory reference-energy map, in the schema of the shipped files, used instead
            of the file ``forcefieldWater`` / ``referenceModel`` name. Forwarded to
            :class:`TitrationManager`.
        prescreen : InherentPKaPrescreen, optional
            Pre-screen every titration move on its inherent pKa before the switch is run, the
            two-step scheme of Chen and Roux (see :mod:`protonica.prescreen`). ``None`` (the
            default) runs every switch. Exact for any inherent pKa and leniency; it only changes
            how many switches are run. Forwarded to :class:`TitrationManager`.
        pH : float, optional
            The solution pH the titration moves are decided at (:attr:`pH`). It can be left out
            and assigned later, before the first sweep; a pH replica exchange assigns it itself.
        engine : NCMCEngine or HybridGBEngine, optional
            How a titration move is carried out, as one object
            (:class:`~protonica.ncmc.NCMCEngine`, or the legacy
            :class:`~protonica.hybrid.HybridGBEngine`): it takes the place of ``freeze``,
            ``rejectionVelocities``, ``ncmcDriver``, ``perturbationSteps``, ``propagationSteps`` and
            ``hybrid``, which are still accepted for now and go before the release. Passed
            together with one of them it is refused. ``None`` (the default) with none of those
            keywords is ``NCMCEngine()``. The engine in force is :attr:`engine` either way.
        seed : int, optional
            The seed of every random number the simulation draws (:attr:`seed`): the Monte Carlo
            side from its own generator (:attr:`random`), and the dynamics from a random number
            seed derived from it, which is put on the two integrators, on an Andersen thermostat
            and on a barostat. ``None`` (the default) draws a seed afresh and keeps it in
            :attr:`seed`, so that the run can be repeated by passing that number. Zero is a seed
            like any other. A random number seed the caller set on the integrator
            (``setRandomNumberSeed``) is kept for the dynamics, and so is one set on a barostat; a
            compound integrator the caller assembled is left as it is, and ``seed`` then covers
            the Monte Carlo side only. Python's ``random.seed`` does not reach the simulation.

        Raises
        ------
        TypeError
            If ``integrator`` is neither a ``LangevinMiddleIntegrator`` nor a ``CompoundIntegrator``,
            ``seed`` is not a whole number, or ``engine`` is not an engine or comes with a keyword
            it replaces.
        ValueError
            If ``seed`` is negative.
        """
        seed = _resolveSeed(seed)
        decisions, dynamicsSeed = _seedStreams(seed)
        pH = _checkedPH(pH)
        keywords = (ncmcDriver,)                                           # as the caller gave it
        engine, freeze, rejectionVelocities, ncmcDriver, hybrid = _resolveEngine(
            engine, freeze, rejectionVelocities, ncmcDriver, perturbationSteps, propagationSteps, hybrid)
        # A stock Langevin integrator, as any OpenMM script builds one, is wrapped here.
        if isinstance(integrator, mm.LangevinMiddleIntegrator):
            compoundIntegrator = compoundFromLangevin(integrator)
        elif isinstance(integrator, mm.CompoundIntegrator):
            compoundIntegrator = integrator
        else:
            raise TypeError(
                f"CpHSimulation takes an openmm.LangevinMiddleIntegrator for the structural dynamics "
                f"(or a CompoundIntegrator from createCpHMDIntegrator), not a "
                f"{type(integrator).__name__}.")
        # Checked before anything is touched: registering the parameter offsets below mutates the
        # caller's System, so an argument combination that cannot work must be rejected while the
        # System is still pristine and the call can simply be retried.
        _checkFreezeAgainstMoveSet(freeze, moveSet)
        # For a compound that is rebuilt below: one seed for its integrators and an Andersen
        # thermostat, and one set of force groups for the dynamics and the switch.
        integratorSeed = compoundRandomSeed(compoundIntegrator, system)
        compoundForceGroups(compoundIntegrator)
        if hybrid is not None:
            if (ncmcDriver is not None or perturbationSteps is not None
                    or propagationSteps is not None):
                raise ValueError(
                    "The hybrid engine has no switching protocol, so ncmcDriver, "
                    "perturbationSteps and propagationSteps do not apply to it; set the "
                    "post-acceptance solvent relaxation with HybridGBEngine.relaxationSteps.")
            if topology is None:
                raise ValueError(
                    "The hybrid engine needs a topology, to strip the solvent and assign the GB "
                    "radii.")
            # States that switch bonded or CMAP terms or Lennard-Jones parameters (a force field
            # whose states change atom types, see protonica.stateterms) are beyond the hybrid
            # engine, which decides its moves on the solute's nonbonded energy alone. Refused
            # here, while the System is still pristine (GBSoluteModel checks again for direct use).
            if hasStateDependentTerms(titrationSites):
                raise NotImplementedError(
                    "The titration sites switch bonded terms or Lennard-Jones parameters with "
                    "their state; the hybrid engine decides its moves on the solute's nonbonded "
                    "energy alone and supports charge-only protonation states.")
            for i in range(system.getNumForces()):
                force = system.getForce(i)
                if isinstance(force, mm.NonbondedForce) or not hasattr(force, "getNumGlobalParameters"):
                    continue
                if any(force.getGlobalParameterName(j).startswith(GLOBAL_PREFIX)
                       for j in range(force.getNumGlobalParameters())):
                    raise NotImplementedError(
                        f"{force.getName() or type(force).__name__} carries state-dependent terms "
                        "of the protonation states (protonica.stateterms); the hybrid engine decides "
                        "its moves on the solute's nonbonded energy alone and does not support "
                        "them.")
            for site in titrationSites:
                for atom_index in {a.index for s in site.protonationStates for a in s.atoms
                                   if a.index is not None}:
                    lj = {(a.nonbondedParams.sigma, a.nonbondedParams.epsilon)
                          for s in site.protonationStates for a in s.atoms if a.index == atom_index}
                    if len(lj) > 1:
                        raise NotImplementedError(
                            f"site {site.residueName} {site.residueIndex} changes Lennard-Jones "
                            "parameters between its states; the hybrid engine supports charge-only "
                            "protonation states.")
        if prescreen is not None:
            # Also checked by TitrationManager, for direct construction; here so that a misnamed
            # site or proton is refused before the System is mutated below.
            if not isinstance(prescreen, InherentPKaPrescreen):
                raise TypeError(
                    f"prescreen must be an InherentPKaPrescreen or None, got "
                    f"{type(prescreen).__name__}.")
            prescreen.validate(titrationSites)
        if referenceEnergies is None:
            # Refused here, before the System is mutated below: reference energies whose file
            # declares them calibrated for the shipped force field belong to its states only.
            path = referenceEnergyPath(referenceModel, forcefieldWater, hybrid)
            if referenceEnergyForceField(path) == SHIPPED_REFERENCE_LABEL:
                foreign = foreignStateSources(titrationSites)
                if foreign or hasStateDependentTerms(titrationSites):
                    reason = (f"take their states from {', '.join(foreign)}" if foreign else
                              "switch bonded terms or Lennard-Jones parameters with their state")
                    raise ValueError(
                        f"The reference energies selected ({forcefieldWater}/{path.name}) are "
                        f"calibrated for the shipped constant-pH force field ({SHIPPED_FORCE_FIELD}) "
                        f"only, and the titration sites {reason}; pass referenceEnergies=, or select "
                        f"reference energies calibrated for their force field with forcefieldWater= "
                        f"and referenceModel=.")

        # Locate the NonbondedForce up front: the per-state scaled 1-4 exceptions must be
        # reconstructed and the parameter offsets registered BEFORE the Context freezes.
        nonbondedForce = None
        for i in range(system.getNumForces()):
            f = system.getForce(i)
            if isinstance(f, mm.NonbondedForce):
                nonbondedForce = f
                break
        if nonbondedForce is None:
            raise ValueError("No NonbondedForce found in system!")

        # Reconstruct each state's scaled 1-4 exceptions from the force's build state (so the 1-4
        # electrostatics/LJ track each residue's charge as it (de)protonates), then register the
        # parameter offsets that drive the switching. Both happen BEFORE the Context is built:
        # offsets cannot be added to a live Context, and attaching an offset also keeps a switchable
        # exception non-excluded across the partition OpenMM freezes at Context creation (so a
        # carboxylate's uncharged syn/anti dummy protons stay switchable, with no separate seeding).
        # bindNonbondedExceptions needs the topology's bond graph to tell 1-4 pairs from 1-2/1-3
        # exclusions; without a topology (synthetic test systems) the states carry no 1-4 exceptions
        # and only per-particle offsets are registered. See protonica.offsets.
        # Bonded and CMAP terms that differ between a site's states, and the Coulomb part of 1-4
        # pairs shared by two sites, move into custom forces that read the same globals as the
        # offsets below (a no-op for a force field whose states differ in their charges only).
        if topology is not None:
            attachStateDependentTerms(system, topology, titrationSites)
        elif hasStateDependentTerms(titrationSites):
            raise ValueError("The titration sites switch bonded terms with their state, which needs "
                             "the topology; pass topology=.")
        if topology is not None:
            bindNonbondedExceptions(nonbondedForce, topology, titrationSites)
        lambdas = ProtonationLambdas(titrationSites)
        lambdas.register(nonbondedForce)
        # Beside the globals that hold the states, one that says whose states they are: a number
        # made from the sites (which residues, in which order, on which atoms). No offset reads it.
        # It is saved with every state and checkpoint, which is how a file written for other sites
        # is told apart even when theirs have the same number of states.
        nonbondedForce.addGlobalParameter(SITES_PARAMETER, lambdas.identity())
        # Other forces may read the same globals (the state-dependent bonded and CMAP terms of
        # protonica.stateterms); OpenMM refuses a global defined with different defaults, so theirs
        # follow the sites' current states exactly as the NonbondedForce's do.
        defaults = {}
        for siteIndex, site in enumerate(titrationSites):
            defaults.update(lambdas.vertex(siteIndex, site.currentState))
        for i in range(system.getNumForces()):
            force = system.getForce(i)
            if force is not nonbondedForce and hasattr(force, "setGlobalParameterDefaultValue"):
                for j in range(force.getNumGlobalParameters()):
                    name = force.getGlobalParameterName(j)
                    if name in defaults:
                        force.setGlobalParameterDefaultValue(j, defaults[name])

        # Settle the switching protocol before the Context does, because the propagator's program
        # is written for one stepsPerSegment and one set of switching globals, and neither can be
        # changed on a live Context. The integrator handed in carries the plain propagator; the one
        # that runs carries the whole segment (see _switchOnDevice).
        ncmcDriver = _resolve_ncmc_driver(ncmcDriver, perturbationSteps, propagationSteps)
        if hybrid is not None:
            # The propagator then carries the hybrid move's post-acceptance step: one
            # instantaneous segment followed by the frozen-solute relaxation.
            ncmcDriver = hybrid.relaxationDriver()
        rebuilt = _switchOnDevice(
            compoundIntegrator, titrationSites, ncmcDriver or NCMCDriver(),
            thermostat=hybrid is not None and hybrid.relaxationThermostat,
            virtualSites=steppedSwitchNeeded(system, platform), system=system)
        if rebuilt is not compoundIntegrator and integratorSeed == 0:
            # The caller seeded nothing, so the simulation's seed decides the dynamics too. Only
            # for the compound rebuilt here: one the caller assembled is the caller's to seed.
            integratorSeed = dynamicsSeed
            for index in range(rebuilt.getNumIntegrators()):
                rebuilt.getIntegrator(index).setRandomNumberSeed(integratorSeed)
        compoundIntegrator = rebuilt
        seedAndersenThermostats(system, integratorSeed)
        seedBarostats(system, integratorSeed)

        super().__init__(topology, system, compoundIntegrator, platform, platformProperties)
        self.nonbondedForce = nonbondedForce
        self._lambdas = lambdas

        # Read through the properties seed and random: neither can be assigned, because the moves
        # hold the generator, and a seed assigned afterwards would seed nothing.
        self._seed = seed
        self._random = decisions

        # With the Context built, assert each site's current state through its global parameters
        # (registration set the defaults to encode it, so this is an idempotent follow-up).
        lambdas.setStateVector(self.context, [site.currentState for site in titrationSites])

        # store integrator
        self.compoundIntegrator = compoundIntegrator
        """The ``CompoundIntegrator`` bound to the ``Context``: index 0 propagates the structural
        MD, index 1 the NCMC switches. This is the compound rebuilt for the switching protocol (see
        :func:`~protonica.integrator.rebuildWithNCMCSwitch`) rather than the object passed to the
        constructor, so read the integrator in use from here.
        """

        # Search for temperature
        try:
            self.temperature = self.compoundIntegrator.getIntegrator(
                MD_INTEGRATOR_INDEX).getTemperature()
        except AttributeError:
            raise RuntimeError('Molecular dynamics integrator for structural sampling must expose getTemperature().')

        # Check if propagation integrator expose temperature and if so it must be equal to the structural sampling one
        try:
            propagation_integrator_temperature = self.compoundIntegrator.getIntegrator(
                NCMC_INTEGRATOR_INDEX).getTemperature()
        except AttributeError:  # We are expecting the integrator to be NVE when getTemperature() is missing.
            pass
        else:
            if propagation_integrator_temperature != self.temperature:
                raise ValueError(
                    "The temperature for the propagation integrator does not match the temperature for the structural sampling integrator.")

        # Freeze the chosen selection during each NCMC switch so only the complement (by default
        # the solvent water) relaxes. The mask lives on the NCMC integrator (index 1) alone, so
        # regular MD at index 0 still moves every atom. freeze=None pins nothing, which is legal
        # only for a move set that never reads the geometry -- checked just below. A topology-less
        # context can't resolve a named selection, so nothing is frozen there (only meaningful for
        # synthetic test systems).
        self.freeze = freeze
        self.frozenAtoms = None
        if topology is None:
            # No topology to resolve the selection against, so nothing is frozen -- but still
            # reject an unknown token here (ValueError), so an invalid freeze fails the same way
            # with or without a topology. selectFrozenAtoms rejects unknown tokens before it
            # dereferences the (absent) topology; the valid 'solute'/'titratable' tokens need a
            # topology to resolve, so they are simply left unfrozen.
            if freeze not in ("solute", "titratable"):
                # noinspection PyTypeChecker
                selectFrozenAtoms(topology, freeze)   # validate only
        else:
            self.frozenAtoms = selectFrozenAtoms(topology, freeze, titrationSites=titrationSites)
            setFrozenAtoms(
                self.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX),
                self.frozenAtoms,
                system.getNumParticles(),
            )

        # store protonation control in a dedicated object
        self.protonation  = ProtonationController(self, titrationSites)

        # store titration metadata in a dedicated object
        self._titration_data = TitrationData(titrationSites)

        # store titration control (the move set builds each NCMC stage's proposal sweep;
        # defaults to the two-move base -- single-site + 25% neighbor pair transfers;
        # referenceModel/forcefieldWater select the Delta G_ref reference-energy file)
        self.titration = TitrationManager(self, moveSet=moveSet,
                                          referenceModel=referenceModel,
                                          forcefieldWater=forcefieldWater,
                                          rejectionVelocities=rejectionVelocities,
                                          ncmcDriver=ncmcDriver,
                                          hybrid=hybrid,
                                          referenceEnergies=referenceEnergies,
                                          prescreen=prescreen)

        # Crash-safe protonation-state log (opt-in). None until openProtonationLog is
        # called; once open, each completed titration sweep appends one record (see
        # recordProtonationState, driven from TitrationManager.runNCMCStage).
        self.protonationLog: Optional[CpHMDLogWriter] = None

        # Solution pH for the acceptance bias; unset (reading it raises) until it is given.
        self._pH: Optional[float] = None
        self.pH = pH

        if engine is None:
            # Built from the keywords an engine replaces: the engine that says the same. Read from
            # what the keywords were resolved into, so that nothing they accept is refused here.
            if hybrid is not None:
                engine = hybrid if hybrid.freeze == freeze else dataclasses.replace(hybrid, freeze=freeze)
            elif isinstance(keywords[0], NCMCDriver):
                engine = NCMCEngine(driver=keywords[0], freeze=freeze, rejectionVelocities=rejectionVelocities)
            else:
                kernel = self.titration.ncmcMove.driver.propagationKernel
                engine = NCMCEngine(perturbationSteps=int(self.titration.ncmcMove.driver.numSegments),
                                    propagationSteps=int(kernel.stepsPerSegment),
                                    segmentOrder=kernel.segmentOrder,
                                    freeze=freeze, rejectionVelocities=rejectionVelocities)
        self.engine = engine
        """The engine this simulation was built with, an :class:`~protonica.ncmc.NCMCEngine` or a
        :class:`~protonica.hybrid.HybridGBEngine`. It is the one passed as ``engine=``, or the one
        that says what the keywords it replaces said, and it describes the simulation as it was
        built. The driver a move runs is ``titration.ncmcMove.driver``.
        """

        # Whether the switching propagator is one this package built (recognized by its freeze
        # mask). Its program variables and its mask are this simulation's, and a saved state or a
        # checkpoint carries them next to the coordinates, so loadState and loadCheckpoint keep
        # them across a load. A caller's own propagator takes whatever a load gives it.
        propagator = self.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
        self._owns_propagator = isinstance(propagator, mm.CustomIntegrator) and any(
            propagator.getPerDofVariableName(i) == NCMC_MOBILE_VARIABLE
            for i in range(propagator.getNumPerDofVariables()))

    @property
    def titrationSites(self):
        return self.titration.titrationData.titrationSites

    @property
    def seed(self) -> int:
        """The seed of this simulation's random numbers, either the ``seed`` it was given or the
        one it drew. Passing it as ``seed=`` to a simulation built the same way repeats the run's
        random numbers (see :attr:`random` for the Monte Carlo side; the dynamics take a seed
        derived from it unless the integrator was given one). It cannot be assigned, a simulation
        being seeded once, when it is built.
        """
        return self._seed

    @property
    def random(self) -> random.Random:
        """The ``random.Random`` every Monte Carlo decision of the simulation is drawn from. It
        decides which sites pair, in which order they are visited, what each proposes, and whether
        a move is accepted, and it gives each redraw of the velocities after a rejection its seed.
        It is seeded from :attr:`seed`, and Python's module-level ``random`` is not involved. The
        object stays the same for the life of the simulation (it cannot be assigned); to start its
        sequence anew, seed it, ``simulation.random.seed(n)``.
        """
        return self._random

    # ----------------------------------------------------------------------
    # Saved states and checkpoints
    # ----------------------------------------------------------------------
    def loadState(self, file) -> None:
        """
        Load a state saved with :meth:`~openmm.app.Simulation.saveState`, protonation states
        included.

        A saved state holds the protonation state of every site, in the global parameters the
        switches drive, next to the coordinates, velocities, box, step count and time. This reads
        them back into the sites' ``currentState`` as well as into the Context, so that the next
        :meth:`runCpHMD` continues from the saved protonation states. (The base method restores the
        Context alone, and the next ``runCpHMD`` would then put the sites back into the states the
        simulation was built in.)

        What is this simulation's and not the file's is kept as it was before the load: the
        structural integrator stays the current one, and the switching propagator keeps its freeze
        mask and its program, even if the file was written under another ``freeze`` or another
        switch length. Everything else comes from the file, as for any OpenMM simulation, which
        includes the temperature and pressure of a barostat. The solution pH is not part of a saved
        state; assign it (:attr:`pH`).

        The file is checked before anything is loaded, and a file that is refused leaves the
        simulation as it was.

        Parameters
        ----------
        file : str or file
            The state file, or an open file-like object, as for the base method.

        Raises
        ------
        ValueError
            If the file was written for other titration sites than this simulation's (other
            residues, or the same ones in another order), or if a site sits between two states in it
            (it was written inside a lambda window of a calibration, or while a switch was under
            way).

        Warns
        -----
        UserWarning
            If the file holds no protonation states at all (a state of a plain simulation of the
            same system, or one serialized without its parameters). Coordinates and the rest are
            loaded, and the sites keep the states they have.

        Notes
        -----
        To load a file as it is, without the checks and without touching the sites' states (a lambda
        window to be continued, say), call the base method, ``openmm.app.Simulation.loadState(
        simulation, file)``, and note that :meth:`runCpHMD` then starts from the sites' own states.
        ``Context.setState`` bypasses this method in the same way. Following it with
        :meth:`ProtonationController.pullCurrentState
        <protonica.protonation.ProtonationController.pullCurrentState>` takes the protonation states
        over and nothing else: the freeze mask and the switch program are then the file's.
        """
        if isinstance(file, str):
            with open(file, "r") as handle:
                xml = handle.read()
        else:
            xml = file.read()
        state = mm.XmlSerializer.deserialize(xml)
        try:
            parameters = dict(state.getParameters())
        except Exception:                               # serialized without its parameters
            parameters = {}
        carried = self._checkSavedGlobals(parameters, "state file")     # nothing is loaded yet
        kept = self._switchSettings()
        backup = self.context.createCheckpoint()
        try:
            # OpenMM applies the coordinates and the step count first and may still refuse what
            # follows (a parameter this System does not have), hence the way back.
            self.context.setState(state)
            self._afterLoad(carried, kept)
        except BaseException:
            self.context.loadCheckpoint(backup)
            raise

    def loadCheckpoint(self, file) -> None:
        """
        Load a checkpoint saved with :meth:`~openmm.app.Simulation.saveCheckpoint`, protonation
        states included.

        As :meth:`loadState`, for the binary checkpoint: the protonation states the checkpoint
        holds become the sites' ``currentState``, what is this simulation's is kept, and a
        checkpoint that is refused leaves the simulation as it was. The protonation states are read
        from the checkpoint's head before anything is loaded.

        Parameters
        ----------
        file : str or file
            The checkpoint file, or an open binary file-like object, as for the base method.

        Raises
        ------
        ValueError
            If the checkpoint was written for other titration sites than this simulation's, or if
            a site sits between two states in it.

        Warns
        -----
        UserWarning
            If the checkpoint holds no protonation states at all; the sites keep theirs.

        Notes
        -----
        ``openmm.app.Simulation.loadCheckpoint(simulation, file)`` loads a checkpoint as it is,
        without the checks and without touching the sites' states.
        """
        if isinstance(file, str):
            with open(file, "rb") as handle:
                data = handle.read()
        else:
            data = file.read()
        held = _checkpointParameters(data)
        if held is not None:
            carried = self._checkSavedGlobals(held, "checkpoint")       # nothing is loaded yet
        kept = self._switchSettings()
        backup = self.context.createCheckpoint()
        try:
            if held is not None:
                self.context.loadCheckpoint(data)
            else:
                # A layout this version does not know: the checkpoint has to be loaded to be read.
                # Loading leaves a parameter the checkpoint does not carry as it was, so mark this
                # simulation's globals first; one that still carries the mark afterwards was not in
                # the file. (A checkpoint for more sites leaves its other parameters in the Context
                # even when it is taken back; reading the head first is what avoids that.)
                marked = self._lambdas.names() + [SITES_PARAMETER]
                for name in marked:
                    self.context.setParameter(name, _NOT_IN_CHECKPOINT)
                self.context.loadCheckpoint(data)
                loaded = self.context.getParameters()
                carried = self._checkSavedGlobals(
                    {name: loaded[name] for name in loaded.keys() if loaded[name] != _NOT_IN_CHECKPOINT},
                    "checkpoint")
                for name in marked:                                  # the marks go
                    if loaded[name] == _NOT_IN_CHECKPOINT:
                        self.context.setParameter(
                            name, self._lambdas.identity() if name == SITES_PARAMETER else 0.0)
            self._afterLoad(carried, kept)
        except BaseException:
            self.context.loadCheckpoint(backup)
            raise

    def _checkSavedGlobals(self, parameters: Dict[str, float], what: str) -> bool:
        """
        Check the global parameters a saved state or checkpoint carries against this simulation.

        Returns whether the file carries this simulation's protonation states. ``False`` means it
        carries none, which is reported with a warning here, before anything is loaded. Raises if
        the file was written for other sites, or with a site between two states.
        """
        own = self._lambdas.names()
        found = {name: value for name, value in parameters.items() if name.startswith(GLOBAL_PREFIX)}
        advice = "Build the simulation with the sites, in the order, it was saved with."
        if not found:
            if own:
                warnings.warn(
                    f"The {what} holds no protonation states (it was not saved by a constant-pH "
                    f"simulation of these sites): the coordinates are loaded and every site keeps "
                    f"the state it has, {self.protonation.getStateVector()}.",
                    UserWarning, stacklevel=3)
            return False
        if set(found) != set(own):
            only_file = sorted(set(found) - set(own))
            missing = sorted(set(own) - set(found))
            raise ValueError(
                f"The {what} was written for other titration sites than this simulation's: "
                + "; ".join(part for part in (
                    f"it holds {', '.join(only_file)}, which this simulation does not have"
                    if only_file else "",
                    f"it lacks {', '.join(missing)}" if missing else "") if part)
                + ". " + advice)
        saved_sites = parameters.get(SITES_PARAMETER)
        if saved_sites is not None and saved_sites != self._lambdas.identity():
            raise ValueError(
                f"The {what} was written for other titration sites than this simulation's: its "
                f"protonation states go by the same names, but they are those of other residues, or "
                f"of the same ones in another order, and would land on the wrong sites. " + advice)
        states = self._lambdas.decode(found)
        between = [index for index, state in enumerate(states) if state is None]
        if between:
            sites = self.protonation.titrationSites
            raise ValueError(
                f"In the {what}, "
                + "; ".join(
                    f"site {index} ({sites[index].residueName}, residue {sites[index].residueIndex}) "
                    f"sits between two protonation states ("
                    + ", ".join(f"{name} = {found[name]:g}" for name in self._lambdas.siteNames(index))
                    + ")" for index in between)
                + ". It was written in a lambda window of a calibration or while a switch was under "
                  "way, so it holds no protonation state to continue from. To load it as it is, "
                  "without touching the sites' states, use the base class's method, "
                  f"openmm.app.Simulation.{'loadState' if what == 'state file' else 'loadCheckpoint'}"
                  "(simulation, file).")
        return True

    def _switchSettings(self):
        """
        What the switching propagator holds now and a load must not replace: every variable of its
        program and the freeze mask, as they are at this moment (a mask set after construction with
        :func:`~protonica.integrator.setFrozenAtoms` included). ``None`` for a propagator this
        package did not build.
        """
        if not self._owns_propagator:
            return None
        propagator = self.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
        return ({propagator.getGlobalVariableName(i): propagator.getGlobalVariable(i)
                 for i in range(propagator.getNumGlobalVariables())},
                list(propagator.getPerDofVariableByName(NCMC_MOBILE_VARIABLE)))

    def _afterLoad(self, carried: bool, kept) -> None:
        """
        Finish a load: put back what is this simulation's, and take the protonation states over.

        A saved state and a checkpoint carry the integrator's variables. The structural integrator
        is made the current one, and a propagator this package built gets back the program variables
        and the freeze mask it had before the load (``kept``, from :meth:`_switchSettings`), so that
        the simulation runs the protocol it was running whatever simulation wrote the file. Then the
        sites' ``currentState`` is read from the Context, or, if the file carried no states, the
        sites' own are written into it again.
        """
        compound = self.compoundIntegrator
        if isinstance(compound, mm.CompoundIntegrator):
            compound.setCurrentIntegrator(MD_INTEGRATOR_INDEX)
        if kept is not None:
            variables, mask = kept
            propagator = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
            for name, value in variables.items():
                propagator.setGlobalVariableByName(name, value)
            propagator.setPerDofVariableByName(NCMC_MOBILE_VARIABLE, mask)
        if carried:
            self.protonation.pullCurrentState()
        else:
            # The sites keep their states, and the Context says again whose they are (the file may
            # have been another simulation's, without states but with its number for its sites).
            self.protonation.pushCurrentState()

    # ----------------------------------------------------------------------
    # pH handling
    # ----------------------------------------------------------------------
    @property
    def pH(self) -> float:
        """
        The solution pH the titration moves are decided at.

        Given to the constructor (``pH=7.0``) or assigned (``simulation.pH = 7.0``), at any time
        between sweeps; each sweep reads it afresh, which is how a pH replica exchange moves a
        replica along its ladder. Assigning ``None`` unsets it.

        Raises
        ------
        AttributeError
            On reading it before it has been set: a run has no pH to fall back on. Also on
            assigning to ``ph``, ``PH`` or ``Ph``, which would otherwise pass in silence.
        TypeError
            On assigning something that is not a number (a string or a bool included).
        ValueError
            On assigning a number that is not finite.
        """
        if self._pH is None:
            raise AttributeError("The pH has not been set. Pass pH= to CpHSimulation, or assign "
                                 "simulation.pH.")
        return self._pH

    @pH.setter
    def pH(self, value: Optional[float]) -> None:
        self._pH = _checkedPH(value)

    def __setattr__(self, name: str, value: Any) -> None:
        # The pH is assigned, not set through a method, so a misspelt name would create an attribute
        # nobody reads and leave the run at the pH it had: refuse the spellings that differ only in
        # their capitals.
        if name != "pH" and name.lower() == "ph" and not hasattr(type(self), name):
            raise AttributeError(f"The pH is assigned as simulation.pH, not as simulation.{name}.")
        super().__setattr__(name, value)

    def _RT(self) -> u.Quantity:
        """Return the thermal energy RT of the system (an energy Quantity, kJ/mol)."""
        return u.MOLAR_GAS_CONSTANT_R * self.temperature

    # ----------------------------------------------------------------------
    # Protonation-state logging
    # ----------------------------------------------------------------------
    def _buildLogHeader(self, systemName: str, ionicStrength: float,
                        log_format: str = SWEEP_LOG_FORMAT) -> dict:
        """
        Assemble the :class:`~protonica.io.CpHMDLogWriter` header from the titratable sites.

        One header residue is emitted per titration site, keyed by the site's topology
        residue index (as a string) and stored in site order, so the dense state vector
        returned by :meth:`ProtonationController.getStateVector` lines up with the header's
        residue order. ``chain`` and ``resSeq`` come from the OpenMM topology; a
        topology-less context (synthetic test systems) falls back to an empty chain and the
        residue index as ``resSeq``. ``possible_states`` is the full range of a site's state
        indices (e.g. ``[0, 1]`` for a carboxylate, ``[0, 1, 2]`` for histidine).

        Parameters
        ----------
        systemName : str
            Free-form label for the system, stored verbatim in the header.
        ionicStrength : openmm.unit.Quantity or float
            Ionic strength (a bare number is in mol/L), stored in the header in mol/L (metadata only).
        log_format : str, default=:data:`~protonica.io.SWEEP_LOG_FORMAT`
            What the log's records are: one per titration sweep, or one per trajectory frame
            (:data:`~protonica.io.FRAME_LOG_FORMAT`).

        Returns
        -------
        dict
            The header payload expected by :meth:`CpHMDLogWriter.create`.
        """
        topo_residues = {}
        if self.topology is not None:
            topo_residues = {res.index: res for res in self.topology.residues()}

        residues = {}
        for site in self.titrationSites:
            if site.residueIndex in topo_residues:
                res = topo_residues[site.residueIndex]
                chain = res.chain.id or str(res.chain.index)
                try:
                    res_seq = int(res.id)
                except (TypeError, ValueError):
                    res_seq = int(site.residueIndex)
            else:
                chain = ""
                res_seq = int(site.residueIndex)

            residues[str(site.residueIndex)] = {
                "name": site.residueName,
                "chain": str(chain),
                "resSeq": res_seq,
                "possible_states": list(range(site.getNumStates())),
            }

        return {
            "format": str(log_format),
            "system_name": str(systemName),
            "temperature_K": float(self.temperature.value_in_unit(u.kelvin)),
            "ionic_strength_M": inUnit(ionicStrength, "molar", "ionicStrength"),
            "residues": residues,
        }

    def openProtonationLog(self, path: str, *, systemName: str = "Protonica",
                           ionicStrength: u.Quantity = 0.0 * u.molar, overwrite: bool = False,
                           sync: bool = True) -> CpHMDLogWriter:
        """
        Open a crash-safe protonation-state log and attach it to this simulation.

        Once open, every completed titration sweep appends one record (via
        :meth:`recordProtonationState`, called from
        :meth:`~protonica.titration.TitrationManager.runNCMCStage`): a record therefore
        captures the protonation state at the end of a sweep in which every site attempted
        to titrate exactly once. Open the log only when you want that sampling recorded --
        e.g. after equilibration -- so equilibration sweeps do not pollute the log.

        Parameters
        ----------
        path : str
            Destination file path.
        systemName : str, default="Protonica"
            Free-form system label stored in the header.
        ionicStrength : openmm.unit.Quantity or float, default=0
            Ionic strength (a bare number is in mol/L), stored in the header as metadata.
        overwrite : bool, default=False
            Overwrite an existing file at ``path`` when ``True``; otherwise creation fails
            if the file exists (append to an existing run with
            :meth:`CpHMDLogWriter.openExisting` directly).
        sync : bool, default=True
            ``fsync`` after every appended record. Durable (survives a hard crash) but
            slower; set ``False`` for throughput when durability of the very last records is
            not critical.

        Returns
        -------
        CpHMDLogWriter
            The attached writer (also stored as :attr:`protonationLog`).
        """
        header = self._buildLogHeader(systemName, ionicStrength)
        writer = CpHMDLogWriter.create(
            path, header, overwrite=overwrite, sync=sync
        )
        self.protonationLog = writer
        return writer

    def recordProtonationState(self, states: Optional[Sequence[int]] = None, *,
                               step: Optional[int] = None, time: Optional[float] = None) -> None:
        """
        Append one record of the current protonation state to the attached log.

        A no-op when no log is open (:attr:`protonationLog` is ``None``), so it is always
        safe to call. The record stores the current MD step and simulation time, the current
        solution ``pH``, and the per-site protonation-state indices as the sites hold them; a
        ``currentState`` edited by hand after construction reaches the Context only at the next
        :meth:`runCpHMD` (or :meth:`~protonica.protonation.ProtonationController.pushCurrentState`),
        so record after that, not before.

        Parameters
        ----------
        states : dict or sequence, optional
            The protonation-state indices to record. Defaults to the current state of every
            site, keyed by topology residue index (matching the header), which is robust to
            site ordering. Pass an explicit mapping/sequence only to record a state other
            than the live one.
        step : int, optional
            Value for the record's ``step`` field. Defaults to ``self.currentStep``
            (``context.getStepCount()``). This tracks structural-sampling progress only: the
            NCMC switch snapshots and restores the context step count, so its propagation --
            including that of rejected switches -- does not advance it (see
            :meth:`protonica.ncmc.NCMCDriver.run`). Pass a value to override.
        time : float, optional
            Value for the record's ``time`` field, in picoseconds. Defaults to the context
            simulation time, which the NCMC switch likewise leaves untouched, so it reflects
            production-MD time only. Pass a value to override.

        Raises
        ------
        AttributeError
            If the pH has not been set (:attr:`pH`); a protonation state is not
            meaningful in constant-pH sampling without the pH it was sampled at.
        """
        log = self.protonationLog
        if log is None:
            return

        if states is None:
            states = {
                str(site.residueIndex): int(site.currentState)
                for site in self.titrationSites
            }
        if step is None:
            step = self.currentStep
        if time is None:
            # noinspection PyUnresolvedReferences
            #   openmm.unit builds 'picosecond' dynamically, so static analyzers cannot
            #   resolve it; the reference is valid at runtime.
            time = self.context.getState().getTime().value_in_unit(u.picosecond)

        log.append(
            step=int(step),
            time=float(time),
            pH=float(self.pH),
            states=states,
        )

    def closeProtonationLog(self) -> None:
        """
        Flush and close the attached protonation-state log, if any.

        Idempotent: a no-op when no log is open. After closing, :attr:`protonationLog` is
        reset to ``None`` so the simulation can outlive the log (or open a fresh one).
        """
        if self.protonationLog is not None:
            self.protonationLog.close()
            self.protonationLog = None

    def __enter__(self) -> "CpHSimulation":
        """
        Enter a ``with`` block, returning this simulation.

        Pairs with :meth:`__exit__` so an attached protonation log is always closed on the way
        out -- including on an exception mid-run -- which flushes any buffered records and
        releases the file even with ``sync=False``.

        Returns
        -------
        CpHSimulation
            This simulation.
        """
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """
        Close the attached protonation log on ``with``-block exit.

        Parameters
        ----------
        exc_type, exc, tb
            The active exception (type, value, traceback), or all ``None``. Not suppressed --
            the log is closed and any exception continues to propagate.
        """
        self.closeProtonationLog()

    # ----------------------------------------------------------------------
    # Move diagnostics
    # ----------------------------------------------------------------------
    @property
    def acceptanceRate(self) -> float:
        """
        Fraction of non-null titration moves accepted so far.

        The primary health check of a running simulation: a very low value means the NCMC
        switching protocol is poorly tuned (little sampling for the compute spent). ``nan``
        until the first non-null move is attempted. Counters accumulate across every
        :meth:`runCpHMD`; :meth:`resetAcceptanceCounts` clears them (e.g. after equilibration).

        Returns
        -------
        float
            ``numAccepted / numAttempts`` of the moves that actually attempted a state change.
        """
        return self.titration.acceptanceRate

    @property
    def prescreenRate(self) -> float:
        """
        Fraction of non-null titration moves stopped by the inherent-pKa pre-screen before their
        switch (see :class:`~protonica.prescreen.InherentPKaPrescreen`).

        Returns
        -------
        float
            ``1 - numSwitches / numAttempts`` of the titration manager; ``nan`` until the first
            non-null move is attempted, zero without a ``prescreen``.
        """
        return self.titration.prescreenRate

    @property
    def switchAcceptanceRate(self) -> float:
        """
        Fraction of the switches actually run that were accepted.

        With a pre-screen this is the number that diagnoses the switching protocol, since the
        moves the pre-screen stops never reach the switch; without one it equals
        :attr:`acceptanceRate`.

        Returns
        -------
        float
            ``numAccepted / numSwitches`` of the titration manager; ``nan`` until the first switch
            has run.
        """
        return self.titration.switchAcceptanceRate

    def resetAcceptanceCounts(self) -> None:
        """
        Reset the attempted, switched and accepted move counters (:attr:`acceptanceRate`,
        :attr:`prescreenRate`, :attr:`switchAcceptanceRate`) to zero.

        Use to measure a phase's acceptance in isolation -- typically right after
        equilibration, before the production :meth:`runCpHMD`.
        """
        self.titration.resetCounts()

    # ----------------------------------------------------------------------
    # Top-level CpHMD driver
    # ----------------------------------------------------------------------
    def runCpHMD(self, iterations: int, mdStepsPerIteration: int, *,
                 record: bool = True) -> list:
        """
        Run the constant-pH protocol: alternate structural MD with titration sweeps.

        Each iteration propagates ``mdStepsPerIteration`` steps of equilibrium molecular
        dynamics (the structural-sampling integrator, index 0, with every atom mobile) and
        then runs one NCMC titration stage -- a full sweep in which every titratable site
        attempts to change state exactly once (see
        :meth:`~protonica.titration.TitrationManager.runNCMCStage`). With a log attached (via
        :meth:`openProtonationLog`) one record is appended per iteration, at the MD step and
        time that iteration reached; the NCMC switch does not advance that clock, so records
        land at ``mdStepsPerIteration``, ``2 * mdStepsPerIteration``, ...

        Before the first iteration the current protonation bookkeeping is pushed into the
        Context (:meth:`ProtonationController.pushCurrentState`), so the dynamics run with the
        charges of each site's ``currentState`` even if the ``System`` was parameterized in a
        different state. A Context that holds other states because something was loaded straight
        into it (``Context.setState``, ``Context.loadCheckpoint``) is overwritten likewise, with a
        warning; :meth:`loadState` and :meth:`loadCheckpoint` take the saved states over instead. MD
        reporters attached to :attr:`reporters` fire during the MD portion
        of each iteration, as for a plain :class:`~openmm.app.Simulation`. The solution pH is
        read from :attr:`pH` and held fixed across the run.

        Parameters
        ----------
        iterations : int
            Number of MD-then-titration iterations to run. Must be non-negative; ``0`` only
            synchronizes the Context and returns.
        mdStepsPerIteration : int
            Structural-MD steps to propagate before each titration sweep. Must be
            non-negative; ``0`` runs back-to-back titration sweeps with no MD between them.
        record : bool, default=True
            Whether each iteration's titration sweep appends a record to the attached log
            (ignored when no log is open). Pass ``False`` for equilibration iterations you do
            not want recorded.

        Returns
        -------
        list of int
            The protonation-state index of every site after the final iteration.

        Raises
        ------
        ValueError
            If ``iterations`` or ``mdStepsPerIteration`` is negative.
        AttributeError
            If the solution pH has not been set (:attr:`pH`).

        Notes
        -----
        Set positions and velocities (and optionally minimize) before calling, as for any
        OpenMM simulation. Open a protonation log first if you want the sampled states
        recorded; the log is not opened or closed here, so successive ``runCpHMD`` calls can
        append to a single log (e.g. across a pH schedule). Monitor :attr:`acceptanceRate`
        as the run proceeds -- move counts accumulate across calls until
        :meth:`resetAcceptanceCounts`.
        """
        if iterations < 0:
            raise ValueError(f"iterations must be non-negative, got {iterations}.")
        if mdStepsPerIteration < 0:
            raise ValueError(
                f"mdStepsPerIteration must be non-negative, got {mdStepsPerIteration}."
            )

        # Fail fast if pH is unset, rather than partway through the first acceptance test.
        self.pH                                          # noqa: B018 (reading it is the check)

        # Run the dynamics with each site's currentState charges: the Context may have been
        # parameterized in a different state (e.g. the force-field build state), so assert the
        # bookkeeping into it before propagating. Idempotent once the two already agree. If the
        # Context holds states that something else put there, the push is about to undo them, and
        # whoever loaded them straight into the Context is told so.
        outside = self.protonation.getStatesSetOutside()
        if outside is not None:
            warnings.warn(
                f"The Context holds the protonation states {outside}, which this simulation did "
                f"not put there (Context.setState, Context.loadCheckpoint or Context.reinitialize "
                f"was called on it). runCpHMD continues from the simulation's own states, "
                f"{self.protonation.getStateVector()}. To continue from the Context's, call "
                f"simulation.protonation.pullCurrentState() first, or load with "
                f"simulation.loadState() or simulation.loadCheckpoint(), which do. The same call "
                f"may have replaced the freeze mask and the variables of the switching propagator "
                f"(a Context reinitialized without preserveState=True has every atom mobile "
                f"again); check them, or put the mask back with protonica.integrator.setFrozenAtoms.",
                UserWarning, stacklevel=2)
        self.protonation.pushCurrentState()

        for _ in range(iterations):
            if mdStepsPerIteration:
                self.step(mdStepsPerIteration)
            self.titration.runNCMCStage(record=record)

        return self.protonation.getStateVector()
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

import struct
import itertools
import operator
import os
import random
import re
import secrets
import warnings
import weakref
from collections import Counter
from random import Random
from time import monotonic as _monotonic
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import numpy as np
from openmm.app import Simulation
import openmm as mm
from openmm import unit as u
from .titration_data import TitrationData, TitrationSite
from .protonation import ProtonationController
from .titration import TitrationManager, TitrationStatistics
from .moves import MoveSet
from .ncmc import NCMCEngine
from .prescreen import InherentPKaPrescreen
from .referenceenergies import (ReferenceEnergies, _SAME_TEMPERATURE, _disagreements,
                                _temperatureMismatch, findReferenceEnergies)
from .stateterms import attachStateDependentTerms
from .titration_data import hasStateDependentTerms
from .integrator import (selectFrozenAtoms, setFrozenAtoms, rebuildWithNCMCSwitch, steppedSwitchNeeded,
                         compoundRandomSeed, compoundForceGroups, seedAndersenThermostats,
                         seedBarostats,
                         compoundFromLangevin, followStructuralIntegrator, hasFreezeMask,
                         isOwnCompound, isOwnPropagator, refuseIntegratorInUse,
                         MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX,
                         NCMC_MOBILE_VARIABLE)
from .nonbondedexceptions import bindNonbondedExceptions
from .io import PROTONATION_LOG_FORMAT
from .offsets import GLOBAL_PREFIX, SITES_PARAMETER, ProtonationLambdas
from ._quantities import checkedCount, checkedPH as _checkedPH, inUnit
from ._platforms import inMixedPrecision
from .hybrid import HybridGBEngine

# The protonation globals get this value before a checkpoint of unknown layout is loaded. A global
# that still has it afterwards was not in the checkpoint (see CpHSimulation.loadCheckpoint). No
# protonation state and no lambda window uses this value.
_NOT_IN_CHECKPOINT = -1.0e30

# An OpenMM checkpoint begins with these bytes. They are followed by the name of the platform, the
# number of particles and every global parameter with its name. ContextImpl::createCheckpoint writes
# this layout, which is the same in OpenMM 8.2 to 8.5.
_CHECKPOINT_MAGIC = b"OpenMM Binary Checkpoint\n\x00"


# The opening and the closing tag of the integrator parameters in a serialized State. The element of
# a compound integrator contains one such element for each of its integrators.
_INTEGRATOR_PARAMETERS = re.compile(r"<IntegratorParameters\b[^>]*>")
_END_OF_THEM = "</IntegratorParameters>"


def _deserializedState(xml: str, compound: mm.CompoundIntegrator) -> mm.State:
    """
    Return the State in ``xml`` in a form that a Context with the integrator ``compound`` accepts.

    ``Simulation.saveState()`` also writes the parameters of the integrator, whatever its type.
    ``Context.setState()`` passes them to the integrator of its own Context, which raises an error
    if they come from another type of integrator. The parameters are left out in two cases:

    - The compound was built by this package. Its Langevin integrator has no such parameters. Those
      of its propagator are the program of the switch and the freeze mask. They belong to the
      simulation and not to the file, because another engine, or the same engine on another
      platform, runs another program.
    - The parameters were written by a single integrator, so the state comes from a plain
      simulation. They can be the variables of a ``CustomIntegrator`` or the chains of a
      ``NoseHooverIntegrator``, and they belong to that integrator.

    A compound that was assembled by the caller gets the parameters that another compound wrote.
    """
    tag = _INTEGRATOR_PARAMETERS.search(xml)
    if tag is not None and (isOwnCompound(compound) or "currentIntegrator=" not in tag.group()):
        end = tag.end() if tag.group().endswith("/>") else xml.rindex(_END_OF_THEM) + len(_END_OF_THEM)
        xml = xml[:tag.start()] + xml[end:]
    return mm.XmlSerializer.deserialize(xml)


def _readState(file: Any, compound: mm.CompoundIntegrator) -> mm.State:
    """
    Read the State from a file that ``saveState()`` wrote, for a simulation that runs ``compound``.

    The file is given by its name, as a path object or as an open file.
    """
    if isinstance(file, (str, os.PathLike)):
        shown = f"'{os.fspath(file)}'"
        with open(file, "rb") as handle:
            data = handle.read()
    elif callable(getattr(file, "read", None)):
        shown = repr(file)
        data = file.read()
    else:
        raise TypeError("A saved state must be given as a file name, a path object or an open file, not as "
                        f"{file!r}.")
    if isinstance(data, bytes):
        if data.startswith(_CHECKPOINT_MAGIC):
            raise ValueError(f"{shown} is a checkpoint and not a state. Load it with loadCheckpoint().")
        data = data.decode("utf-8", errors="replace")
    if "<State" in data and "</State>" not in data:
        # OpenMM reads such a file without an error and leaves out what is missing, for example the
        # velocities.
        raise ValueError(f"{shown} ends in the middle of the state. The file was probably not written or copied "
                         "completely.")
    try:
        state = _deserializedState(data, compound)
    except Exception as error:
        raise ValueError(f"{shown} does not contain a state from saveState() ({error}).") from None
    if not isinstance(state, mm.State):
        raise ValueError(f"{shown} contains a serialized {type(state).__name__} and not a state from saveState().")
    return state


def _contextParameters(system: mm.System) -> Optional[Set[str]]:
    """
    Return the names of the parameters that a Context of ``system`` has, or None if they cannot be
    determined.

    They are read from a temporary Context, because a force can define its own parameters. Examples
    are the pressure of a barostat and the parameters inside a ``CustomCVForce``. The Reference
    platform creates such a Context in a fraction of a second, even for a large system. If it cannot
    create one, the Context of the simulation itself will report the error.
    """
    try:
        context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    except Exception:
        return None
    return set(context.getParameters())


def _carriesStates(parameters: Mapping[str, float], what: str, lambdas: ProtonationLambdas, stacklevel: int) -> bool:
    """
    Return whether a saved state or checkpoint contains the protonation states of the sites of
    ``lambdas``.

    The states are looked up in its global ``parameters``. If there are none, the result is
    ``False``, and a warning is given if the simulation has titration sites. An error is raised if
    the states were written for other sites, or if a site is between two states. ``what`` is the
    word for the file in the messages. ``stacklevel`` is that of the warning, counted from the
    caller.
    """
    sites = lambdas.titrationSites
    own = lambdas.names()
    found = {name: value for name, value in parameters.items() if name.startswith(GLOBAL_PREFIX)}
    advice = ("Create the simulation with the same sites, in the same order, as the simulation that saved the "
              "file.")
    if not found:
        if own:
            held = [int(site.currentState) for site in sites]
            warnings.warn(
                f"The {what} contains no protonation states, because it was not saved by a constant-pH simulation "
                f"of these sites. The coordinates are loaded, and every site keeps its current state, {held}."
                + (" In an ordinary simulation of a System from createSystem(), every site is in state 0." if any(held) else
                   ""),
                UserWarning, stacklevel=stacklevel + 1)
        return False
    if set(found) != set(own):
        only_file = sorted(set(found) - set(own))
        missing = sorted(set(own) - set(found))
        raise ValueError(
            f"The {what} was written for other titration sites than those of this simulation: "
            + ", and ".join(part for part in (
                f"it contains {', '.join(only_file)}, which this simulation does not have"
                if only_file else "",
                f"it lacks {', '.join(missing)}" if missing else "") if part) + ". " + advice)
    saved_sites = parameters.get(SITES_PARAMETER)
    if saved_sites is not None and saved_sites != lambdas.identity():
        raise ValueError(
            f"The {what} was written for other titration sites than those of this simulation. Its protonation "
            "states have the same names, but they belong to other residues, or to the same residues in another "
            "order, and would be assigned to the wrong sites. " + advice)
    states = lambdas.decode(found)
    between = [index for index, state in enumerate(states) if state is None]
    if between:
        raise ValueError(
            f"In the {what}, " + ", and ".join(
                f"site {index}, {sites[index].label}, is between two protonation states ("
                + ", ".join(f"{name} = {found[name]:g}" for name in lambdas.siteNames(index))
                + ")" for index in between)
            + ". It was written in a lambda window of a calibration or during a switch, so it contains no "
            "protonation state from which a run can continue. To load it without changing the states of the "
            "sites, use the method of the base class, "
            f"openmm.app.Simulation.{'loadState' if what == 'state file' else 'loadCheckpoint'}(simulation, file).")
    return True


def _checkedState(file: Any, system: mm.System, lambdas: ProtonationLambdas, compound: mm.CompoundIntegrator,
                  parametersOfContext: Callable[[], Optional[Set[str]]], stacklevel: int) -> Tuple[mm.State, bool]:
    """
    Read a file that ``saveState()`` wrote and check that it fits the simulation, without loading
    anything.

    The simulation has the System ``system``, runs ``compound`` and has the sites of ``lambdas``.
    The function returns the State, and whether it contains the protonation states of the sites. The
    second value comes from :func:`_carriesStates`, with its warning and its errors.

    ``Context.setState()`` would stop halfway if the number of particles is different, or if no
    force of the System has one of the parameters. Both cases are refused here.
    ``parametersOfContext`` returns the names of the parameters that exist.
    """
    state = _readState(file, compound)
    try:
        particles = len(state.getPositions(asNumpy=True))
    except Exception:                                   # serialized without its positions
        particles = system.getNumParticles()
    if particles != system.getNumParticles():
        raise ValueError(f"The state file contains {particles} particles, but the System has "
                         f"{system.getNumParticles()}, so the file belongs to another system.")
    try:
        parameters = dict(state.getParameters())
    except Exception:                                   # serialized without its parameters
        parameters = {}
    foreign = {name for name in parameters if name != SITES_PARAMETER and not name.startswith(GLOBAL_PREFIX)}
    if foreign:
        there = parametersOfContext()
        unknown = sorted(foreign - there) if there is not None else []
        if unknown:
            raise ValueError(
                f"The state file contains {', '.join(unknown)}, which no force of the System has. "
                "MonteCarloPressure belongs to a barostat, and the parameter of a restraint has the name that "
                "you gave it. Add the force to the System. If the force was only used for the equilibration, you "
                "can also delete the name from the <Parameters> of the file.")
    return state, _carriesStates(parameters, "state file", lambdas, stacklevel + 1)


def _checkpointParameters(data: bytes) -> Optional[Dict[str, float]]:
    """
    Return the global parameters of a checkpoint, read from its header without loading it.

    The result is ``None`` if the header does not have the layout that OpenMM writes. A later
    version of OpenMM may change this layout. The caller then has to load the checkpoint to see what
    it contains.

    Reading the header first makes it possible to refuse a checkpoint for other titration sites
    without any change to the Context. Loading it would permanently add the parameters that this
    Context does not have.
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


def _checkKinds(system: Any, titrationSites: Any, platform: Any) -> None:
    """Refuse arguments of the wrong type, as a script that was written for OpenMM's ``Simulation``
    may pass them."""
    if isinstance(titrationSites, mm.Platform):
        raise TypeError("The fourth argument of CpHSimulation must be the titration sites from "
                        "modeller.getTitrationSites(). Pass the platform with the keyword platform=.")
    if not isinstance(system, mm.System):
        raise TypeError(f"system must be an openmm.System, not {system!r}."
                        + (" Use XmlSerializer.deserialize(open(file).read()) to read one from a file." if isinstance(system, str) else
                           ""))
    if platform is not None and not isinstance(platform, mm.Platform):
        raise TypeError(f"platform must be an openmm.Platform, not {platform!r}."
                        + (f" Use Platform.getPlatformByName({platform!r})." if isinstance(platform, str) else ""))


def _checkedEngine(engine: Any) -> Any:
    """Return the given engine, or ``NCMCEngine()`` if it is ``None``.

    Anything else is refused before the System is changed. A script may, for example, have the name
    of an engine (``"hybrid"``) in a variable called ``engine``.
    """
    if engine is None:
        return NCMCEngine()
    if not isinstance(engine, (NCMCEngine, HybridGBEngine)):
        raise TypeError(f"engine must be an NCMCEngine or a HybridGBEngine, not {engine!r}.")
    return engine


def _checkedReferenceEnergies(value: Any) -> Optional[ReferenceEnergies]:
    """
    Return the table for the argument ``referenceEnergies``, or ``None`` if none was given.

    The argument is a table or the path of a file with a table. A mapping is refused, because it
    could mean two things. If it were read as energies by residue, the two blocks of a file would
    become two residues. If it were read as the content of a file, energies by residue would not be
    a valid table.
    """
    if value is None or isinstance(value, ReferenceEnergies):
        return value
    if isinstance(value, (str, os.PathLike)):
        return ReferenceEnergies.load(value)
    if isinstance(value, Mapping):
        raise TypeError(
            "referenceEnergies must be a ReferenceEnergies or the path of a file, not a mapping. Use "
            'ReferenceEnergies.fromDict() for a mapping with the "metadata" and "residues" blocks of a file, and '
            "ReferenceEnergies({...}) for a mapping from residues to energies.")
    raise TypeError(f"referenceEnergies must be a ReferenceEnergies, the path of a file or None, "
                    f"got {type(value).__name__}.")


def _checkCompound(compound: mm.CompoundIntegrator, holdsAtoms: bool) -> None:
    """
    Refuse a compound integrator that cannot run a simulation, before anything is changed.

    Parameters
    ----------
    compound : openmm.CompoundIntegrator
        The compound integrator that was passed.
    holdsAtoms : bool
        Whether the switches hold atoms fixed. This is the case if ``freeze`` of the engine selects
        atoms and there is a topology in which to find them.

    Raises
    ------
    ValueError
        If the compound does not contain two integrators, or if its propagator cannot hold atoms
        fixed when it has to. The error is also raised if a compound that was assembled by the
        caller already belongs to another simulation.
    """
    count = compound.getNumIntegrators()
    if count != 2:
        raise ValueError(
            f"integrator is a CompoundIntegrator with {count} integrator{'s' if count != 1 else ''}, but "
            "CpHSimulation needs one with two: the integrator of the dynamics (index 0) and the propagator of "
            "the titration switches (index 1). createCpHMDIntegrator() returns such an integrator. You can also "
            "pass only the LangevinMiddleIntegrator of the dynamics.")
    propagator = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    if holdsAtoms and not hasFreezeMask(propagator):
        raise ValueError(
            "The propagator of the titration switches (index 1 of the CompoundIntegrator that was passed, a "
            f"{type(propagator).__name__}) cannot keep atoms fixed, as the freeze= setting of the engine "
            f"requires, because it has no per-atom variable {NCMC_MOBILE_VARIABLE!r}. Use "
            "createCpHMDIntegrator(), whose propagator has this variable, or NCMCEngine(freeze=None), which "
            "keeps no atoms fixed.")
    if not isOwnCompound(compound):              # a compound from this package is replaced by a new one
        refuseIntegratorInUse(compound)


def _checkFreezeAgainstConstraints(freeze, system, topology, titrationSites):
    """
    Refuse a constraint between an atom that is fixed during a switch and an atom that moves.

    To keep the distance, the constraint would also move the fixed atom. The size of this movement
    depends on the path of the switch, so a switch that is run backwards would not return to its
    start. ``"solute"`` has no such pair, because it holds every atom fixed that is not water.
    ``"titratable"`` holds whole residues fixed. The bonds between these residues and their
    neighbors are constraints with ``AllBonds`` and ``HAngles``.

    Raises
    ------
    ValueError
        If there is such a constraint.
    """
    if topology is None or freeze != "titratable":
        return
    fixed = selectFrozenAtoms(topology, freeze, titrationSites=titrationSites)
    for index in range(system.getNumConstraints()):
        first, second, _ = system.getConstraintParameters(index)
        if (first in fixed) != (second in fixed):
            atoms = list(topology.atoms())
            held, moving = (atoms[atom] for atom in ((first, second) if first in fixed else (second, first)))
            raise ValueError(
                "An engine with freeze='titratable' keeps the residues of the sites fixed while the other atoms "
                "move. A constraint of the System connects one of these residues to an atom that moves "
                f"({held.name} of {held.residue.name} {held.residue.id} and {moving.name} of "
                f"{moving.residue.name} {moving.residue.id}). The constraint would be violated, and a switch "
                "could not be reversed. Create the System with constraints=HBonds, or keep the whole solute "
                "fixed (freeze='solute'), or keep nothing fixed (freeze=None, for moves of single sites).")


def _refuseUsedSystem(system) -> None:
    """
    Refuse a System that was prepared for another simulation.

    The sites of the other simulation, their states and the global parameters that select them were
    written into the forces of the System. They are also in every copy that was made of it since
    then.

    Raises
    ------
    ValueError
        If the System was prepared for another simulation.
    """
    for force in system.getForces():
        if not hasattr(force, "getNumGlobalParameters"):
            continue
        names = [force.getGlobalParameterName(i) for i in range(force.getNumGlobalParameters())]
        if any(name == SITES_PARAMETER or name.startswith(GLOBAL_PREFIX) for name in names):
            raise ValueError(
                "This System belongs to another simulation, which has already added its titration sites to it. A "
                "System can only be used for one simulation. This also applies to a copy that was made of it "
                "afterwards. Call createSystem() again.")


def _refuseOtherCharges(system, titrationSites) -> None:
    """
    Refuse a System in which a second force contains charges of the titration sites.

    A simulation switches the parameters of the first ``NonbondedForce`` of the System. A
    Generalized Born force, or a second nonbonded force, would keep the parameters of the states in
    which the System was built. The energy of every other state would then be wrong.

    Raises
    ------
    NotImplementedError
        If there is such a force.
    """
    atoms = {atom.index for site in titrationSites for state in site.protonationStates for atom in state.atoms}
    switched = False
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            if not switched:
                switched = True                          # the simulation switches this force
                continue
            columns = (0, 2)                             # charge and epsilon, from (charge, sigma, epsilon)
        elif isinstance(force, mm.GBSAOBCForce):
            columns = (0,)
        elif isinstance(force, (mm.CustomGBForce, mm.CustomNonbondedForce)):
            columns = [i for i in range(force.getNumPerParticleParameters())
                       if force.getPerParticleParameterName(i).lower() in ("charge", "q")]
        else:
            continue
        values = (force.getParticleParameters(atom)[column] for atom in atoms for column in columns)
        if any(getattr(value, "_value", value) != 0 for value in values):
            implicit = isinstance(force, (mm.GBSAOBCForce, mm.CustomGBForce))
            raise NotImplementedError(
                f"The System has a {type(force).__name__} that contains charges of the titration sites, in "
                "addition to its NonbondedForce. A simulation only switches the NonbondedForce, so this force "
                "would keep the original protonation states. "
                + ("Implicit solvent is not supported. Remove its file from the force field, and solvate the "
                   "structure in explicit water." if implicit else
                   "Put the charges and Lennard-Jones parameters of the sites into one NonbondedForce."))


def _checkFreezeAgainstMoveSet(freeze, moveSet):
    """Refuse ``freeze=None`` if the move set can propose a transfer that depends on the geometry.

    NCMC itself does not need fixed atoms, because the switch is a deterministic, volume-preserving
    and time-reversible map for every freeze selection (see
    :func:`protonica.integrator.selectFrozenAtoms`). They are needed for the proposal. The MoveSet
    pairs two sites for a proton transfer by the minimum distance between their titrating hydrogens.
    The probability of a pair cancels between the forward and the reverse move only if the neighbor
    graph is the same at both ends of the switch. If nothing is frozen, the titrating hydrogens move
    while the charges change, and the graph changes with them. The probability then no longer
    cancels, and ``log_q`` of PairTransferMove has no term for this.

    ``freeze=None`` is therefore allowed exactly when no transfer can be proposed. This function
    finds the error early, by checking the move set that was passed to the constructor. The
    guarantee comes from :meth:`~protonica.titration.TitrationManager.runNCMCStage`, which checks
    the proposals themselves. It also finds a ``pairProbability`` that was changed later, and it
    covers a move set that was written by the user.

    Raises
    ------
    ValueError
        If ``freeze`` is ``None`` and the move set is known to pair sites.
    """
    if freeze is not None:
        return
    # A move set that was written by the user may not have a pairProbability. It cannot be checked
    # here, but runNCMCStage finds the error at the first sweep.
    pairProbability = getattr(moveSet, "pairProbability", 0.0)               # None means MoveSet(), which pairs no sites
    if pairProbability:
        raise ValueError(
            f"This move set proposes proton transfers (pairProbability={pairProbability}), but the engine keeps "
            "nothing fixed during a switch (freeze=None, which is also the default without an engine). The sites "
            "are paired by the distance of their titrating hydrogens. If these move during the switch, the "
            "probability of a pair no longer cancels between the forward and the reverse move. For transfers, "
            "use an engine with freeze='titratable', which keeps only the residues of the sites fixed. For moves "
            "of single sites, leave out the move set or its pairProbability."
        )


def _checkSitesAgainstTopology(topology, titrationSites) -> None:
    """Refuse titration sites that do not belong to the topology.

    A site contains the index of its residue. For each atom of its states it also contains the name
    of the atom and its index in the structure for which the site was created. Each of these must be
    the atom with that name in the residue with that index. The residue must not contain any other
    atom, because the states of a site name every atom of its residue.

    Sites do not fit if the structure was changed after they were taken. Examples are solvent,
    hydrogens or a membrane that were inserted in front of their atoms, or atoms that were deleted.
    The sites of a similar residue do not fit either, for example those of the same residue at a
    chain end, which has other atoms. A simulation with such sites would switch the charges of other
    atoms, or an atom would keep the charge of another residue template. There would be no error
    message.

    Raises
    ------
    ValueError
        If the residue index of a site does not exist in the topology, or if an atom of one of its
        states is not the atom with that name in that residue. The error is also raised if the
        residue contains an atom that no state of the site names, or two atoms with the same name.
        The same applies if a state names an atom twice.
    """
    residues = list(topology.residues())
    advice = ("A site contains the indices of its atoms from the time when it was created. Take the sites after "
              "the last change to the structure (modeller.getTitrationSites()), and pass the topology of the "
              "same modeller (modeller.topology).")
    for site in titrationSites:
        index = site.residueIndex
        if not _isWholeNumber(index) or not 0 <= index < len(residues):
            raise ValueError(
                f"The titration site {site.residueName} belongs to the residue with index {index!r}, but the "
                f"topology has only {len(residues)} residues. {advice}")
        residue = residues[index]
        fits = (f"The titration site {site.residueName} of the residue with index {index} does not fit the "
                f"topology")
        held: Dict[str, int] = {}
        for atom in residue.atoms():
            if atom.name in held:
                raise ValueError(
                    f"{fits}. This residue of the topology ({residue.name} {residue.id}) has two atoms with the "
                    f"name {atom.name!r}, but a site finds its atoms by their names.")
            held[atom.name] = atom.index
        named = set()
        for number, state in enumerate(site.protonationStates):
            twice = sorted(name for name, count in Counter(atom.name for atom in state.atoms).items()
                           if count > 1)
            if twice:
                raise ValueError(
                    f"State {number} of the titration site {site.residueName} (residue index {index}) contains "
                    f"the atoms {twice} more than once. A state must give one charge for each atom of its residue.")
            for atom in state.atoms:
                named.add(atom.name)
                if not _isWholeNumber(atom.index) or held.get(atom.name) != atom.index:
                    has = "has no index" if atom.index is None else f"has the index {atom.index!r}"
                    there = ((f"has this atom at index {held[atom.name]}" if atom.name in held else
                                "has no atom with this name"))
                    raise ValueError(
                        f"{fits}. Its atom {atom.name!r} {has}, but this residue of the topology ({residue.name} "
                        f"{residue.id}) {there}. {advice}")
        unnamed = [name for name in held if name not in named]
        if unnamed:
            raise ValueError(
                f"{fits}. This residue of the topology ({residue.name} {residue.id}) has the atoms {unnamed}, "
                "which are not in the states of the site. The states of a site must list all atoms of its "
                f"residue, even those that are the same in every state. {advice}")


# The titration sites that belong to simulations. They are stored by identity, because a site is not
# hashable. An entry is removed together with its site.
_TAKEN: Dict[int, "weakref.ref[Any]"] = {}


def _refuseTakenSites(titrationSites) -> None:
    """
    Refuse a titration site that belongs to another simulation.

    The moves of one simulation would change the states with which the other one calculates. The
    sites of a simulation that no longer exists are refused as well. They are still in the states in
    which it left them, and a script cannot control when exactly a simulation is deleted.
    """
    for site in titrationSites:
        taken = _TAKEN.get(id(site))
        if taken is not None and taken() is site:
            raise ValueError(
                f"The titration site {site.label} belongs to another simulation, whose moves change its state. "
                "Every simulation needs its own sites. modeller.getTitrationSites() returns new sites at every "
                "call. Other sites can be copied with copy.deepcopy(sites).")


def _takeSites(titrationSites) -> None:
    """Record that these titration sites belong to a simulation now (see :func:`_refuseTakenSites`)."""
    for site in titrationSites:
        # Both names are bound to the function, because the names of the module no longer exist when
        # the interpreter ends.
        _TAKEN[id(site)] = weakref.ref(site, lambda gone, key=id(site), taken=_TAKEN: taken.pop(key, None))


def _isWholeNumber(value: Any) -> bool:
    """Return whether ``value`` is an integer, as an index of a topology is. A bool is not accepted."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _switchOnDevice(compoundIntegrator, titrationSites, driver, thermostat=False, virtualSites=False,
                    system=None, structural=None):
    """Return the compound integrator for the simulation, with the switching program in its
    propagator.

    The program is unrolled for one value of ``stepsPerSegment`` and contains one compute step for
    each global parameter that is switched. It cannot be built together with the integrator of the
    caller, because the sites and the protocol are known only here. It is therefore built here,
    before the ``Context`` is created. Every switch then runs on the device, and the caller does not
    have to ask for it.

    A compound integrator that was not built by this package cannot be reproduced faithfully. It is
    returned unchanged, and its switches are driven segment by segment from Python.

    ``virtualSites`` is set for a System with virtual sites on a platform that places them only at
    the end of a call (see :func:`~protonica.integrator.steppedSwitchNeeded`). The program then
    makes one propagation step per call, so that no force is evaluated at virtual sites that OpenMM
    has not placed yet. ``structural`` is the integrator of the script, if the compound was created
    from one. This integrator is then the one that runs.
    """
    rebuilt = rebuildWithNCMCSwitch(compoundIntegrator, titrationSites,
                                    driver.propagationKernel.stepsPerSegment,
                                    thermostat=thermostat,
                                    segmentOrder=driver.propagationKernel.segmentOrder,
                                    virtualSites=virtualSites, system=system, structural=structural)
    return compoundIntegrator if rebuilt is None else rebuilt


def _holdFixed(compoundIntegrator: mm.CompoundIntegrator, atoms: Optional[Iterable[int]], system: mm.System) -> None:
    """Set ``atoms`` as the fixed atoms of the switching propagator, if it supports this. ``None``
    changes nothing."""
    propagator = compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    if atoms is not None and hasFreezeMask(propagator):
        setFrozenAtoms(propagator, atoms, system.getNumParticles())


def _compoundTemperature(compoundIntegrator: mm.CompoundIntegrator) -> u.Quantity:
    """
    Return the temperature of a simulation, which is that of the integrator of its dynamics.

    Raises
    ------
    RuntimeError
        If this integrator has no temperature, like the ``VerletIntegrator``. The acceptance of a
        move needs it.
    ValueError
        If the integrator of the switches also has a temperature, and it is a different one. In a
        constant-pH compound this integrator conserves the energy and has no temperature.
    """
    try:
        temperature = compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).getTemperature()
    except AttributeError:
        raise RuntimeError("Molecular dynamics integrator for structural sampling must expose "
                           "getTemperature().") from None
    try:
        switching = compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX).getTemperature()
    except AttributeError:
        return temperature
    if switching != temperature:
        raise ValueError("The temperature for the propagation integrator does not match the "
                         "temperature for the structural sampling integrator.")
    return temperature


def _checkedInterval(value: Any, name: str = "titrationInterval") -> int:
    """Return a number of MD steps between two events as an integer, or raise an error if it is less
    than one."""
    return checkedCount(value, name, least=1, of=" of MD steps",
                        hint=". For sweeps without dynamics between them, call titrate()")


def _checkedSaveTarget(file: Any, name: str, nothing: Any) -> Any:
    """
    Check that ``saveCheckpoint()`` or ``saveState()`` can write to ``file``, and return it.

    The file is given by its name, as a path object or as an object with ``write()``. A path object
    is returned as its name. ``nothing`` is empty data of the type that the method writes. This is
    ``b""`` for a checkpoint, which is binary, and ``""`` for a state, which is text.

    The check is made before a run that writes only at its end. The methods of the base class would
    find the error only then, when the run is finished and there is nothing from which to continue
    it.
    """
    if file is None:
        return None
    if isinstance(file, os.PathLike):
        file = os.fspath(file)
    if isinstance(file, str):
        if not os.path.basename(file):
            raise ValueError(f"{name} is {file!r}, which is not a valid file name.")
        if os.path.isdir(file):
            raise IsADirectoryError(f"{name} is '{file}', which is a directory.")
        # Find the directory in the same way as the operating system. If '..' follows a symbolic
        # link, it is the directory above the target of the link, and not the one that contains the
        # link.
        try:
            directory = os.path.realpath(os.path.dirname(file) or os.curdir)
        except ValueError as error:                        # not a possible name for a directory
            raise ValueError(f"{name} is {file!r}, which is not a valid file name ({error}).") from None
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"{name} is '{file}', but the directory '{directory}' does not exist.")
        if not os.access(directory, os.W_OK | os.X_OK):    # creating a file needs both permissions
            raise PermissionError(f"{name} is '{file}', but the directory '{directory}' is not writable.")
        # The rest is tested on the file system, in the same way as the file will be written.
        # OpenMM's safesave writes to a temporary file beside it, '<file>.<number>.tmp', and then
        # renames it. A name that is too long for this, or that the file system does not accept, is
        # found here. ``probe`` is the temporary file as long as this call has to remove it. It is
        # set before the file is created, so that the file does not stay behind if an interrupt
        # comes right after its creation.
        probe = None
        try:
            for number in itertools.count():
                candidate = f"{file}.{number}.tmp"
                if os.path.lexists(candidate):             # from another process, or left over from an earlier run
                    continue
                try:
                    probe = candidate
                    with open(candidate, "x"):
                        pass
                except FileExistsError:                    # another process created it first, so it stays
                    probe = None
                    continue
                os.remove(candidate)
                probe = None
                break
        except ValueError as error:                        # not a possible name for a file
            raise ValueError(f"{name} is {file!r}, which is not a valid file name ({error}).") from None
        except OSError as error:
            raise OSError(error.errno, f"{name} is '{file}', but the temporary file next to it cannot be written "
                                       f"('{file}.{number}.tmp': {error.strerror})") from None
        finally:
            if probe is not None:                          # interrupted, with or without the file created
                try:
                    os.remove(probe)
                except (OSError, ValueError):              # the file does not exist, or its name is not possible
                    pass
        return file
    if not callable(getattr(file, "write", None)):
        raise TypeError(f"{name} must be a file name or an open file, not {file!r}.")
    # Test an open file by writing empty data to it. A file that is closed or was opened for reading
    # refuses this in the same way as the real data. So does a file of the wrong type (text for a
    # checkpoint, binary for a state).
    kind = "bytes" if isinstance(nothing, bytes) else "text"
    try:
        file.write(nothing)
    except TypeError:
        raise TypeError(f"{name} must be a file that accepts {kind}, because this is what is written to it, but "
                        f"{file!r} does not.") from None
    except (OSError, ValueError) as error:
        raise ValueError(f"{name} cannot be written to ({error}): {file!r}.") from None
    return file


def _directoryEntry(name: str) -> str:
    """Return the directory entry to which a file name refers. It is the same for every name of this
    entry.

    A file that is written under another name and then renamed takes the place of this entry."""
    directory = os.path.realpath(os.path.dirname(name) or os.curdir)
    return os.path.join(directory, os.path.basename(name))


def _savedInOnePlace(first: Any, second: Any) -> bool:
    """
    Return whether two files from :func:`_checkedSaveTarget` are the same, so that the data in one
    of them would be lost.

    A file that is given by its name is written under a temporary name and then renamed. This
    replaces the entry in the directory, and not the content of the file that was there. A symbolic
    link is replaced as well. Two files are therefore the same in these cases:

    * Two names are the same entry of the same directory. Two links to one file are different, and
      both files are complete afterwards.
    * A name and an open file are the same if the entry is the open file itself. The renaming would
      leave the open file without a name, and the data written to it would be in no file.
    * Two open files are the same if they are open on the same file.

    An object without a file of the operating system, such as a ``BytesIO``, is never the same as
    another file.
    """
    def status(file: Any) -> Any:
        try:
            return os.lstat(file) if isinstance(file, str) else os.fstat(file.fileno())
        except (AttributeError, OSError, TypeError, ValueError):    # the file does not exist yet, or the object has no file
            return None

    if first is None or second is None:
        return False
    if isinstance(first, str) and isinstance(second, str):
        return _directoryEntry(first) == _directoryEntry(second)
    one, other = status(first), status(second)
    return one is not None and other is not None and os.path.samestat(one, other)


def _checkedClockTime(time: Any, checkpointFile: Any, stateFile: Any, checkpointInterval: Any
                      ) -> Tuple[float, Optional[float], Any, Any]:
    """
    Check the arguments of ``runForClockTime()`` before anything runs, and return them in the form
    in which they are used.

    Both the simulation and the replica exchange have this method. The two times are returned in
    seconds, with ``None`` for a ``checkpointInterval`` that was not given. The two files are
    returned as :func:`_checkedSaveTarget` returns them.
    """
    seconds = 3600.0 * inUnit(time, "hour", "time")
    every = inUnit(checkpointInterval, "hour", "checkpointInterval", optional=True)
    if not seconds >= 0.0:                                 # a negative time or NaN
        raise ValueError(f"time must be a duration of zero or more, not {time!r}.")
    if every is not None:
        every *= 3600.0
        if not every > 0.0:
            raise ValueError(f"checkpointInterval must be a duration above zero, not {checkpointInterval!r}.")
    checkpointFile = _checkedSaveTarget(checkpointFile, "checkpointFile", b"")
    stateFile = _checkedSaveTarget(stateFile, "stateFile", "")
    for name, file in (("checkpointFile", checkpointFile), ("stateFile", stateFile)):
        if every is not None and file is not None and not isinstance(file, str):
            raise ValueError(f"With checkpointInterval=, {name} must be a file name and not an open file. Every "
                             "save would be added to the end of an open file, and loading it would return the "
                             "first and oldest one.")
    if _savedInOnePlace(checkpointFile, stateFile):
        if isinstance(checkpointFile, str) and isinstance(stateFile, str):
            raise ValueError(f"checkpointFile and stateFile are the same file, '{stateFile}'. The state would "
                             "overwrite the checkpoint.")
        raise ValueError(f"checkpointFile and stateFile are the same file ({checkpointFile!r} and {stateFile!r}). "
                         "One would overwrite the other.")
    return seconds, every, checkpointFile, stateFile


#: Arguments of the constructor for which a simulation has no attribute of the same name. Each text
#: says what a script that assigns one of them may need instead.
_GIVEN_TO_THE_CONSTRUCTOR = {
    "referenceEnergies": "Use setReferenceEnergy() to change one energy, and getReferenceEnergies() to get all "
                         "of them.",
    "moveSet": "The simulation always uses the move set that it was created with.",
    "prescreen": "The simulation always uses the pre-screen that it was created with.",
    "platform": "The simulation stays on the platform that it was created on.",
    "platformProperties": "The simulation keeps the platform properties that it was created with.",
    "state": "Use loadState() to load a saved state.",
}


def _runsInSinglePrecision(context: mm.Context) -> bool:
    """
    Return whether a Context computes in single precision.

    CUDA, HIP and OpenCL do this on request. The CPU and Reference platforms offer no choice. It is
    an error to ask them for the value of a property that they do not have, so the names of the
    properties are checked first.
    """
    platform = context.getPlatform()
    return ("Precision" in platform.getPropertyNames()
            and platform.getPropertyValue(context, "Precision") == "single")


def _resolveSeed(seed: Optional[int]) -> int:
    """Check the given seed and return it, or draw a new one if ``seed`` is ``None``.

    A seed that is drawn here has 48 bits. This is long enough that two runs do not draw the same
    seed. It is also short enough to be copied from the output of a job into ``seed=`` and to pass
    through JSON without damage.
    """
    if seed is None:
        return secrets.randbits(48)
    refusal = TypeError(f"seed must be a whole number, or None for a random seed, not {seed!r}.")
    if isinstance(seed, bool):
        raise refusal
    try:
        seed = operator.index(seed)
    except TypeError:
        raise refusal from None
    if seed < 0:
        raise ValueError(f"seed must be zero or larger, not {seed}.")
    return seed


def _seedStreams(seed: int) -> Tuple[Random, int]:
    """Derive the generator of the Monte Carlo decisions and the random number seed of the dynamics
    from ``seed``.

    The seed of the dynamics is below -2**30, which distinguishes it from a seed that a script has
    set (:func:`~protonica.integrator.isDerivedSeed`). For OpenMM it is a normal seed. Only 0 is
    special, because OpenMM then draws a seed itself.

    The two come from separate children of one ``numpy.random.SeedSequence``. They do not repeat
    each other's numbers, and two seeds that differ in one bit give unrelated streams.
    """
    decisions, dynamics = np.random.SeedSequence(seed).spawn(2)
    words = decisions.generate_state(4)                       # 128 bits, as 32-bit words
    generator = Random(sum(int(word) << (32 * i) for i, word in enumerate(words)))
    return generator, -2**30 - 1 - int(dynamics.generate_state(1)[0]) % (2**30 - 1)


class CpHSimulation(Simulation):
    """
    Constant-pH molecular dynamics simulation, based on :class:`openmm.app.Simulation`.

    A ``CpHSimulation`` combines ordinary molecular dynamics (MD) with semi-grand-canonical sampling
    of the protonation states. Between blocks of MD it makes titration sweeps, which protonate and
    deprotonate the titratable sites at a fixed solution pH. Four methods run a simulation:

    * :meth:`~openmm.app.Simulation.step` runs MD, as in OpenMM, and never titrates.
    * :meth:`titrate` makes one titration sweep, in which every site attempts one change of state.
    * :meth:`run` alternates the two. A sweep follows whenever the step count reaches a multiple of
      :attr:`titrationInterval`.
    * :meth:`runForClockTime` does the same as :meth:`run` for a given wall-clock time.

    Typical use::

        integrator = LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 2*femtoseconds)
        simulation = CpHSimulation(topology, system, integrator, titrationSites, pH=7.0,
                                   titrationInterval=500, platform=platform)
        simulation.context.setPositions(positions)
        simulation.minimizeEnergy()              # optional, as for any Simulation
        simulation.context.setVelocitiesToTemperature(simulation.temperature)
        simulation.reporters.append(ProtonationReporter("states.pro", 500))
        simulation.run(500_000)                  # a titration sweep every 500 steps

    A simulation has three important parts, each with its own task:

    * ``protonation`` is the :class:`~protonica.protonation.ProtonationController`. It writes the
      parameters of the protonation states into the Context.
    * ``titration`` is the :class:`~protonica.titration.TitrationManager`. It proposes the NCMC
      titration moves and accepts or rejects them by the Monte Carlo criterion.
    * ``nonbondedForce`` is the ``NonbondedForce`` of the System. The switching protocol
      interpolates its per-particle parameters and its scaled 1-4 parameters.

    The reporters in ``reporters`` write during the dynamics, as in a plain
    :class:`~openmm.app.Simulation`. If a report and a sweep fall on the same step, the report comes
    first. To record the protonation states, use a
    :class:`~protonica.reporters.ProtonationReporter`, which writes a crash-safe log. A trajectory
    file contains neither the pH nor the protonation states of its frames. To record them for every
    frame, wrap the reporter of the trajectory in a :class:`~protonica.reporters.FrameLogReporter`.
    It writes them to a file beside the trajectory.
    """

    def __init__(self, topology, system, integrator, titrationSites, *,
                 pH: Optional[float] = None,
                 titrationInterval: int = 500,
                 engine: Any = None,
                 moveSet: Optional[MoveSet] = None,
                 prescreen: Optional[InherentPKaPrescreen] = None,
                 referenceEnergies: Union[ReferenceEnergies, str, os.PathLike, None] = None,
                 seed: Optional[int] = None,
                 platform=None,
                 platformProperties=None,
                 state: Any = None) -> None:
        """
        Create a constant-pH simulation.

        Parameters
        ----------
        topology : app.Topology
            The topology of the system.
        system : openmm.System
            The System with its forces, parameters and constraints.
        integrator : openmm.LangevinMiddleIntegrator or openmm.CompoundIntegrator
            The integrator of the structural dynamics. This is normally a
            ``LangevinMiddleIntegrator``, created as in any OpenMM script. The simulation puts it
            into a compound integrator (:attr:`compoundIntegrator`), together with the propagator of
            the switches. The propagator takes over the step size, constraint tolerance, force
            groups and random number seed of the given integrator.

            The script can still change this integrator later, as in OpenMM. It is also available as
            the attribute ``integrator``. A new temperature, friction, step size or constraint
            tolerance applies to the dynamics from the next step and to the titration from the next
            sweep. The force groups have to be set before the simulation is created, because the
            program of the switches is written for them. An integrator can be used for one
            simulation only.

            A random number seed that is set on the integrator (``setRandomNumberSeed``) is also
            given to the forces that draw random numbers. An ``AndersenThermostat`` of the System
            always gets it, because the two cannot be seeded separately
            (:func:`~protonica.integrator.compoundRandomSeed`). A barostat gets it if it has no
            seed. The seed stays on these forces, so a copy of the System that is made afterwards
            passes it on to another simulation. If no seed is set on the integrator, the one derived
            from ``seed`` is used.

            A ``CompoundIntegrator`` is also accepted. It must contain exactly two integrators, with
            the one of the structural dynamics at index 0 and the propagator of the NCMC segments at
            index 1. There are two cases:

            * A compound from :func:`~protonica.integrator.createCpHMDIntegrator` is rebuilt with
              the same settings. Its propagator then contains the whole switching segment, and the
              switch runs on the device (see :func:`~protonica.integrator.rebuildWithNCMCSwitch`).
              The rebuilt compound is bound to the ``Context`` and available as
              :attr:`compoundIntegrator`. The object that was passed is not the integrator in use. A
              random number seed on one of its integrators counts for both, and two different seeds
              are refused. The force groups of its structural integrator are also used for the
              propagator (:func:`~protonica.integrator.compoundForceGroups`).
            * A compound that was assembled by the caller is used without changes, including its
              seeds and force groups. It can be used for one simulation only. Its switches are
              driven segment by segment from Python. To hold atoms fixed (``freeze`` of the engine),
              its propagator needs the per-atom variable ``mobile``, which multiplies everything
              that moves an atom.
        titrationSites : list of TitrationSite
            The titration sites, as returned by
            :meth:`~protonica.modeller.CpHModeller.getTitrationSites`. They must belong to
            ``topology``, because a site contains the indices of its atoms. This is not checked if
            ``topology`` is ``None``. Get the sites after the last change to the structure, and the
            topology at the same time. The states of a site must name every atom of its residue,
            including the atoms that are the same in all states. This also applies to a site that
            the user creates without the modeller.

            The simulation takes over the sites, and its moves change their states. Every other
            simulation needs new sites, even if it is created later. ``getTitrationSites()`` returns
            new ones at every call. An empty list is accepted with a :class:`UserWarning`. All
            arguments after this one must be passed by keyword.
        pH : float, optional
            The solution pH at which the titration moves are accepted or rejected (:attr:`pH`). It
            can also be assigned later, before the first sweep. A pH replica exchange assigns it
            itself.
        titrationInterval : int, default=500
            The number of MD steps between two titration sweeps of :meth:`run`
            (:attr:`titrationInterval`). A sweep is made whenever the step count of the simulation
            reaches a multiple of this number. With a step size of 2 fs, the default gives one sweep
            per picosecond.
        engine : NCMCEngine or HybridGBEngine, optional
            The engine that carries out the titration moves. An :class:`~protonica.ncmc.NCMCEngine`
            defines the length of the nonequilibrium switch, the atoms that are held fixed during
            the switch and the treatment of the velocities after a rejection. ``None`` (the default)
            means ``NCMCEngine()``, with 400 perturbation steps of 50 MD steps each, in which every
            atom moves. An engine that holds no atoms fixed (``freeze=None``) is refused if the
            ``moveSet`` proposes proton transfers. The titrating hydrogens would move during the
            switch, and the pairing probability would no longer cancel between the forward and the
            reverse move.

            The legacy :class:`~protonica.hybrid.HybridGBEngine` uses the hybrid
            explicit/implicit-solvent scheme of Amber instead (see :mod:`protonica.hybrid`). Each
            move is accepted or rejected by the change in the Generalized Born energy of the solute,
            without its explicit solvent. Only an accepted move changes the explicit system. This
            engine needs ``topology``. The engine of a simulation is available as :attr:`engine`.
        moveSet : MoveSet, optional
            The moves of a titration sweep (:class:`~protonica.moves.MoveSet`). ``None`` (the
            default) means ``MoveSet()``, in which every site attempts its own move. With
            ``MoveSet(pairProbability=0.25)`` neighboring sites attempt a proton transfer between
            each other with this probability. This needs an engine that holds the sites fixed during
            a switch (``NCMCEngine(freeze="titratable")``). The move set is passed on to
            :class:`TitrationManager`.
        prescreen : InherentPKaPrescreen, optional
            Pre-screen every titration move with its inherent pKa before the switch is run. This is
            the two-step scheme of Chen and Roux (see :mod:`protonica.prescreen`). ``None`` (the
            default) runs every switch. The scheme is exact for any inherent pKa and leniency, which
            only change how many switches are run. It is passed on to :class:`TitrationManager`.
        referenceEnergies : ReferenceEnergies, str or os.PathLike, optional
            The table of reference energies for the acceptance of the moves. ``None`` (the default)
            selects the bundled table that belongs to the simulation
            (:func:`~protonica.referenceenergies.findReferenceEnergies`). This table was calibrated
            for the force field of the titration sites, for the water model and for the model of the
            engine (its ``referenceModel``). The tables of the NCMC engine need a System with a
            lattice sum (``nonbondedMethod=PME``, which is not the default of ``createSystem``). The
            simulation is not created in the following cases:

            * The force field, the water model or the model of the engine cannot be determined from
              the data.
            * There is no bundled table for them.
            * The System does not have the lattice sum that the table needs.
            * The table does not contain every titratable proton of the sites.

            The error then says what was found and which tables are available. No other table is
            used instead.

            A table can also be passed, either as a
            :class:`~protonica.referenceenergies.ReferenceEnergies` or as the path of a file with
            the schema of the bundled tables. The file is read with :meth:`ReferenceEnergies.load
            <protonica.referenceenergies.ReferenceEnergies.load>`. This method also accepts the name
            of a bundled table, such as ``"amber10_tip3p/charge_accumulation.json"``. The table is
            used as it is. A :class:`UserWarning` is given in the following cases:

            * The force field, the water model or the model of the engine in the table is not that
              of the simulation.
            * The table has the model of the bundled tables of the NCMC engine, but the System has
              no lattice sum.
            * The table belongs to the hybrid engine and records a different GB salt, dielectric
              constant or carboxylate radius than the engine has.

            It is not checked whether the table contains a value for every site. A missing value is
            only noticed when a move needs it.

            The reference energies depend on the temperature. For both kinds of table, a
            :class:`UserWarning` is given at the first sweep at which the temperature of the
            simulation differs by more than 2 K from that of the calibration. The salt in the box is
            not compared with the ionic strength in the table.

            The simulation keeps its own copy of the table. Use :meth:`getReferenceEnergies` and
            :meth:`getReferenceEnergy` to read it, and :meth:`setReferenceEnergy` to change it.
        seed : int, optional
            The seed for all random numbers of the simulation (:attr:`seed`). The Monte Carlo
            decisions use a separate generator (:attr:`random`). The dynamics use a random number
            seed that is derived from ``seed``. It is set on the two integrators, on an Andersen
            thermostat and on a barostat. ``None`` (the default) draws a new seed and stores it in
            :attr:`seed`, so that the run can be repeated with this number. Zero is a normal seed.

            A random number seed that the caller has set on the integrator (``setRandomNumberSeed``)
            is kept for the dynamics, and so is one that is set on a barostat. This does not apply
            to 0 or to numbers below -2**30, which is the range of the derived seeds. A compound
            integrator that was assembled by the caller is not changed, and ``seed`` then affects
            only the Monte Carlo decisions. Python's ``random.seed`` has no effect on the
            simulation.
        platform : openmm.Platform, optional
            The compute platform (CUDA, HIP, OpenCL or CPU). ``None`` (the default) selects the
            platform that OpenMM would select, which is the fastest one that works.
        platformProperties : dict, optional
            The settings of the platform. They can only be given together with ``platform``. On a
            GPU the simulation computes in mixed precision, unless a precision is given here
            (``{"Precision": "double"}``). The default of OpenMM is single precision, but its
            round-off biases the switches of the :class:`~protonica.ncmc.NCMCEngine`. A
            :class:`UserWarning` is given if this engine runs in single precision.
        state : str, os.PathLike or file, optional
            A file that was written by :meth:`saveState`. The simulation starts from it in the same
            way as after :meth:`loadState`. The file provides the positions, velocities, box, step
            count and time, and the protonation states of the sites. The simulation that saved it
            may have used another engine.

            A file from a plain :class:`openmm.app.Simulation` of the same system is also accepted.
            It contains no protonation states, so the sites keep theirs, and a warning is given. In
            such a simulation every site is in the first state that the force field lists. For a
            histidine this is the doubly protonated state. To equilibrate in the states in which the
            sites start, use :meth:`~openmm.app.Simulation.step` of this class, which does not
            titrate.

            The temperature and the pressure of a barostat are taken from the file, but the pH is
            not. The sequence of random numbers is not continued either. A run with the same
            ``seed`` as the previous one repeats its random numbers.

        Raises
        ------
        TypeError
            If an argument has the wrong type:

            * ``integrator`` is neither a ``LangevinMiddleIntegrator`` nor a ``CompoundIntegrator``.
            * ``seed`` or ``titrationInterval`` is not a whole number.
            * ``engine`` is not an engine, or ``prescreen`` is not an ``InherentPKaPrescreen``.
            * ``system`` is not a ``System`` (for example the name of a file), or ``platform`` is
              not a ``Platform``.
            * ``referenceEnergies`` is neither a table nor a path. A mapping is refused, too. Use
              :meth:`ReferenceEnergies.fromDict
              <protonica.referenceenergies.ReferenceEnergies.fromDict>` to create a table from it.
        FileNotFoundError
            If ``referenceEnergies`` is a path and the file does not exist, neither at this path nor
            among the bundled tables. The error is also raised if the file ``state`` does not exist.
        ValueError
            If an argument cannot be used:

            * No ``referenceEnergies`` are given, and the bundled table of the simulation cannot be
              found or does not fit (see ``referenceEnergies``).
            * ``integrator`` belongs to another simulation.
            * ``integrator`` is a ``CompoundIntegrator`` that does not contain two integrators, or
              its propagator cannot hold the atoms fixed that ``freeze`` of the engine selects.
            * ``seed`` is negative, or ``titrationInterval`` is less than one.
            * ``platformProperties`` are given without a ``platform``.
            * The device of the given platform computes only in single precision, like an Apple GPU,
              and ``platformProperties`` do not ask for it.
            * ``system`` was already used for another simulation, or it is a copy of such a System.
            * A titration site does not fit ``topology``. The topology has no residue with its
              index, or an atom of one of its states is not the atom with that name in the residue.
              This happens if the structure was changed after the sites were taken.
            * The residue of a site contains an atom that the states do not name, or two atoms with
              the same name, or a state names an atom twice.
            * A titration site was already given to another simulation.
            * The simulation cannot start from ``state`` (see :meth:`loadState`).
            * ``system`` has no ``NonbondedForce``.
            * No ``topology`` is given, but ``engine`` is the hybrid engine or the states of a site
              differ in bonded terms.
            * ``moveSet`` proposes proton transfers, but ``engine`` holds nothing fixed during a
              switch (``freeze=None``).
            * ``engine`` has ``freeze="titratable"``, and a constraint of ``system`` connects an
              atom that is held fixed to one that moves.
        NotImplementedError
            If a second force of ``system``, besides its ``NonbondedForce``, contains charges or
            Lennard-Jones parameters of the titration sites. The most important example is the
            Generalized Born force of an implicit solvent. The simulation switches only the
            ``NonbondedForce``. The error is also raised if ``engine`` is the hybrid engine and the
            states of a site differ in bonded terms or in Lennard-Jones parameters.
        """
        _checkKinds(system, titrationSites, platform)
        seed = _resolveSeed(seed)
        decisions, dynamicsSeed = _seedStreams(seed)
        pH = _checkedPH(pH)
        titrationInterval = _checkedInterval(titrationInterval)
        engine = _checkedEngine(engine)
        referenceEnergies = _checkedReferenceEnergies(referenceEnergies)
        # The constructor needs the freeze selection of the engine and, for the hybrid engine, its
        # other settings. hybrid is None for the NCMC engine.
        freeze = engine.freeze
        hybrid = engine if isinstance(engine, HybridGBEngine) else None
        # A Langevin integrator, as in any OpenMM script, is wrapped in a compound integrator. Its
        # settings are only read here. The integrator itself goes into the final compound at the
        # end, when no check can fail any more, because in OpenMM an integrator cannot be taken out
        # of a compound again.
        wrapped = isinstance(integrator, mm.LangevinMiddleIntegrator)
        if wrapped:
            refuseIntegratorInUse(integrator)
            compoundIntegrator = compoundFromLangevin(integrator)
        elif isinstance(integrator, mm.CompoundIntegrator):
            _checkCompound(integrator, holdsAtoms=topology is not None and freeze is not None)
            compoundIntegrator = integrator
        else:
            raise TypeError(
                f"CpHSimulation takes an openmm.LangevinMiddleIntegrator for the structural dynamics "
                f"(or a CompoundIntegrator from createCpHMDIntegrator), not a "
                f"{type(integrator).__name__}.")
        # The following checks are made before anything is changed. Registering the parameter
        # offsets below modifies the System of the caller. Arguments that cannot work together must
        # be rejected before that, so that the call can be repeated with the same System.
        _checkFreezeAgainstMoveSet(freeze, moveSet)
        # The sites must belong to the topology, so every atom of their states must be the atom with
        # that name in their residue. Without a topology there is nothing to compare with.
        if topology is not None:
            _checkSitesAgainstTopology(topology, titrationSites)
        _checkFreezeAgainstConstraints(freeze, system, topology, titrationSites)
        _refuseTakenSites(titrationSites)
        _refuseUsedSystem(system)
        _refuseOtherCharges(system, titrationSites)
        if not len(titrationSites):
            warnings.warn(
                "This simulation has no titration sites, so its sweeps do nothing. modeller.getTitrationSites() "
                "returns an empty list if addTitratableHydrogens() found no titratable residue.",
                UserWarning, stacklevel=2)
        # A compound that is rebuilt below gets one seed for its integrators and an Andersen
        # thermostat, and one set of force groups for the dynamics and the switch.
        integratorSeed = compoundRandomSeed(compoundIntegrator, system)
        groups = compoundForceGroups(compoundIntegrator)
        temperature = _compoundTemperature(compoundIntegrator)
        if hybrid is not None:
            if topology is None:
                raise ValueError(
                    "The hybrid engine needs a topology to remove the solvent and to assign the GB radii.")
            # The hybrid engine decides its moves only on the nonbonded energy of the solute. It
            # does not support states that switch bonded terms, CMAP terms or Lennard-Jones
            # parameters, as in a force field whose states change atom types (see
            # protonica.stateterms). Such states are refused here, before the System is changed.
            # GBSoluteModel checks this again for direct use.
            if hasStateDependentTerms(titrationSites):
                raise NotImplementedError(
                    "The bonded terms or the Lennard-Jones parameters of the titration sites change with their "
                    "state. The hybrid engine only uses the nonbonded energy of the solute, so it only supports "
                    "states that differ in their charges.")
            for site in titrationSites:
                for atom_index in {a.index for s in site.protonationStates for a in s.atoms
                                   if a.index is not None}:
                    lj = {(a.nonbondedParams.sigma, a.nonbondedParams.epsilon)
                          for s in site.protonationStates for a in s.atoms if a.index == atom_index}
                    if len(lj) > 1:
                        raise NotImplementedError(
                            f"The Lennard-Jones parameters of the site {site.label} change with its state. The "
                            "hybrid engine only supports states that differ in their charges.")
        if prescreen is not None:
            # TitrationManager checks this as well, because it can be created directly. It is also
            # checked here, so that a wrong name of a site or proton is refused before the System is
            # changed below.
            if not isinstance(prescreen, InherentPKaPrescreen):
                raise TypeError(
                    f"prescreen must be an InherentPKaPrescreen or None, got "
                    f"{type(prescreen).__name__}.")
            prescreen.validate(titrationSites)
        if referenceEnergies is None:
            # Find the bundled table for the force field of the sites, the water and the model of
            # the engine. This is done before the System is changed below, because it can raise an
            # error that says what was found.
            referenceEnergies = findReferenceEnergies(titrationSites, topology, system, engine)
        else:
            # A table that was passed is used as it is. Its metadata is compared with the
            # simulation, and a difference gives a warning but no error. The temperature is compared
            # later, when the simulation titrates, because a script may heat the system first (see
            # _followIntegrator).
            differing = _disagreements(referenceEnergies, titrationSites, topology, system, engine)
            if differing:
                warnings.warn(
                    "The table passed as referenceEnergies= does not match this simulation, because "
                    f"{', and '.join(differing)}. It is used anyway.",
                    UserWarning, stacklevel=2)

        saved = None
        if state is not None:
            # The file is read and checked here, against the unchanged System. It is loaded at the
            # end.
            saved = _checkedState(state, system, ProtonationLambdas(titrationSites), compoundIntegrator,
                                  lambda: _contextParameters(system), stacklevel=2)

        # Find the NonbondedForce first. The scaled 1-4 exceptions of each state must be
        # reconstructed and the parameter offsets registered before the Context is created.
        nonbondedForce = None
        for i in range(system.getNumForces()):
            f = system.getForce(i)
            if isinstance(f, mm.NonbondedForce):
                nonbondedForce = f
                break
        if nonbondedForce is None:
            raise ValueError("The system has no NonbondedForce.")

        # This is the last check that can refuse the call before the System is changed. It fails if
        # the platform does not work on this machine. The program of the switch below also depends
        # on the platform.
        platform, platformProperties = inMixedPrecision(platform, platformProperties, system, stacklevel=3)
        if hybrid is not None and (hybrid.platform is not None or hybrid.platformProperties):
            inMixedPrecision(hybrid.platform, hybrid.platformProperties)            # the same check for the GB model

        # First reconstruct the scaled 1-4 exceptions of each state from the state in which the
        # force was built. The 1-4 electrostatic and Lennard-Jones terms then follow the charges of
        # a residue when it is protonated or deprotonated. Then register the parameter offsets that
        # drive the switching.
        #
        # Both must be done before the Context is created. Offsets cannot be added to an existing
        # Context. OpenMM also decides at the creation of the Context which exceptions are plain
        # exclusions, and an exception with an offset is not one of them. The uncharged syn and anti
        # dummy protons of a carboxylate thus stay switchable without any further preparation.
        #
        # bindNonbondedExceptions needs the bonds of the topology to distinguish 1-4 pairs from 1-2
        # and 1-3 exclusions. Without a topology, as in synthetic test systems, the states have no
        # 1-4 exceptions, and only the offsets of the particles are registered. See
        # protonica.offsets.
        #
        # Bonded and CMAP terms that differ between the states of a site are moved into custom
        # forces. So is the Coulomb part of 1-4 pairs that are shared by two sites. These forces
        # read the same global parameters as the offsets below. Nothing is moved for a force field
        # whose states differ only in their charges.
        if topology is not None:
            replaced = attachStateDependentTerms(system, topology, titrationSites)
            bindNonbondedExceptions(nonbondedForce, topology, titrationSites, moved=replaced.movedExceptions())
        elif hasStateDependentTerms(titrationSites):
            raise ValueError("The bonded terms of the titration sites change with their state. This requires the "
                             "topology, so pass topology=.")
        lambdas = ProtonationLambdas(titrationSites)
        lambdas.register(nonbondedForce)
        # Besides the global parameters with the states, there is one that identifies the sites. It
        # is a number that is computed from the residues, their order and their atoms. No offset
        # reads it. It is saved with every state and checkpoint. A file that was written for other
        # sites can thus be recognized, even if they have the same number of states.
        nonbondedForce.addGlobalParameter(SITES_PARAMETER, lambdas.identity())
        # Other forces may read the same global parameters, for example the bonded and CMAP terms of
        # protonica.stateterms that depend on the state. OpenMM refuses a global parameter that has
        # different default values in two forces. The defaults of these forces are therefore set to
        # the current states of the sites, as in the NonbondedForce.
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

        # The switching protocol has to be fixed before the Context is created, because the program
        # of the propagator is written for one value of stepsPerSegment and one set of switched
        # global parameters. Neither can be changed in an existing Context. The integrator that was
        # passed contains the plain propagator, while the one that runs contains the whole segment
        # (see _switchOnDevice).
        #
        # The engine creates a new driver for this simulation, unless a driver was passed to the
        # engine. Such a driver is used as it is. With the hybrid engine, the propagator contains
        # the step after an accepted move instead. This is one instantaneous segment followed by the
        # relaxation.
        driver = hybrid.relaxationDriver() if hybrid is not None else engine.createDriver()
        rebuilt = _switchOnDevice(
            compoundIntegrator, titrationSites, driver,
            thermostat=hybrid is not None and hybrid.relaxationThermostat,
            virtualSites=steppedSwitchNeeded(system, platform), system=system,
            structural=integrator if wrapped else None)
        if rebuilt is not compoundIntegrator and integratorSeed == 0:
            # The caller has not set a seed, so the seed of the simulation is used for the dynamics
            # too. This applies only to the compound that was rebuilt here. The seeds of a compound
            # that was assembled by the caller are left to the caller.
            integratorSeed = dynamicsSeed
            for index in range(rebuilt.getNumIntegrators()):
                rebuilt.getIntegrator(index).setRandomNumberSeed(integratorSeed)
        madeHere = rebuilt is not compoundIntegrator
        compoundIntegrator = rebuilt
        seedAndersenThermostats(system, integratorSeed)
        seedBarostats(system, integratorSeed)

        # Freeze the selected atoms during each NCMC switch, so that only the other atoms relax. The
        # mask exists only on the NCMC integrator (index 1). Normal MD at index 0 still moves every
        # atom. The default freeze=None freezes nothing. It is allowed only for a move set that
        # never reads the geometry, which was checked above. Without a topology, as in synthetic
        # test systems, the selection cannot be resolved and nothing is frozen.
        #
        # The mask is written before the Context exists, because Context.reinitialize() goes back to
        # the values from that time. This is not done for a compound that was assembled by the
        # caller. It may have had a Context that no longer exists. OpenMM would try to access it,
        # and this can only be detected by creating a new Context.
        frozenAtoms = None if topology is None else selectFrozenAtoms(topology, freeze, titrationSites=titrationSites)
        if madeHere:
            _holdFixed(compoundIntegrator, frozenAtoms, system)

        try:
            super().__init__(topology, system, compoundIntegrator, platform, platformProperties)
        except mm.OpenMMException as error:
            if "already bound to a context" not in str(error):
                raise
            # It cannot be detected earlier that an integrator had a Context that no longer exists
            # (see refuseIntegratorInUse).
            raise ValueError(
                "The integrator belongs to a simulation that no longer exists, but an OpenMM integrator can only "
                "be used for one simulation. This error only appears when the Context is created, after the "
                "System was prepared for this simulation. Create both the integrator and the System again.") from error
        # As in OpenMM, the integrator of the simulation is the object from the script. It
        # propagates the dynamics in the compound, so step() uses it, and what is set on it takes
        # effect.
        if wrapped:
            self.integrator = integrator
        # The hybrid engine needs no warning, because it decides its moves on two energies of the
        # solute alone. For the NCMC engine, the work of a switch is a sum of small differences
        # between energies of the whole box.
        if hybrid is None and _runsInSinglePrecision(self.context):
            warnings.warn(
                "This simulation uses single precision. The work of a titration switch is a sum of small "
                "differences between large energies, and in single precision its rounding errors bias the "
                "acceptance of the moves. They also bias the reference energies of a calibration. Remove "
                '"Precision" from platformProperties= to use mixed precision.',
                UserWarning, stacklevel=2)
        self.nonbondedForce = nonbondedForce
        self._lambdas = lambdas

        # Both are read through the properties seed and random and cannot be assigned. The moves
        # keep a reference to the generator, and a seed that is assigned later would have no effect.
        self._seed = seed
        self._random = decisions

        # Write the current state of each site into the global parameters of the new Context. The
        # registration has already set the defaults to these states, so this changes nothing.
        lambdas.setStateVector(self.context, [site.currentState for site in titrationSites])

        self.compoundIntegrator = compoundIntegrator
        """The ``CompoundIntegrator`` that is bound to the ``Context``. The integrator at index 0
        propagates the structural MD, and the one at index 1 the NCMC switches. The compound was
        built for the switching protocol (see :func:`~protonica.integrator.rebuildWithNCMCSwitch`).
        A ``LangevinMiddleIntegrator`` that was passed to the constructor is itself at index 0. A
        compound that was passed is not the one in use, unless it was assembled by the caller.
        """

        # _followIntegrator compares the integrators with these values. The first one says whether
        # the switches have the step size and the tolerance of the dynamics. The force groups are
        # those for which the program of the switch was made, or None for a compound that was
        # assembled by the caller. The temperature is the one for which the GB model of the hybrid
        # engine is created below.
        self._oneStepSize = wrapped
        self._forceGroups = groups
        self._builtTemperature = temperature
        self._saidOfTemperature = False

        if not madeHere:
            _holdFixed(compoundIntegrator, frozenAtoms, system)
        self.frozenAtoms = frozenAtoms

        self.protonation  = ProtonationController(self, titrationSites)

        self._titration_data = TitrationData(titrationSites)

        # The move set creates the proposals of each NCMC stage. The default proposes only moves of
        # single sites.
        self._engine = engine
        self._driver = driver
        self.titration = TitrationManager(self, moveSet=moveSet,
                                          referenceEnergies=referenceEnergies,
                                          prescreen=prescreen)

        # The solution pH for the acceptance of the moves. Reading it raises an error until it is
        # set.
        self._pH: Optional[float] = None
        self.pH = pH
        self._titrationInterval = titrationInterval

        # Whether the switching propagator was built by this package. The variables of its program
        # then belong to this simulation. So does the mask of the fixed atoms, even on a propagator
        # from the caller. A saved state or a checkpoint contains them next to the coordinates, so
        # loadState and loadCheckpoint restore them after a load. The other variables of a
        # propagator from the caller take the values from the file.
        self._owns_propagator = isOwnPropagator(self.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX))

        if saved is not None:
            self._setState(*saved)
        _takeSites(titrationSites)

    @property
    def titrationSites(self) -> List[TitrationSite]:
        """The titration sites, in the order in which they were given. Every list with one entry for
        each site has this order, for example the result of :meth:`getProtonationStates` and the
        records of a protonation log. All replicas of a pH replica exchange must have the same
        order."""
        return self.titration.titrationData.titrationSites

    @property
    def temperature(self) -> float:
        """The temperature of the simulation in kelvin. It is read from the integrator of the
        dynamics (``integrator.getTemperature()``) and can only be changed there. After
        ``integrator.setTemperature()``, the new temperature applies to the dynamics from the next
        step and to every later sweep."""
        return self.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).getTemperature().value_in_unit(u.kelvin)

    @temperature.setter
    def temperature(self, value: Any) -> None:
        raise AttributeError("The temperature is a setting of the integrator. Change it with "
                             "integrator.setTemperature(temperature).")

    @property
    def seed(self) -> int:
        """The seed for the random numbers of this simulation. It is either the ``seed`` that was
        given to the constructor or the one that was drawn. If it is passed as ``seed=`` to a
        simulation that is created in the same way, the random numbers of the run are repeated. The
        Monte Carlo decisions use it through :attr:`random`. The dynamics use a seed that is derived
        from it, unless a seed was set on the integrator. This attribute cannot be assigned, because
        a simulation is seeded only once, when it is created.
        """
        return self._seed

    @property
    def random(self) -> Random:
        """The ``random.Random`` generator for every Monte Carlo decision of the simulation. It
        decides which sites are paired, in which order they are visited, what each of them proposes
        and whether a move is accepted. It also gives a seed to the engine each time the engine
        draws new velocities (``rejectionVelocities="reinitialize"``).

        The generator is seeded from :attr:`seed`. Python's module-level ``random`` is not used. The
        object stays the same for the life of the simulation and cannot be assigned. To start its
        sequence again, call ``simulation.random.seed(n)``.
        """
        return self._random

    # ----------------------------------------------------------------------
    # Saved states and checkpoints
    # ----------------------------------------------------------------------
    def loadState(self, file) -> None:
        """
        Load a saved state, including the protonation states.

        A file from :meth:`~openmm.app.Simulation.saveState` contains the coordinates, velocities,
        box, step count and time. It also contains the protonation state of every site, in the
        global parameters that the switches change. This method writes the protonation states into
        the Context and into the ``currentState`` of the sites, and the next :meth:`run` or
        :meth:`titrate` continues from them. The method of the base class restores only the Context.
        The next :meth:`run` or :meth:`titrate` would then return the sites to the states in which
        the simulation was created.

        A state from a plain :class:`~openmm.app.Simulation` of the same system can be loaded as
        well, whatever its integrator was. It contains no protonation states, so the sites keep
        theirs. In such a simulation every site is in the first state that the force field lists. To
        equilibrate in the states in which the sites start, use this class with
        :meth:`~openmm.app.Simulation.step`, which does not titrate.

        The settings of this simulation are not replaced by those in the file. The structural
        integrator stays the current one of the compound. The switching propagator keeps its freeze
        mask and its program, even if the file was written with another engine, ``freeze`` or switch
        length. Everything else comes from the file, as in any OpenMM simulation. This includes the
        temperature and the pressure of a barostat. The solution pH is not part of a saved state and
        has to be assigned (:attr:`pH`).

        The file is checked before anything is loaded. If it is refused, the simulation is not
        changed.

        Parameters
        ----------
        file : str, os.PathLike or file
            The state file, given by its name, as a path object or as an open file.

        Raises
        ------
        ValueError
            If the file cannot be loaded into this simulation:

            * It does not contain a state, or it is incomplete.
            * It has a different number of particles.
            * It contains a parameter of a force that the System does not have, such as a barostat
              or a restraint.
            * It was written for other titration sites. These can be other residues, or the same
              residues in a different order.
            * A site is between two states. The file was then written inside a lambda window of a
              calibration or during a switch.

        Warns
        -----
        UserWarning
            If the file contains no protonation states. This is the case for a state from a plain
            simulation of the same system, and for one that was serialized without its parameters.
            The coordinates and everything else are loaded, and the sites keep their states.

        Notes
        -----
        To load a file without the checks and without changing the states of the sites, call the
        method of the base class, ``openmm.app.Simulation.loadState(simulation, file)``. This can be
        used to continue a lambda window, for example. :meth:`run` and :meth:`titrate` then start
        from the states of the sites and not from those in the file. ``Context.setState`` bypasses
        this method in the same way. If it is followed by
        :meth:`ProtonationController.pullCurrentState
        <protonica.protonation.ProtonationController.pullCurrentState>`, the protonation states are
        taken over, but nothing else. The freeze mask and the program of the switch are then those
        of the file.
        """
        self._setState(*_checkedState(file, self.system, self._lambdas, self.compoundIntegrator,
                                      lambda: set(self.context.getParameters()), stacklevel=2))

    def _setState(self, state: mm.State, carried: bool) -> None:
        """Load a State from :func:`_checkedState`, or restore the simulation if this fails."""
        kept = self._switchSettings()
        backup = self.context.createCheckpoint()
        try:
            # OpenMM applies the coordinates and the step count first. It may still refuse what
            # comes after them, which are the parameters of the integrators. The backup is needed
            # for this case.
            self.context.setState(state)
            self._afterLoad(carried, kept)
        except BaseException:
            self.context.loadCheckpoint(backup)
            raise

    def loadCheckpoint(self, file) -> None:
        """
        Load a checkpoint, including the protonation states.

        This method works like :meth:`loadState`, but for a binary checkpoint from
        :meth:`~openmm.app.Simulation.saveCheckpoint`. The protonation states in the checkpoint
        become the ``currentState`` of the sites, and the settings of this simulation are kept. The
        protonation states are read from the header of the checkpoint before anything is loaded. If
        the checkpoint is refused, the simulation is not changed.

        Parameters
        ----------
        file : str, os.PathLike or file
            The checkpoint file, given by its name, as a path object or as a file that was opened
            for reading in binary mode.

        Raises
        ------
        ValueError
            If the checkpoint cannot be loaded into this simulation:

            * The file contains a state. Use :meth:`loadState` to load it.
            * The file is not a checkpoint, or it ends within the header.
            * The checkpoint was written for other titration sites.
            * It contains a parameter of a force that the System does not have, such as a barostat.
            * A site is between two states.

        Warns
        -----
        UserWarning
            If the checkpoint contains no protonation states. The sites then keep theirs.

        Notes
        -----
        A checkpoint that is cut off after its header, for example by an interrupted copy, is not
        detected. OpenMM loads the part that exists. This does not happen with
        :meth:`saveCheckpoint` itself, which moves a file to its place only when it is complete.

        ``openmm.app.Simulation.loadCheckpoint(simulation, file)`` loads a checkpoint without the
        checks and without changing the states of the sites.
        """
        if isinstance(file, (str, os.PathLike)):
            with open(file, "rb") as handle:
                data = handle.read()
        else:
            data = file.read()
        shown = f"'{os.fspath(file)}'" if isinstance(file, (str, os.PathLike)) else repr(file)
        if data[:5] in (b"<?xml", "<?xml"):
            raise ValueError(f"{shown} is a state and not a checkpoint. Load it with loadState().")
        held = _checkpointParameters(data)
        if held is not None:
            carried = _carriesStates(held, "checkpoint", self._lambdas, stacklevel=2)     # nothing is loaded yet
            there = set(self.context.getParameters().keys())
            unknown = sorted(name for name in held if name not in there and name != SITES_PARAMETER
                             and not name.startswith(GLOBAL_PREFIX))
            if unknown:
                raise ValueError(
                    f"{shown} contains {', '.join(unknown)}, which no force of the System has. MonteCarloPressure "
                    "belongs to a barostat, and the parameter of a restraint has the name that you gave it. A "
                    "checkpoint can only be continued with the System that it was written with. Add the force, "
                    "or continue from a state (saveState), from which you can delete the name.")
        kept = self._switchSettings()
        backup = self.context.createCheckpoint()
        if held is None and _checkpointParameters(backup) is not None:
            # The header of a checkpoint from this version of OpenMM can be read here, so a file
            # without such a header is damaged. If it ends among the parameters, loading it would
            # permanently add a parameter to the Context that consists of whatever was in memory. No
            # state that is saved after that could be loaded.
            raise ValueError(f"{shown} is not a checkpoint of this version of OpenMM, or it is incomplete.")
        try:
            if held is not None:
                self.context.loadCheckpoint(data)
            else:
                # The layout of this header is unknown, so the checkpoint has to be loaded to see
                # what it contains. Loading does not change a parameter that is missing in the
                # checkpoint. The global parameters of this simulation are therefore marked first,
                # and one that still has the mark afterwards was not in the file. A checkpoint for
                # more sites leaves its other parameters in the Context, even if the backup is
                # loaded again. Reading the header first avoids this.
                marked = self._lambdas.names() + [SITES_PARAMETER]
                for name in marked:
                    self.context.setParameter(name, _NOT_IN_CHECKPOINT)
                self.context.loadCheckpoint(data)
                loaded = self.context.getParameters()
                carried = _carriesStates(
                    {name: loaded[name] for name in loaded.keys() if loaded[name] != _NOT_IN_CHECKPOINT},
                    "checkpoint", self._lambdas, stacklevel=2)
                for name in marked:                                  # remove the marks
                    if loaded[name] == _NOT_IN_CHECKPOINT:
                        self.context.setParameter(
                            name, self._lambdas.identity() if name == SITES_PARAMETER else 0.0)
            self._afterLoad(carried, kept)
        except BaseException:
            self.context.loadCheckpoint(backup)
            raise

    def saveState(self, file) -> None:
        """
        Save the state of the simulation, including the protonation states.

        The file can be loaded with :meth:`loadState`, or passed to a new simulation as ``state=``.
        This method works like :meth:`openmm.app.Simulation.saveState`. The file is given by its
        name, as a path object or as a file that was opened for writing text.
        """
        super().saveState(os.fspath(file) if isinstance(file, os.PathLike) else file)

    def saveCheckpoint(self, file) -> None:
        """
        Save a checkpoint of the simulation, including the protonation states.

        The file can be loaded with :meth:`loadCheckpoint`, but only on the same kind of machine and
        with the same version of OpenMM. This method works like
        :meth:`openmm.app.Simulation.saveCheckpoint`. The file is given by its name, as a path
        object or as a file that was opened for writing in binary mode.
        """
        super().saveCheckpoint(os.fspath(file) if isinstance(file, os.PathLike) else file)

    def _switchSettings(self):
        """
        Return the settings of the switching propagator that a load must not replace.

        These are the current values of the freeze mask and, if this package wrote the program, of
        all its variables. A mask that was set after construction with
        :func:`~protonica.integrator.setFrozenAtoms` is included. Returns ``None`` for a propagator
        without a mask.
        """
        propagator = self.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
        if not hasFreezeMask(propagator):
            return None
        return ({propagator.getGlobalVariableName(i): propagator.getGlobalVariable(i)
                 for i in range(propagator.getNumGlobalVariables()) if self._owns_propagator},
                list(propagator.getPerDofVariableByName(NCMC_MOBILE_VARIABLE)))

    def _afterLoad(self, carried: bool, kept) -> None:
        """
        Finish a load by restoring the settings of this simulation and taking over the protonation
        states.

        A saved state and a checkpoint also contain the variables of the integrator. The structural
        integrator is made the current integrator again. The switching propagator gets back its
        freeze mask and, if it was built by this package, the variables of its program. ``kept``
        contains their values from before the load (see :meth:`_switchSettings`). The simulation
        thus continues with its own protocol, no matter which simulation wrote the file.

        Then the ``currentState`` of the sites is read from the Context. If the file contained no
        states, the states of the sites are written into the Context instead.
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
            # The sites keep their states. The number that identifies them is also written into the
            # Context again, because the file may come from another simulation and contain the
            # number of its sites, but no states.
            self.protonation.pushCurrentState()

    # ----------------------------------------------------------------------
    # pH handling
    # ----------------------------------------------------------------------
    @property
    def pH(self) -> float:
        """
        The solution pH at which the titration moves are accepted or rejected.

        The pH is given to the constructor (``pH=7.0``) or assigned later (``simulation.pH = 7.0``).
        It can be changed at any time between two sweeps, because every sweep reads the current
        value. A pH replica exchange moves a replica along its ladder in this way. Assigning
        ``None`` unsets the pH.

        Raises
        ------
        AttributeError
            If the pH is read before it has been set, because there is no default value. The error
            is also raised if a value is assigned to ``ph``, ``PH`` or ``Ph``, which would otherwise
            go unnoticed.
        TypeError
            If the assigned value is not a number. A string or a bool is refused as well.
        ValueError
            If the assigned number is not finite.
        """
        if self._pH is None:
            raise AttributeError("The pH has not been set. Pass pH= to CpHSimulation, or assign "
                                 "simulation.pH.")
        return self._pH

    @pH.setter
    def pH(self, value: Optional[float]) -> None:
        self._pH = _checkedPH(value)

    # ----------------------------------------------------------------------
    # Protonation states
    # ----------------------------------------------------------------------
    def getProtonationStates(self, asNames: bool = False) -> List[Union[int, str]]:
        """
        Return the protonation state of every titration site, in the order of
        :attr:`titrationSites`.

        Parameters
        ----------
        asNames : bool, default=False
            Return the name of the form of each site, such as ``"ASH"`` or ``"HID"``, instead of the
            index of its state. The proton of a carboxylic acid can be in four places. These are
            four states of the same form, so they have the same name (see
            :meth:`TitrationSite.getStateNames
            <protonica.titration_data.TitrationSite.getStateNames>`).

        Returns
        -------
        list of int or list of str
            One entry for each site.
        """
        if asNames:
            return [site.getStateNames()[site.currentState] for site in self.titrationSites]
        return self.protonation.getStateVector()

    def setProtonationStates(self, states: Sequence[Union[int, str]]) -> None:
        """
        Set the protonation state of every titration site.

        The new states take effect immediately, also in the energies. Nothing else changes. The
        positions, the velocities and the counts of :meth:`getTitrationStatistics` stay the same. If
        one of the states is refused, none of them is set.

        Parameters
        ----------
        states : sequence of int or str
            One entry for each site, in the order of :attr:`titrationSites`. An entry is the index
            of a state or a name such as ``"HID"`` or ``"protonated"`` (see
            :meth:`TitrationSite.getStateIndex
            <protonica.titration_data.TitrationSite.getStateIndex>`).

        Raises
        ------
        TypeError
            If ``states`` is not a sequence, or if an entry is neither a whole number nor a string.
        ValueError
            If ``states`` does not have one entry for each site, or if a site does not have the
            given state.
        """
        sites = self.titrationSites
        if isinstance(states, (str, bytes, Mapping, set, frozenset)):
            raise TypeError(f"The states must be a list with one entry for each of the {len(sites)} sites, not "
                            f"{states!r}. Use setProtonationState(site, state) to set a single one.")
        states = list(states)
        if len(states) != len(sites):
            raise ValueError(f"{len(states)} states were given for {len(sites)} titration sites.")
        self.protonation.setStateVector([site.getStateIndex(state) for site, state in zip(sites, states)])

    def setProtonationState(self, site: Union[int, TitrationSite], state: Union[int, str]) -> None:
        """
        Set the protonation state of one titration site.

        This works like :meth:`setProtonationStates`, but the other sites are not changed. For
        example::

            for site in simulation.titrationSites:
                if site.residueName == "HIP":
                    simulation.setProtonationState(site, "HIE")

        Parameters
        ----------
        site : int or TitrationSite
            The site, or its index in :attr:`titrationSites`. This is not the index of its residue.
        state : int or str
            The index of the state, or a name.

        Raises
        ------
        TypeError
            If ``site`` or ``state`` has another type.
        ValueError
            If the simulation does not have this site, or if the site does not have this state.
        """
        sites = self.titrationSites
        if isinstance(site, TitrationSite):
            index = next((i for i, own in enumerate(sites) if own is site), None)
            if index is None:
                raise ValueError(f"{site!r} is not one of the titrationSites of this simulation.")
        elif _isWholeNumber(site):
            index = int(site)
            if not 0 <= index < len(sites):
                raise ValueError(f"There is no titration site {index}. The simulation has {len(sites)} sites, "
                                 "counted from 0 (simulation.titrationSites).")
        else:
            raise TypeError("A titration site must be given by its index in simulation.titrationSites or as one "
                            f"of these objects, not as {site!r}.")
        self.protonation.setState(index, sites[index].getStateIndex(state))

    # ----------------------------------------------------------------------
    # Reference energies and model pKa values
    # ----------------------------------------------------------------------
    def getReferenceEnergies(self) -> ReferenceEnergies:
        """
        Return a copy of the table of reference energies that this simulation uses.

        The copy can be read, saved (:meth:`ReferenceEnergies.save
        <protonica.referenceenergies.ReferenceEnergies.save>`) or given to another simulation.
        Changes to it do not affect this simulation. Use :meth:`setReferenceEnergy` to change a
        value of the simulation itself.

        Returns
        -------
        ReferenceEnergies
            A copy of the current table.
        """
        return self.titration.referenceEnergies.copy()

    def getReferenceEnergy(self, residue: str, proton: Optional[str] = None) -> float:
        """
        Return a reference energy, as it is used for the acceptance of a move.

        Parameters
        ----------
        residue : str
            The residue, given by the key of its titration site
            (:attr:`~protonica.titration_data.TitrationSite.referenceKey`). Examples are ``"AS4"``,
            ``"HIP"`` and ``"NTERM_GLY"``, but not ``"ASP"``.
        proton : str, optional
            The titratable proton. The result is the value of this proton, or the default of the
            residue if there is no separate value for this proton. ``None`` (the default) returns
            the default of the residue.

        Returns
        -------
        float
            The energy in kJ/mol.

        Raises
        ------
        KeyError
            If the table contains no value for the residue, or neither a value for the proton nor a
            default.
        """
        return self.titration.referenceEnergies.getReferenceEnergy(residue, proton=proton)

    def setReferenceEnergy(self, residue: str, energy: Any, proton: Optional[str] = None) -> None:
        """
        Set a reference energy of this simulation for all following moves.

        Parameters
        ----------
        residue : str
            The residue, given by the key of one of the titration sites of this simulation
            (``"AS4"``, not ``"ASP"``).
        energy : openmm.unit.Quantity or float
            The energy. A number without a unit is in kJ/mol.
        proton : str, optional
            The titratable proton to which the value belongs. ``None`` (the default) sets the
            default of the residue, which is used for every titratable proton without its own value.

        Raises
        ------
        ValueError
            If no titration site of this simulation has the key ``residue``, if ``proton`` is not a
            titratable proton of this residue, or if the energy is not finite. The error is also
            raised if ``proton`` is ``None`` and every titratable proton of the residue has its own
            value. A default would then never be used. For histidine, give ``"HD1"`` or ``"HE2"``.
        TypeError
            If the energy is neither a number nor an energy.

        Notes
        -----
        The value exists only in this simulation object. It is not stored in a checkpoint or a saved
        state. A script that continues a run has to set it again, in the same way as it passes
        ``referenceEnergies=`` again. The metadata of the table (force field, water model and
        conditions) does not change.
        """
        self.titration.setReferenceEnergy(residue, energy, proton=proton)

    def getReferencePKas(self) -> Dict[str, Dict[str, float]]:
        """
        Return a copy of the model pKa values, as ``{residue: {"default" or proton: pKa}}``.

        A residue is given by the key of its titration site. ``"default"`` is the pKa of every
        titratable proton without its own value. The name of a proton stands for the pKa of the
        deprotonation that removes this proton. Histidine, for example, has ``"HD1"`` and ``"HE2"``.
        The values are those of ``protonica/data/pKa.json``, unless :meth:`setReferencePKa` has
        changed them. The keys of a residue are its channels. They determine how the states of its
        sites are grouped into macrostates (:func:`protonica.titration.assignMacrostates`).

        Returns
        -------
        dict
            The values by residue and channel. Changes to it do not affect the simulation.
        """
        return self.titration.getReferencePKas()

    def getReferencePKa(self, residue: str, proton: Optional[str] = None) -> float:
        """
        Return a model pKa, as it is used for the acceptance of a move.

        Parameters
        ----------
        residue : str
            The residue, given by the key of its titration site (``"AS4"``, ``"HIP"``).
        proton : str, optional
            The titratable proton. The result is the value of this proton, or the default of the
            residue if there is no separate value for this proton. ``None`` (the default) returns
            the default of the residue.

        Returns
        -------
        float
            The pKa.

        Raises
        ------
        KeyError
            If there is no pKa for the residue, or neither a pKa for the proton nor a default.
        """
        return self.titration.getReferencePKa(residue, proton=proton)

    def setReferencePKa(self, residue: str, pKa: float, proton: Optional[str] = None) -> None:
        """
        Set a model pKa of this simulation for all following moves.

        The model pKa is the experimental pKa of the model compound. The reference energy of the
        same proton is the free energy of removing it in the force field. This energy does not
        contain the pKa, so it stays the same when the pKa is changed.

        Parameters
        ----------
        residue : str
            The residue, given by the key of one of the titration sites of this simulation.
        pKa : float
            The pKa, as a number without a unit.
        proton : str, optional
            The titratable proton whose deprotonation has this pKa. ``None`` (the default) sets the
            default of the residue, which is the pKa of every titratable proton without its own
            value.

        Raises
        ------
        ValueError
            If no titration site of this simulation has the key ``residue``, if ``proton`` is not a
            titratable proton of this residue, or if the pKa is not finite. The error is also raised
            if ``proton`` is ``None`` and every titratable proton of the residue has its own pKa.
            For histidine, give ``"HD1"`` or ``"HE2"``.
        TypeError
            If the pKa is not a number.

        Warns
        -----
        UserWarning
            If the proton had the default pKa of its residue until now, and its own pKa turns the
            states that carry it into a separate form. The residue then titrates differently, even
            if the two values are the same.

        Notes
        -----
        The states of a site are grouped into macrostates by the pKa entries of its residue, and not
        by the values of these entries (:func:`protonica.titration.assignMacrostates`). Changing a
        value therefore does not change the grouping. For example, the two values of histidine can
        be exchanged or made equal. The first pKa for a proton or a residue creates a new entry, and
        the grouping is then determined again.

        This method also sets the pKa of a residue from a user-defined force field. If the residue
        loses one proton, one call without ``proton`` is needed, no matter in how many places its
        states carry this proton. A carboxylic acid is an example. If several protons leave with
        their own pKa values, as in histidine, one call is needed for each of them. A separate entry
        for each place of the same proton would make every place a separate form of the acid. With
        four places, the residue would titrate 0.6 pKa units higher.

        Like a reference energy, the value exists only in this simulation object. It is not stored
        in a checkpoint or a saved state.
        """
        self.titration.setReferencePKa(residue, pKa, proton=proton)

    @property
    def engine(self) -> Any:
        """
        The engine of this simulation, an :class:`~protonica.ncmc.NCMCEngine` or a
        :class:`~protonica.hybrid.HybridGBEngine`.

        The integrator and the freeze mask of the simulation were created for this engine. The
        engine can therefore be read but not assigned. To use another engine, create another
        simulation. The driver that runs the moves belongs to this simulation and is available as
        ``titration.ncmcMove.driver``.
        """
        return self._engine

    @property
    def titrationInterval(self) -> int:
        """
        The number of MD steps between two titration sweeps of :meth:`run`.

        A sweep is made whenever the step count of the simulation reaches a multiple of this number.
        The sweeps therefore stay regular if a run is split over several calls of :meth:`run` or
        continued from a checkpoint. The value is given to the constructor (500 by default) and can
        be changed between two runs.

        Raises
        ------
        TypeError
            If the assigned value is not a whole number.
        ValueError
            If the assigned number is less than one.
        """
        return self._titrationInterval

    @titrationInterval.setter
    def titrationInterval(self, value: int) -> None:
        self._titrationInterval = _checkedInterval(value)

    def __setattr__(self, name: str, value: Any) -> None:
        # The pH is set by assignment and not by a method. A wrong spelling would create an
        # attribute that nobody reads, and the run would continue at the old pH. Spellings that
        # differ only in upper and lower case are therefore refused.
        if name != "pH" and name.lower() == "ph" and not hasattr(type(self), name):
            raise AttributeError(f"Set the pH with simulation.pH, not with simulation.{name}.")
        # The interval is also set by assignment, and a wrong spelling would go unnoticed as well.
        if (name != "titrationInterval" and not name.startswith("_")
                and name.replace("_", "").lower() == "titrationinterval" and not hasattr(type(self), name)):
            raise AttributeError("Set the interval between two sweeps with simulation.titrationInterval, not "
                                 f"with simulation.{name}.")
        if name in _GIVEN_TO_THE_CONSTRUCTOR and not hasattr(type(self), name):
            raise AttributeError(f"{name} is an argument of the constructor ({name}=), and assigning "
                                 f"simulation.{name} would have no effect. {_GIVEN_TO_THE_CONSTRUCTOR[name]} A "
                                 "subclass that needs an attribute with this name must declare it in the class.")
        super().__setattr__(name, value)

    def _RT(self) -> u.Quantity:
        """Return the thermal energy RT of the system (an energy Quantity, kJ/mol)."""
        return u.MOLAR_GAS_CONSTANT_R * (self.temperature * u.kelvin)

    # ----------------------------------------------------------------------
    # Protonation-state logging
    # ----------------------------------------------------------------------
    def _buildLogHeader(self, systemName: str, ionicStrength: float,
                        log_format: str = PROTONATION_LOG_FORMAT) -> dict:
        """
        Create the header of a log (:class:`~protonica.io.CpHMDLogWriter`) from the titration sites.

        This method is used by the reporters that write a log. The header contains one residue for
        each titration site, in the order of the sites, so its residues have the same order as the
        list from :meth:`getProtonationStates`. The key of a residue is its index in the topology,
        as a string.

        ``chain``, ``resSeq`` and ``insertionCode`` come from the OpenMM topology. Without a
        topology, as in synthetic test systems, the chain is empty and ``resSeq`` is the index of
        the residue. ``possible_states`` contains all state indices of a site, such as ``[0, 1]``
        for a cysteine and ``[0, 1, 2]`` for a histidine. ``protonCounts`` contains the number of
        protons in each of these states (``[2, 1, 1]``).

        Parameters
        ----------
        systemName : str
            A free label for the system. It is stored in the header without changes.
        ionicStrength : openmm.unit.Quantity or float
            The ionic strength. A number without a unit is in mol/L. It is stored in the header in
            mol/L and is only metadata.
        log_format : str, default=:data:`~protonica.io.PROTONATION_LOG_FORMAT`
            The type of the log. It is either a protonation log or a frame log with one record for
            each trajectory frame (:data:`~protonica.io.FRAME_LOG_FORMAT`).

        Returns
        -------
        dict
            The header in the form that :meth:`CpHMDLogWriter.create
            <protonica.io.CpHMDLogWriter.create>` expects.
        """
        topo_residues = {}
        if self.topology is not None:
            topo_residues = {res.index: res for res in self.topology.residues()}

        residues = {}
        for site in self.titrationSites:
            code = ""
            if site.residueIndex in topo_residues:
                res = topo_residues[site.residueIndex]
                code = str(res.insertionCode).strip()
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
                "insertionCode": code,
                "possible_states": list(range(site.getNumStates())),
                "protonCounts": [int(state.protonCount) for state in site.protonationStates],
            }

        return {
            "format": str(log_format),
            "system_name": str(systemName),
            "temperature_K": self.temperature,
            "ionic_strength_M": inUnit(ionicStrength, "molar", "ionicStrength"),
            "residues": residues,
        }

    # ----------------------------------------------------------------------
    # Statistics of the titration moves
    # ----------------------------------------------------------------------
    def getTitrationStatistics(self) -> TitrationStatistics:
        """
        Return how many titration moves were attempted, switched and accepted so far, with their
        rates.

        These numbers are the first thing to check in a run. A very low acceptance rate means that
        the switching protocol is poorly tuned and that the run gives little sampling for its
        computing time. The counts include every :meth:`titrate` and :meth:`run` since the
        simulation was created or since :meth:`resetTitrationStatistics` was called.

        Returns
        -------
        TitrationStatistics
            The counts at the time of the call. They are not updated when the run continues.
        """
        return self.titration.getTitrationStatistics()

    def resetTitrationStatistics(self) -> None:
        """
        Set the counts of :meth:`getTitrationStatistics` back to zero.

        This can be done after the equilibration, for example, so that the counts describe only the
        production run.
        """
        self.titration.resetTitrationStatistics()

    # ----------------------------------------------------------------------
    # Running the simulation with step(), titrate() and run()
    # ----------------------------------------------------------------------
    def _prepareToTitrate(self, caller: str) -> None:
        """
        Check that the pH is set, and write the protonation states of this simulation into the
        Context.

        Every method that titrates calls this first. The dynamics have to run with the charges of
        the ``currentState`` of each site, even if the ``System`` was parameterized in a different
        state. The states are therefore written into the Context
        (:meth:`ProtonationController.pushCurrentState`). Nothing happens if the two already agree.

        The Context can contain other states if something was loaded directly into it with
        ``Context.setState`` or ``Context.loadCheckpoint``. These states are overwritten as well,
        and a warning is given. :meth:`loadState` and :meth:`loadCheckpoint` take over the saved
        states instead.
        """
        # If the pH is not set, stop here and not in the middle of the first acceptance test.
        self.pH                                          # noqa: B018 (reading it is the check)
        self._followIntegrator()

        # The states of this simulation are written into the Context below. If something else has
        # put other states there, they are lost, and the user gets a warning.
        outside = self.protonation.getStatesSetOutside()
        if outside is not None:
            warnings.warn(
                f"The Context has the protonation states {outside}, which this simulation did not set. "
                f"Context.setState, Context.loadCheckpoint or Context.reinitialize was called directly. {caller} "
                f"continues with the states of the simulation, {self.protonation.getStateVector()}. To continue "
                "with the states of the Context, call simulation.protonation.pullCurrentState() first, or load "
                "the file with simulation.loadState() or simulation.loadCheckpoint(), which do this. The direct "
                "call may also have replaced the freeze mask and the variables of the switching propagator with "
                "those of another simulation. Check them, or set the mask again with "
                "protonica.integrator.setFrozenAtoms.",
                UserWarning, stacklevel=3)
        self.protonation.pushCurrentState()

    def _followIntegrator(self) -> None:
        """
        Adapt the sweeps to the current settings of the integrator of the dynamics.

        A script may have changed the temperature or the step size since the last sweep. As in any
        OpenMM simulation, such a change takes effect immediately. This method is therefore called
        before every sweep.

        The switches take over the step size and the constraint tolerance if the simulation was
        created with a ``LangevinMiddleIntegrator``. In a compound integrator from the caller, each
        of the two integrators keeps its own values. The relaxation of the hybrid engine and the
        acceptance of the moves take over the temperature. Other settings were written into the
        program of the switch or into the GB model when the simulation was created. They cannot
        follow, so a change of them is refused.
        """
        compound = self.compoundIntegrator
        temperature = _compoundTemperature(compound)
        kelvin = temperature.value_in_unit(u.kelvin)
        if self._forceGroups is not None:
            if any(compound.getIntegrator(index).getIntegrationForceGroups() != self._forceGroups
                   for index in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)):
                raise RuntimeError(
                    "The force groups of the integrator were changed after the simulation was created. The "
                    "titration switches still use the original groups, so the moves would sample a different system "
                    "than the dynamics. Set the force groups before you create the simulation.")
            followStructuralIntegrator(compound, stepSize=self._oneStepSize)
        built = self._builtTemperature.value_in_unit(u.kelvin)
        if (isinstance(self._engine, HybridGBEngine) and self._engine.saltConcentration > 0
                and abs(kelvin - built) > _SAME_TEMPERATURE):
            raise RuntimeError(
                f"The integrator is at {kelvin:g} K, but the salt screening in the Generalized Born model of the "
                f"hybrid engine was calculated for {built:g} K, the temperature at which the simulation was "
                "created. Create the simulation with the integrator at the temperature of the titration.")
        self.titration.ncmcMove.temperature = temperature
        differing = None if self._saidOfTemperature else _temperatureMismatch(self.titration.referenceEnergies, kelvin)
        if differing is not None:
            self._saidOfTemperature = True
            warnings.warn(
                f"The reference energies of this simulation were {differing}. They depend on the temperature, but "
                "they are used without a correction. To get energies for another temperature, use "
                "protonica.calibration.calibrateReferenceEnergies(temperature=...) and pass the result as "
                "referenceEnergies=.", UserWarning, stacklevel=4)

    def _sweep(self) -> None:
        """Make one titration sweep with the current settings of the integrator."""
        self._followIntegrator()
        self.titration.runNCMCStage()

    def titrate(self) -> None:
        """
        Make one titration sweep, in which every titratable site attempts one change of state.

        The move set of the simulation proposes the moves, and the engine carries them out at the
        solution pH (:attr:`pH`). The step count and the time of the simulation do not change. A
        nonequilibrium switch runs its own dynamics, but it restores both at the end. Use
        :meth:`~openmm.app.Simulation.step` to run only dynamics, and :meth:`run` to alternate the
        two.

        This method writes no output. The protonation states are recorded by a reporter, at the
        steps when its report is due (:class:`~protonica.reporters.ProtonationReporter`).

        Raises
        ------
        AttributeError
            If the solution pH has not been set (:attr:`pH`).
        RuntimeError
            If a setting of the integrator was changed and the switches cannot follow. This is the
            case for the force groups. With a :class:`~protonica.hybrid.HybridGBEngine` that
            includes salt, it is also the case for the temperature, which must stay within 2 K of
            the value at which the simulation was created.
        """
        self._prepareToTitrate("titrate")
        self.titration.runNCMCStage()

    def run(self, steps: int) -> None:
        """
        Run molecular dynamics at constant pH.

        The simulation runs ``steps`` MD steps and makes a titration sweep whenever its step count
        reaches a multiple of :attr:`titrationInterval`. It is a loop over two public methods.
        :meth:`~openmm.app.Simulation.step` runs to the next multiple of the interval, or to the end
        of the ``steps``. If a multiple was reached, one sweep follows, as in :meth:`titrate`.

        There is no sweep at the start of a call. With an interval of 500, ``run(1500)`` from step 0
        makes sweeps at steps 500, 1000 and 1500. A second ``run(1500)`` continues with sweeps at
        2000, 2500 and 3000. The sweeps also stay regular if a run is continued from a checkpoint.

        The reporters in ``reporters`` write during ``step()``, as in any OpenMM simulation. At a
        multiple of the interval they write first, and the sweep follows. A trajectory frame and a
        protonation record of the same step therefore describe the same instant, with the
        protonation states before the sweep of that step.

        Parameters
        ----------
        steps : int
            The number of MD steps to run. With zero, only the protonation states of the simulation
            are written into the Context.

        Raises
        ------
        TypeError
            If ``steps`` is not a whole number.
        ValueError
            If ``steps`` is negative.
        AttributeError
            If the solution pH has not been set (:attr:`pH`).
        RuntimeError
            If a setting of the integrator was changed and the switches cannot follow (see
            :meth:`titrate`).
        """
        steps = checkedCount(steps, "steps", of=" of MD steps")
        self._prepareToTitrate("run")
        interval = self.titrationInterval
        end = self.currentStep + steps
        while self.currentStep < end:
            boundary = (self.currentStep // interval + 1) * interval
            self.step(min(boundary, end) - self.currentStep)
            if self.currentStep % interval == 0:
                self._sweep()

    def runForClockTime(self, time, checkpointFile=None, stateFile=None, checkpointInterval=None) -> None:
        """
        Run molecular dynamics at constant pH for a given wall-clock time.

        This method has the same name and arguments as the one in OpenMM, but it also makes
        titration sweeps. It works like :meth:`run`. The dynamics run to the next multiple of
        :attr:`titrationInterval`, and the sweep of that step follows. Such blocks are repeated
        until ``time`` has passed. This is useful for a job with a wall-time limit. The run goes as
        far as the limit allows and leaves a checkpoint from which the next job can continue.

        The clock is read only between two blocks. The run therefore always ends at a multiple of
        the interval, after the sweep of that step. The sweeps stay regular if the run is continued
        from a checkpoint that was written at the end. However, the run can exceed ``time`` by up to
        one block of dynamics and one sweep. Leave this much of the time limit of the job free, and
        some more for writing the files.

        Parameters
        ----------
        time : openmm.unit.Quantity or float
            The wall-clock time to run. A number without a unit is in hours, as in OpenMM.
        checkpointFile : str, path-like or file, optional
            The file for a checkpoint. It is written with ``saveCheckpoint()`` at the end of the
            run, and also after every ``checkpointInterval`` if one is given. A checkpoint is
            binary, so an open file must have been opened in binary mode (``open(name, "wb")``). An
            open file is written only once, from its current position, and cannot be combined with a
            ``checkpointInterval``.
        stateFile : str, path-like or file, optional
            The file for a state. It is written with ``saveState()`` at the same times. A state is
            text (XML), so an open file must have been opened in text mode (``open(name, "w")``). An
            open file cannot be combined with a ``checkpointInterval`` here either.
        checkpointInterval : openmm.unit.Quantity or float, optional
            The wall-clock time between two writes of the files during the run. A number without a
            unit is in hours. The files are written after a sweep, so there is at least one block
            between two writes.

        Raises
        ------
        TypeError
            If ``time`` or ``checkpointInterval`` is neither a time nor a number. The error is also
            raised if a file is neither a name nor an object that can be written to. The same
            applies if an open file has the wrong mode (text for the checkpoint, binary for the
            state).
        ValueError
            If a value cannot be used:

            * ``time`` is negative or NaN.
            * ``checkpointInterval`` is not positive, or it is given together with an open file.
            * A given name is not the name of a file.
            * An open file cannot be written to, because it is closed or was opened for reading.
            * Both arguments lead to the same file. This can be the same name in the same directory,
              the same file opened twice, or the name of a file together with the open file itself.
        FileNotFoundError, PermissionError, IsADirectoryError, OSError
            If the directory of a file does not exist or cannot be written to, if a file is itself a
            directory, or if it cannot be created. The last case includes a name that is too long
            for the temporary file ``<file>.0.tmp``, which is written first. This temporary file is
            created and removed again as a test. All these errors are raised before anything runs.
            Otherwise they would appear at the first write, and the run would be lost.
        AttributeError
            If the solution pH has not been set (:attr:`pH`).
        RuntimeError
            If a setting of the integrator was changed and the switches cannot follow (see
            :meth:`titrate`).

        Notes
        -----
        If ``time`` is zero, nothing runs and no file is written, as in OpenMM. A checkpoint
        contains the positions, the velocities, the step count and the protonation states. It
        contains neither the pH nor the ``titrationInterval``, so the script that continues the run
        has to set them again (see :meth:`loadCheckpoint`).
        """
        seconds, every, checkpointFile, stateFile = _checkedClockTime(time, checkpointFile, stateFile,
                                                                      checkpointInterval)
        self._prepareToTitrate("runForClockTime")

        def save() -> None:
            if checkpointFile is not None:
                self.saveCheckpoint(checkpointFile)
            if stateFile is not None:
                self.saveState(stateFile)

        interval = self.titrationInterval
        now = _monotonic()
        end = now + seconds
        nextSave = None if every is None else now + every
        unsaved = False
        while now < end:
            self.step((self.currentStep // interval + 1) * interval - self.currentStep)
            self._sweep()
            unsaved = True
            now = _monotonic()                                 # read once for each block, after its sweep
            if nextSave is not None and now >= nextSave:
                save()
                unsaved, nextSave = False, now + every
        # Write the files at the end, unless this has just been done.
        if unsaved:
            save()

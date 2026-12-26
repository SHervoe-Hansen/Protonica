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

# What a protonation global is set to before a checkpoint of unknown layout is loaded, so that one
# the checkpoint did not carry is told from one it did (see CpHSimulation.loadCheckpoint). No state
# and no lambda window puts a global there.
_NOT_IN_CHECKPOINT = -1.0e30

# How an OpenMM checkpoint begins (ContextImpl::createCheckpoint, unchanged from 8.2 to 8.5): these
# bytes, the platform's name, the number of particles, then every global parameter by name.
_CHECKPOINT_MAGIC = b"OpenMM Binary Checkpoint\n\x00"


# The opening tag of the integrator's parameters in a serialized State (a compound's holds one such
# element for each of its integrators), and the closing one.
_INTEGRATOR_PARAMETERS = re.compile(r"<IntegratorParameters\b[^>]*>")
_END_OF_THEM = "</IntegratorParameters>"


def _deserializedState(xml: str, compound: mm.CompoundIntegrator) -> mm.State:
    """
    The State that ``xml`` holds, as a Context that runs ``compound`` can take it.

    ``Simulation.saveState()`` writes the parameters of its integrator, whichever that is, and
    ``Context.setState()`` hands them to the integrator of its own Context, which stops at those of
    another kind. They are left out

    - for a compound that this package built. Its Langevin integrator has none, and those of its
      propagator are the program of the switch and the freeze mask, which belong to the simulation and
      not to the file: another engine, or the same one on another platform, runs another program;
    - where a single integrator wrote them. The state is then a plain simulation's, and what they can
      hold (the variables of a ``CustomIntegrator``, the chains of a ``NoseHooverIntegrator``) belongs
      to that integrator.

    A compound that the caller assembled is handed what another compound wrote.
    """
    tag = _INTEGRATOR_PARAMETERS.search(xml)
    if tag is not None and (isOwnCompound(compound) or "currentIntegrator=" not in tag.group()):
        end = tag.end() if tag.group().endswith("/>") else xml.rindex(_END_OF_THEM) + len(_END_OF_THEM)
        xml = xml[:tag.start()] + xml[end:]
    return mm.XmlSerializer.deserialize(xml)


def _readState(file: Any, compound: mm.CompoundIntegrator) -> mm.State:
    """
    The State in a file that ``saveState()`` wrote, given by its name, as a path object or opened, for
    a simulation that runs ``compound``.
    """
    if isinstance(file, (str, os.PathLike)):
        shown = f"'{os.fspath(file)}'"
        with open(file, "rb") as handle:
            data = handle.read()
    elif callable(getattr(file, "read", None)):
        shown = repr(file)
        data = file.read()
    else:
        raise TypeError(f"A saved state is given by the name of its file, as a path object or as an open file, not "
                        f"by {file!r}.")
    if isinstance(data, bytes):
        if data.startswith(_CHECKPOINT_MAGIC):
            raise ValueError(f"{shown} is a checkpoint and not a state: loadCheckpoint() loads it.")
        data = data.decode("utf-8", errors="replace")
    if "<State" in data and "</State>" not in data:
        # OpenMM reads such a file without a word, and leaves out what is missing: the velocities, say.
        raise ValueError(f"{shown} breaks off before the end of the state, as a file does whose writing or "
                         f"copying was stopped.")
    try:
        state = _deserializedState(data, compound)
    except Exception as error:
        raise ValueError(f"{shown} holds no state that saveState() wrote ({error}).") from None
    if not isinstance(state, mm.State):
        raise ValueError(f"{shown} holds a serialized {type(state).__name__}, and not a state that saveState() wrote.")
    return state


def _contextParameters(system: mm.System) -> Optional[Set[str]]:
    """
    The names of the parameters that a Context of ``system`` has, or None where they cannot be told.

    Asked of a Context made for the purpose, since a force names its own (a barostat's pressure, what a
    ``CustomCVForce`` has inside). The Reference platform makes one of a large system in a fraction of
    a second; one that it cannot make is left for the simulation's own Context to report.
    """
    try:
        context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    except Exception:
        return None
    return set(context.getParameters())


def _carriesStates(parameters: Mapping[str, float], what: str, lambdas: ProtonationLambdas, stacklevel: int) -> bool:
    """
    Whether the global parameters of a saved state or checkpoint hold the protonation states of the
    sites of ``lambdas``.

    ``False`` means that they hold none, which is said in a warning. Raises if they were written for
    other sites, or with a site between two states. ``what`` is what the messages call the file, and
    ``stacklevel`` the warning's, counted from the caller.
    """
    sites = lambdas.titrationSites
    own = lambdas.names()
    found = {name: value for name, value in parameters.items() if name.startswith(GLOBAL_PREFIX)}
    advice = "Build the simulation with the sites, in the order, it was saved with."
    if not found:
        if own:
            held = [int(site.currentState) for site in sites]
            warnings.warn(
                f"The {what} holds no protonation states (it was not saved by a constant-pH "
                f"simulation of these sites): the coordinates are loaded and every site keeps "
                f"the state it has, {held}."
                + (" (A plain simulation of the System that createSystem() makes runs with every site in "
                   "state 0.)" if any(held) else ""),
                UserWarning, stacklevel=stacklevel + 1)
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
    if saved_sites is not None and saved_sites != lambdas.identity():
        raise ValueError(
            f"The {what} was written for other titration sites than this simulation's: its "
            f"protonation states go by the same names, but they are those of other residues, or "
            f"of the same ones in another order, and would land on the wrong sites. " + advice)
    states = lambdas.decode(found)
    between = [index for index, state in enumerate(states) if state is None]
    if between:
        raise ValueError(
            f"In the {what}, "
            + "; ".join(
                f"site {index}, {sites[index].label}, sits between two protonation states ("
                + ", ".join(f"{name} = {found[name]:g}" for name in lambdas.siteNames(index))
                + ")" for index in between)
            + ". It was written in a lambda window of a calibration or while a switch was under "
              "way, so it holds no protonation state to continue from. To load it as it is, "
              "without touching the sites' states, use the base class's method, "
              f"openmm.app.Simulation.{'loadState' if what == 'state file' else 'loadCheckpoint'}"
              "(simulation, file).")
    return True


def _checkedState(file: Any, system: mm.System, lambdas: ProtonationLambdas, compound: mm.CompoundIntegrator,
                  parametersOfContext: Callable[[], Optional[Set[str]]], stacklevel: int) -> Tuple[mm.State, bool]:
    """
    Read a file that ``saveState()`` wrote and check it against a simulation of ``system`` that runs
    ``compound`` and whose sites are those of ``lambdas``, without loading anything.

    Returns the State, and whether it holds the protonation states of the sites (:func:`_carriesStates`,
    with its warning and its errors). What ``Context.setState()`` would refuse part way is refused here:
    another number of particles, and a parameter that nothing in the System has.
    ``parametersOfContext`` gives the names of those that there are.
    """
    state = _readState(file, compound)
    try:
        particles = len(state.getPositions(asNumpy=True))
    except Exception:                                   # serialized without its positions
        particles = system.getNumParticles()
    if particles != system.getNumParticles():
        raise ValueError(f"The state file holds {particles} particles, and the System has {system.getNumParticles()}: "
                         f"it is the state of another system.")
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
                f"The state file holds {', '.join(unknown)}, which no force of the System has (MonteCarloPressure is "
                f"a barostat's; that of a restraint has the name it was given). Add the force to the System or, if it "
                f"was there for the equilibration only, delete the name from the <Parameters> of the file.")
    return state, _carriesStates(parameters, "state file", lambdas, stacklevel + 1)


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


def _checkKinds(system: Any, titrationSites: Any, platform: Any) -> None:
    """Refuse what a script that was written for OpenMM's ``Simulation`` may give in the place of another thing."""
    if isinstance(titrationSites, mm.Platform):
        raise TypeError("The fourth argument of a CpHSimulation is the titration sites, "
                        "modeller.getTitrationSites(). The platform is given by keyword, platform=.")
    if not isinstance(system, mm.System):
        raise TypeError(f"system has to be an openmm.System, not {system!r}." + (
            " XmlSerializer.deserialize(open(file).read()) makes one from a file." if isinstance(system, str) else ""))
    if platform is not None and not isinstance(platform, mm.Platform):
        raise TypeError(f"platform has to be an openmm.Platform, not {platform!r}." + (
            f" Platform.getPlatformByName({platform!r}) returns it." if isinstance(platform, str) else ""))


def _checkedEngine(engine: Any) -> Any:
    """Return the engine a simulation is built with: the one given, or ``NCMCEngine()`` for ``None``.

    Anything else is refused, before the System is touched: a script may well hold the *name* of
    an engine, ``"hybrid"``, in a variable called ``engine``.
    """
    if engine is None:
        return NCMCEngine()
    if not isinstance(engine, (NCMCEngine, HybridGBEngine)):
        raise TypeError(f"engine has to be an NCMCEngine or a HybridGBEngine, not {engine!r}.")
    return engine


def _checkedReferenceEnergies(value: Any) -> Optional[ReferenceEnergies]:
    """
    What ``referenceEnergies=`` was given, as a table: the table itself, the one a path names, or
    ``None``. A mapping is refused: taken as energies by residue, the two blocks of a file would
    be two residues, and taken as a file, energies by residue would be no table at all.
    """
    if value is None or isinstance(value, ReferenceEnergies):
        return value
    if isinstance(value, (str, os.PathLike)):
        return ReferenceEnergies.load(value)
    if isinstance(value, Mapping):
        raise TypeError(
            "referenceEnergies takes a ReferenceEnergies or the path of a file, not a mapping: "
            "ReferenceEnergies.fromDict() makes a table of a mapping with the \"metadata\" and "
            "\"residues\" blocks of a file, and ReferenceEnergies({...}) one of energies by "
            "residue.")
    raise TypeError(f"referenceEnergies must be a ReferenceEnergies, the path of a file or None, "
                    f"got {type(value).__name__}.")


def _checkCompound(compound: mm.CompoundIntegrator, holdsAtoms: bool) -> None:
    """
    Refuse a compound integrator that cannot run a simulation, before anything is touched.

    Parameters
    ----------
    compound : openmm.CompoundIntegrator
        The compound integrator that was passed.
    holdsAtoms : bool
        Whether the switches hold atoms fixed: the engine's ``freeze`` names some, and there is a topology to
        find them in.

    Raises
    ------
    ValueError
        If it does not hold two integrators, if its propagator cannot hold atoms fixed where it has to, or if
        it is used as it is and another simulation has it.
    """
    count = compound.getNumIntegrators()
    if count != 2:
        raise ValueError(
            f"integrator is a CompoundIntegrator that holds {count} integrator{'s' if count != 1 else ''}, and "
            f"CpHSimulation takes one that holds two: the integrator of the dynamics (index 0) and the propagator "
            f"of the titration switches (index 1), as createCpHMDIntegrator() makes it. The "
            f"LangevinMiddleIntegrator of the dynamics alone is enough, too.")
    propagator = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    if holdsAtoms and not hasFreezeMask(propagator):
        raise ValueError(
            f"The propagator of the titration switches (index 1 of the CompoundIntegrator that was passed, a "
            f"{type(propagator).__name__}) cannot hold atoms fixed, as the engine's freeze= asks: it has no "
            f"per-atom variable {NCMC_MOBILE_VARIABLE!r}. createCpHMDIntegrator() makes one that has it, and "
            f"NCMCEngine(freeze=None) holds nothing fixed.")
    if not isOwnCompound(compound):              # (of one that this package built, a new one is made)
        refuseIntegratorInUse(compound)


def _checkFreezeAgainstConstraints(freeze, system, topology, titrationSites):
    """
    Refuse a constraint between an atom that a switch holds fixed and one that it moves.

    To keep the distance, the constraint would move the fixed atom as well, and by how much depends on the way that
    the switch went: run backwards, it does not return to where it began. ``"solute"`` has no such pair, as it holds
    every atom that is not water. ``"titratable"`` holds whole residues, and the bonds that join them to their
    neighbors are constraints under ``AllBonds`` and ``HAngles``.

    Raises
    ------
    ValueError
        If there is one.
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
                f"An engine with freeze='titratable' holds the residues of the sites fixed while the rest moves, and a "
                f"constraint of the System joins one of them to an atom that moves ({held.name} of {held.residue.name} "
                f"{held.residue.id} and {moving.name} of {moving.residue.name} {moving.residue.id}). It would not be "
                f"kept, and a switch could not be run backwards. Make the System with constraints=HBonds, or hold the "
                f"whole solute fixed: freeze='solute'.")


def _refuseUsedSystem(system) -> None:
    """
    Refuse a System that another simulation has prepared: its sites, their states and the globals that select
    them are written into its forces, and into every copy made of it since.

    Raises
    ------
    ValueError
        If it is one.
    """
    for force in system.getForces():
        if not hasattr(force, "getNumGlobalParameters"):
            continue
        names = [force.getGlobalParameterName(i) for i in range(force.getNumGlobalParameters())]
        if any(name == SITES_PARAMETER or name.startswith(GLOBAL_PREFIX) for name in names):
            raise ValueError(
                "This System was made for another simulation, which has written its titration sites into it. A "
                "System serves one simulation, and so does a copy that was made of it afterwards: call "
                "createSystem() again.")


def _refuseOtherCharges(system, titrationSites) -> None:
    """
    Refuse a System in which the charges of the titration sites stand in a second force.

    A simulation switches the parameters of the System's first ``NonbondedForce``. A generalized Born force, or a
    second nonbonded one, would keep those of the states that the System was built in, and the energy of every
    other state would be wrong.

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
                switched = True                          # the one that the simulation switches
                continue
            columns = (0, 2)                             # charge, sigma, epsilon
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
                f"The System has a {type(force).__name__} that holds charges of the titration sites, besides its "
                f"NonbondedForce. A simulation switches the NonbondedForce alone, so this force would keep the "
                f"protonation states that the System was built in. " + (
                    "Implicit solvent is not supported: leave its file out of the force field, and solvate the "
                    "structure in explicit water." if implicit else
                    "Put the charges and Lennard-Jones parameters of the sites into one NonbondedForce."))


def _checkFreezeAgainstMoveSet(freeze, moveSet):
    """Reject ``freeze=None`` when the move set can propose a geometry-dependent transfer.

    Nothing about NCMC needs atoms held fixed: the switch is a deterministic, volume-preserving,
    time-reversible map whatever the freeze selection (see
    :func:`protonica.integrator.selectFrozenAtoms`). What needs it is the *proposal*. The
    MoveSet pairs sites for a proton transfer on the minimum distance between their titrating
    hydrogens, and that pairing probability cancels between the forward and reverse moves only if
    the neighbor graph is identical at both ends of the switch. With nothing frozen the titrating
    hydrogens move as the charges change, the graph moves with them, and the cancellation, for which
    PairTransferMove's ``log_q`` has no term, no longer holds.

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
            f"An engine with freeze=None lets the whole system relax during the switch, which moves the "
            f"titrating hydrogens the MoveSet pairs sites by, so a proton transfer's pairing "
            f"probability no longer cancels between the forward and reverse moves. This "
            f"move set pairs with probability {pairProbability}"
            f"{' (the default)' if moveSet is None else ''}. Either pass "
            f"MoveSet(pairProbability=0.0) for a pure single-site titration, whose proposal "
            f"never reads the geometry, or give the engine freeze='titratable', which pins only the "
            f"residues hosting a site and so leaves the neighbor graph fixed while the rest of "
            f"the system relaxes."
        )


def _checkSitesAgainstTopology(topology, titrationSites) -> None:
    """Refuse titration sites that are not those of the topology.

    A site holds the index of its residue and, for each atom of its states, the atom's name and
    the index the atom had in the structure the site was built for. Every one of them has to be
    the atom of that name in the residue with that index, and the residue may hold no atom that
    the states do not name: they name every atom of their residue. Sites that were taken before
    the structure was changed (solvent, hydrogens or a membrane added before them, atoms deleted)
    do not fit it, nor do those of a residue that only looks like theirs (the same residue at a
    chain end, with the atoms of one), and a simulation built on them would switch the charges of
    other atoms, or leave an atom the charge of another residue template, without a word.

    Raises
    ------
    ValueError
        If a site's residue index is no residue of the topology; if an atom of one of its states is
        not the atom of that name in that residue; if the residue holds an atom that no state of
        the site names, or one name for two atoms; or if a state names an atom twice.
    """
    residues = list(topology.residues())
    advice = ("A site holds the indices that its atoms had when it was built: take the sites after the "
              "last change to the structure (modeller.getTitrationSites()) and give the simulation the "
              "topology of the same moment (modeller.topology).")
    for site in titrationSites:
        index = site.residueIndex
        if not _isWholeNumber(index) or not 0 <= index < len(residues):
            raise ValueError(
                f"The titration site {site.residueName} is of the residue with index {index!r}, and the "
                f"topology has {len(residues)} residues. {advice}")
        residue = residues[index]
        fits = (f"The titration site {site.residueName} of the residue with index {index} does not fit the "
                f"topology")
        held: Dict[str, int] = {}
        for atom in residue.atoms():
            if atom.name in held:
                raise ValueError(
                    f"{fits}: that residue of the topology ({residue.name} {residue.id}) holds two atoms "
                    f"named {atom.name!r}, and a site finds its atoms by their names.")
            held[atom.name] = atom.index
        named = set()
        for number, state in enumerate(site.protonationStates):
            twice = sorted(name for name, count in Counter(atom.name for atom in state.atoms).items()
                           if count > 1)
            if twice:
                raise ValueError(
                    f"The titration site {site.residueName} of the residue with index {index} names the "
                    f"atoms {twice} more than once in its state {number}. A state gives each atom of its "
                    f"residue one charge; of two entries for one atom the second would be written.")
            for atom in state.atoms:
                named.add(atom.name)
                if not _isWholeNumber(atom.index) or held.get(atom.name) != atom.index:
                    has = "has no index" if atom.index is None else f"has the index {atom.index!r}"
                    there = (f"holds that atom at index {held[atom.name]}" if atom.name in held
                             else "holds no atom of that name")
                    raise ValueError(
                        f"{fits}: its atom {atom.name!r} {has}, and that residue of the topology "
                        f"({residue.name} {residue.id}) {there}. {advice}")
        unnamed = [name for name in held if name not in named]
        if unnamed:
            raise ValueError(
                f"{fits}: that residue of the topology ({residue.name} {residue.id}) holds the atoms "
                f"{unnamed}, which the states of the site do not name, and the states of a site name every "
                f"atom of its residue, also those that are the same in each. {advice}")


# The titration sites that simulations have taken, and the protonation states of those sites (which a
# shallow copy of a site shares), by identity: neither is hashable. An entry goes with its object.
_TAKEN: Dict[int, "weakref.ref[Any]"] = {}


def _refuseTakenSites(titrationSites) -> None:
    """
    Refuse a titration site that another simulation has taken: the moves of each would change the
    states that the other one accounts for. The sites of a simulation that is gone are refused as
    well. They are in the states it left them in, and when it goes is not for the script to say.
    """
    for site in titrationSites:
        for piece in (site, *site.protonationStates):
            taken = _TAKEN.get(id(piece))
            if taken is not None and taken() is piece:
                raise ValueError(
                    f"The titration site {site.label} is one of a simulation that was made before, whose moves "
                    f"change its state. Every simulation takes sites of its own: modeller.getTitrationSites() "
                    f"makes new ones at every call, and sites made by hand are copied with "
                    f"copy.deepcopy(sites).")


def _takeSites(titrationSites) -> None:
    """Note that a simulation has these titration sites now (:func:`_refuseTakenSites`)."""
    for site in titrationSites:
        for piece in (site, *site.protonationStates):
            # (Both names are bound in it: at the end of the interpreter the module's are gone.)
            _TAKEN[id(piece)] = weakref.ref(piece, lambda gone, key=id(piece), taken=_TAKEN: taken.pop(key, None))


def _isWholeNumber(value: Any) -> bool:
    """Whether ``value`` is an index as a topology counts them: an integer, and no truth value."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _switchOnDevice(compoundIntegrator, titrationSites, driver, thermostat=False, virtualSites=False,
                    system=None, structural=None):
    """Return the compound integrator to run with, its propagator carrying the NCMC segment.

    The switching program is unrolled for one ``stepsPerSegment`` and carries one compute step
    per switching global, so it cannot be built where the caller builds the integrator: neither the
    sites nor the protocol are settled until here. It is built here instead, before the ``Context``
    freezes, so that every switch runs on the device whether or not the caller knew to ask.

    A compound integrator this package did not build cannot be reproduced faithfully and is
    returned untouched, to be driven segment by segment from Python. With ``virtualSites`` (a System
    with virtual sites on a platform that places them only at the end of a call; see
    :func:`~protonica.integrator.steppedSwitchNeeded`) the program is written one propagation step
    per call, so that no force is evaluated at virtual sites OpenMM has not yet placed. ``structural``
    is the script's own integrator, where the compound was wrapped from one: it is the one that runs.
    """
    rebuilt = rebuildWithNCMCSwitch(compoundIntegrator, titrationSites,
                                    driver.propagationKernel.stepsPerSegment,
                                    thermostat=thermostat,
                                    segmentOrder=driver.propagationKernel.segmentOrder,
                                    virtualSites=virtualSites, system=system, structural=structural)
    return compoundIntegrator if rebuilt is None else rebuilt


def _holdFixed(compoundIntegrator: mm.CompoundIntegrator, atoms: Optional[Iterable[int]], system: mm.System) -> None:
    """Have the propagator of the switches hold ``atoms`` fixed, if it can (``None``: it stays as it is)."""
    propagator = compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    if atoms is not None and hasFreezeMask(propagator):
        setFrozenAtoms(propagator, atoms, system.getNumParticles())


def _compoundTemperature(compoundIntegrator: mm.CompoundIntegrator) -> u.Quantity:
    """
    The temperature of a simulation: that of the integrator of its dynamics.

    Raises
    ------
    RuntimeError
        If that integrator has none (``VerletIntegrator``): the acceptance of a move needs it.
    ValueError
        If the integrator of the switches has one too, and another. (The one of a constant-pH
        compound conserves the energy and has none.)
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
    """Return a number of MD steps between two events as a whole number of at least one, or refuse it."""
    return checkedCount(value, name, least=1, of=" of MD steps",
                        hint="; for sweeps with no dynamics between them, call titrate()")


def _checkedSaveTarget(file: Any, name: str, nothing: Any) -> Any:
    """
    Return what ``saveCheckpoint()`` and ``saveState()`` take for a file, a name or an object with
    ``write()``, or refuse what they could not write to. A path object is turned into its name.
    ``nothing`` is what the method writes, of length zero:
    ``b""`` for a checkpoint, which is bytes, and ``""`` for a state, which is text.

    Checked before a run that writes only at its end, because the base methods would find out
    then, with the run made and nothing to continue it from.
    """
    if file is None:
        return None
    if isinstance(file, os.PathLike):
        file = os.fspath(file)
    if isinstance(file, str):
        if not os.path.basename(file):
            raise ValueError(f"{name} is {file!r}, which names no file.")
        if os.path.isdir(file):
            raise IsADirectoryError(f"{name} is '{file}', which is a directory.")
        # The directory as the operating system reads it: '..' behind a symbolic link is the
        # directory above what the link points to, not the one the link is in.
        try:
            directory = os.path.realpath(os.path.dirname(file) or os.curdir)
        except ValueError as error:                        # a name that no directory can have
            raise ValueError(f"{name} is {file!r}, which names no file ({error}).") from None
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"{name} is '{file}', and the directory '{directory}' does not exist.")
        if not os.access(directory, os.W_OK | os.X_OK):    # to make a file in it takes both
            raise PermissionError(f"{name} is '{file}', and the directory '{directory}' cannot be written to.")
        # The rest is asked of the file system, in the way the file will be written: under a
        # temporary name beside it, '<file>.<number>.tmp', that is then renamed (OpenMM's
        # safesave). A name too long for that, or one the file system does not take, is found here.
        # ``probe`` is the temporary file while this call has one to remove: it is named before it
        # is made, so that an interrupt which comes when it has just been made does not leave it.
        probe = None
        try:
            for number in itertools.count():
                candidate = f"{file}.{number}.tmp"
                if os.path.lexists(candidate):             # another's, or left from another time
                    continue
                try:
                    probe = candidate
                    with open(candidate, "x"):
                        pass
                except FileExistsError:                    # another made it first: it stays
                    probe = None
                    continue
                os.remove(candidate)
                probe = None
                break
        except ValueError as error:                        # a name that no file can have
            raise ValueError(f"{name} is {file!r}, which names no file ({error}).") from None
        except OSError as error:
            raise OSError(error.errno, f"{name} is '{file}', which cannot be written beside "
                                       f"('{file}.{number}.tmp': {error.strerror})") from None
        finally:
            if probe is not None:                          # stopped with the file made, or not made
                try:
                    os.remove(probe)
                except (OSError, ValueError):              # not there, or a name no file can have
                    pass
        return file
    if not callable(getattr(file, "write", None)):
        raise TypeError(f"{name} has to be a file name or an open file, not {file!r}.")
    # An open file is asked to write nothing, which a file that is closed, opened for reading, or
    # of the other kind (text for a checkpoint, bytes for a state) refuses as it would the data.
    kind = "bytes" if isinstance(nothing, bytes) else "text"
    try:
        file.write(nothing)
    except TypeError:
        raise TypeError(f"{name} has to be a file that takes {kind}, which is what is written to "
                        f"it; {file!r} does not.") from None
    except (OSError, ValueError) as error:
        raise ValueError(f"{name} cannot be written to ({error}): {file!r}.") from None
    return file


def _directoryEntry(name: str) -> str:
    """The entry of a directory that a file's name stands for, the same for every name of that entry:
    what a file that is written under another name and renamed takes the place of."""
    directory = os.path.realpath(os.path.dirname(name) or os.curdir)
    return os.path.join(directory, os.path.basename(name))


def _savedInOnePlace(first: Any, second: Any) -> bool:
    """
    Whether two files to save to, as :func:`_checkedSaveTarget` returns them, are one, so that
    what is saved to the first would be lost to what is saved to the second.

    A named file is written under a temporary name and renamed into place, which replaces the
    entry of its directory, a symbolic link included, and not the file that was there. Two names
    are therefore one place if they are the same entry of the same directory (two links to one
    file are two places, and both come out whole), and a name and an open file if that entry is
    the open file itself: the renaming would leave the open file without a name, and what is
    written to it in no file. Two open files are one if they are open on the same file. What has
    no file of the operating system's behind it (a ``BytesIO``) is a place of its own.
    """
    def status(file: Any) -> Any:
        try:
            return os.lstat(file) if isinstance(file, str) else os.fstat(file.fileno())
        except (AttributeError, OSError, TypeError, ValueError):    # no such file yet, or no file at all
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
    Check the arguments of ``runForClockTime()``, a simulation's or a replica exchange's, before
    anything runs, and return them as they are worked with: the two times in seconds (``None`` for a
    ``checkpointInterval`` left out), and the two files as :func:`_checkedSaveTarget` returns them.
    """
    seconds = 3600.0 * inUnit(time, "hour", "time")
    every = inUnit(checkpointInterval, "hour", "checkpointInterval", optional=True)
    if not seconds >= 0.0:                                 # a negative time, and one that is no number
        raise ValueError(f"time has to be a clock time of zero or more, not {time!r}.")
    if every is not None:
        every *= 3600.0
        if not every > 0.0:
            raise ValueError(f"checkpointInterval has to be a clock time above zero, not {checkpointInterval!r}.")
    checkpointFile = _checkedSaveTarget(checkpointFile, "checkpointFile", b"")
    stateFile = _checkedSaveTarget(stateFile, "stateFile", "")
    for name, file in (("checkpointFile", checkpointFile), ("stateFile", stateFile)):
        if every is not None and file is not None and not isinstance(file, str):
            raise ValueError(f"checkpointInterval= needs {name} by its name, not as an open file: an open file would "
                             f"get one writing behind the other, and the first, the oldest, is what is loaded from it.")
    if _savedInOnePlace(checkpointFile, stateFile):
        if isinstance(checkpointFile, str) and isinstance(stateFile, str):
            raise ValueError(f"checkpointFile and stateFile are the same file, '{stateFile}': the "
                             f"state would replace the checkpoint.")
        raise ValueError(f"checkpointFile and stateFile are the same file ({checkpointFile!r} and "
                         f"{stateFile!r}): what is saved to one would be lost to the other.")
    return seconds, every, checkpointFile, stateFile


#: The arguments of the constructor that a simulation keeps under no attribute of the same name, and what a
#: script that assigns one may be after.
_GIVEN_TO_THE_CONSTRUCTOR = {
    "referenceEnergies": "One energy is changed with setReferenceEnergy(), and getReferenceEnergies() returns all.",
    "moveSet": "The moves are those of the move set that the simulation was made with.",
    "prescreen": "The moves are screened, or not, as the simulation was made.",
    "platform": "The simulation computes where it was made.",
    "platformProperties": "The simulation computes as it was made.",
    "state": "A saved state is loaded with loadState().",
}


def _runsInSinglePrecision(context: mm.Context) -> bool:
    """
    Whether a Context computes in single precision, as CUDA, HIP and OpenCL do if they are asked to.
    The CPU and Reference platforms offer no choice, and to ask them for the value of a property that
    they do not have is an error, so the names are asked first.
    """
    platform = context.getPlatform()
    return ("Precision" in platform.getPropertyNames()
            and platform.getPropertyValue(context, "Precision") == "single")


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


def _seedStreams(seed: int) -> Tuple[Random, int]:
    """Derive what a simulation draws from, from its seed: the generator of its Monte Carlo
    decisions, and the random number seed of its dynamics. That one lies below -2**30, which tells it
    from a seed that a script set (:func:`~protonica.integrator.isDerivedSeed`); to OpenMM it is a seed
    like any other but 0, which it reads as "draw one".

    The two come from separate children of one ``numpy.random.SeedSequence``, so that neither
    repeats the other's numbers and two seeds that differ in one bit give unrelated streams.
    """
    decisions, dynamics = np.random.SeedSequence(seed).spawn(2)
    words = decisions.generate_state(4)                       # 128 bits, as 32-bit words
    generator = Random(sum(int(word) << (32 * i) for i, word in enumerate(words)))
    return generator, -2**30 - 1 - int(dynamics.generate_state(1)[0]) % (2**30 - 1)


class CpHSimulation(Simulation):
    """
    Constant-pH molecular dynamics simulation, extending :class:`openmm.app.Simulation`.

    A ``CpHSimulation`` couples ordinary structural MD to semi-grand-canonical protonation
    sampling: between blocks of MD it makes titration sweeps that (de)protonate the titratable
    sites at a fixed solution pH. It is driven by three verbs. :meth:`~openmm.app.Simulation.step`
    is dynamics, as in OpenMM, and never titrates; :meth:`titrate` makes one sweep, in which
    every site attempts a change of state once; :meth:`run` alternates them, with a sweep
    whenever the step count reaches a multiple of :attr:`titrationInterval`.
    :meth:`runForClockTime` is :meth:`run` for a wall-clock budget.

    Typical use::

        integrator = LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 2*femtoseconds)
        simulation = CpHSimulation(topology, system, integrator, titrationSites, pH=7.0,
                                   titrationInterval=500, platform=platform)
        simulation.context.setPositions(positions)
        simulation.minimizeEnergy()              # optional, as for any Simulation
        simulation.context.setVelocitiesToTemperature(simulation.temperature)
        simulation.reporters.append(ProtonationReporter("states.pro", 500, systemName="my_system"))
        simulation.run(500_000)                  # a titration sweep every 500 steps

    Collaborators, each owning one concern:

    * :attr:`protonation` -- :class:`~protonica.protonation.ProtonationController`, writes
      protonation-state parameter changes into the Context.
    * :attr:`titration` -- :class:`~protonica.titration.TitrationManager`, the Monte Carlo
      driver that proposes and accepts/rejects each NCMC titration move.
    * :attr:`nonbondedForce` -- the system's ``NonbondedForce``, whose per-particle and
      scaled 1-4 parameters the switching protocol interpolates.

    Reporters attached to :attr:`reporters` write during the dynamics, exactly as for a plain
    :class:`~openmm.app.Simulation`; at a step where a report and a sweep fall together the
    report comes first. The protonation states are recorded by one of them, a
    :class:`~protonica.reporters.ProtonationReporter`, in a crash-safe log. A trajectory file
    stores neither the pH nor the protonation states of its frames; wrap its reporter in a
    :class:`~protonica.reporters.FrameLogReporter` to have them written beside it, frame by frame.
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
        Construct a CpH simulation object.

        Parameters
        ----------
        topology : app.Topology
            System topology.
        system : openmm.System
            System containing forces, parameters, and constraints.
        integrator : openmm.LangevinMiddleIntegrator or openmm.CompoundIntegrator
            The integrator of the structural dynamics, built as in any OpenMM script: a
            ``LangevinMiddleIntegrator``. The simulation puts it into a compound integrator
            (:attr:`compoundIntegrator`) beside the propagator of the switches, which takes over
            its step size, constraint tolerance, force groups and random number seed. It stays the
            script's, as :attr:`integrator`, and what is set on it later is in force, as in OpenMM:
            the temperature, the friction, the step size and the tolerance for the dynamics from
            the next step on and for the titration from the next sweep on. Its force groups are set
            before the simulation is made, because the program of the switches is written for them.
            It serves this simulation alone: another one needs an integrator of its own.

            A random number seed that is set on it (``setRandomNumberSeed``) is put on what else
            draws random numbers: on an ``AndersenThermostat`` of the System, because the two cannot
            be seeded one by one (:func:`~protonica.integrator.compoundRandomSeed`), and on a
            barostat that has none. It stays on these forces, so a copy of the System that is made
            afterwards hands it on to another simulation. Where none is set, the one derived from
            ``seed`` takes its place.

            A ``CompoundIntegrator`` is taken too. It has to hold exactly two integrators, the one of
            the structural dynamics at index 0 and the propagator of the NCMC segments at index 1.
            One from :func:`~protonica.integrator.createCpHMDIntegrator` is rebuilt here, with its
            settings preserved, so that its propagator carries the whole switching segment and the
            switch runs on the device (see :func:`~protonica.integrator.rebuildWithNCMCSwitch`).
            A random number seed set on either of its integrators counts for both, and two different
            ones are refused. The force groups set on its structural integrator are the propagator's
            too (:func:`~protonica.integrator.compoundForceGroups`).
            The rebuilt compound is the one bound to the ``Context`` and the one
            :attr:`compoundIntegrator` holds, so a reference kept to the integrator passed in is
            not the integrator in use. A compound assembled by the caller is used as it is, seeds
            and force groups included, serves this simulation alone, and has its switches driven
            segment by segment from Python. To hold atoms fixed (the engine's ``freeze``), its
            propagator needs the per-atom variable ``mobile``, which multiplies what moves an atom.
        titrationSites : list of TitrationSite
            The titration sites, as :meth:`~protonica.modeller.CpHModeller.getTitrationSites` hands
            them out. They have to be those of ``topology``: a site holds the indices of its atoms,
            so the sites are taken after the last change to the structure, and the topology at the
            same moment (a simulation built with ``topology=None`` is not checked). The states of
            a site name every atom of its residue, also the atoms that are the same in each: a
            site that is made by hand does so too. The simulation takes them over, and its moves
            change their states: another simulation, a later one as well, needs sites of its own
            (``getTitrationSites()`` makes new ones at every call). An empty list is taken with a
            :class:`UserWarning`. Everything after it is passed by keyword.
        pH : float, optional
            The solution pH the titration moves are decided at (:attr:`pH`). It can be left out
            and assigned later, before the first sweep; a pH replica exchange assigns it itself.
        titrationInterval : int, default=500
            The number of MD steps between two titration sweeps of :meth:`run`
            (:attr:`titrationInterval`): a sweep is made whenever the simulation's step count
            reaches a multiple of it. With a 2 fs step the default is a sweep every picosecond.
        engine : NCMCEngine or HybridGBEngine, optional
            How a titration move is carried out, as one object. An
            :class:`~protonica.ncmc.NCMCEngine` holds the length of the nonequilibrium switch, what
            is held fixed while it runs and what a rejection does to the velocities; ``None`` (the
            default) is ``NCMCEngine()``, 400 perturbation steps of 50 MD steps each with the
            solute held fixed. An engine that holds nothing fixed (``freeze=None``) is accepted
            only when ``moveSet`` cannot propose a transfer (``pairProbability=0.0``), because
            with the titrating hydrogens free the pairing probability no longer cancels forward
            against reverse. The legacy :class:`~protonica.hybrid.HybridGBEngine` titrates by
            Amber's hybrid explicit/implicit-solvent scheme instead (see :mod:`protonica.hybrid`):
            each move is decided on the Generalized Born energy change of the solute stripped of
            its solvent, and only an accepted move touches the explicit system. It needs
            ``topology``. The engine in force is :attr:`engine`.
        moveSet : MoveSet, optional
            The moves a titration sweep is made of (:class:`~protonica.moves.MoveSet`). ``None``
            (the default) is ``MoveSet()``: every site attempts a single-site move, and neighboring
            sites a proton transfer between them with a probability of 25 %.
            ``MoveSet(pairProbability=0.0)`` is the titration by single-site moves alone, the only
            one an engine that holds nothing fixed accepts. Forwarded to :class:`TitrationManager`.
        prescreen : InherentPKaPrescreen, optional
            Pre-screen every titration move on its inherent pKa before the switch is run, the
            two-step scheme of Chen and Roux (see :mod:`protonica.prescreen`). ``None`` (the
            default) runs every switch. Exact for any inherent pKa and leniency; it only changes
            how many switches are run. Forwarded to :class:`TitrationManager`.
        referenceEnergies : ReferenceEnergies, str or os.PathLike, optional
            The table of reference energies the moves are decided with. ``None`` (the default)
            finds the bundled table that belongs to the simulation
            (:func:`~protonica.referenceenergies.findReferenceEnergies`): the one calibrated for
            the force field its titration sites were made from, for its water model, and for the
            model of its engine (the engine's ``referenceModel``). Those of the NCMC engine are for
            a System with a lattice sum (``nonbondedMethod=PME``, which is not the default of
            ``createSystem``). Where one of the three cannot be told from the data, where no table
            is bundled for them, where the System has no lattice sum, or where the table does not
            hold every titratable proton of the sites, the simulation is not made, and the error
            says what was found and which tables there are: no other table is used in its place.

            A table that is passed is used as it is: a
            :class:`~protonica.referenceenergies.ReferenceEnergies`, or the path of a file in its
            schema, which is read with :meth:`ReferenceEnergies.load
            <protonica.referenceenergies.ReferenceEnergies.load>` (a bundled table goes by its
            name there, ``"amber10_tip3p/charge_accumulation.json"``). Where it names a force
            field, a water model or a model and the simulation's data answer otherwise, a
            :class:`UserWarning` says so, and so it does for a table of the bundled one's model
            and a System without a lattice sum, and for a table of the hybrid engine that
            records another GB salt, dielectric constant or carboxylate radius than the engine's;
            whether it holds a value for every site is not asked before a move needs one.

            Of either table, a :class:`UserWarning` says at the first sweep if it was calibrated at
            a temperature that is more than 2 K from that of the simulation then: the energies
            depend on it. The salt in the box is not compared with the ionic strength that a table
            records.

            The simulation keeps a copy of its own, which is read with
            :meth:`getReferenceEnergies` and :meth:`getReferenceEnergy` and changed with
            :meth:`setReferenceEnergy`.
        seed : int, optional
            The seed of every random number the simulation draws (:attr:`seed`): the Monte Carlo
            side from its own generator (:attr:`random`), and the dynamics from a random number
            seed derived from it, which is put on the two integrators, on an Andersen thermostat
            and on a barostat. ``None`` (the default) draws a seed afresh and keeps it in
            :attr:`seed`, so that the run can be repeated by passing that number. Zero is a seed
            like any other. A random number seed the caller set on the integrator
            (``setRandomNumberSeed``, any number but 0 and those below -2**30, where the derived
            ones lie) is kept for the dynamics, and so is one set on a barostat; a
            compound integrator the caller assembled is left as it is, and ``seed`` then covers
            the Monte Carlo side only. Python's ``random.seed`` does not reach the simulation.
        platform : openmm.Platform, optional
            Compute platform (CUDA, HIP, OpenCL, CPU). ``None`` (the default) takes the one that
            OpenMM would take, the fastest that works.
        platformProperties : dict, optional
            Platform-specific configuration, for the ``platform`` that is named with it. On a GPU the
            simulation computes in mixed precision, and not in single, OpenMM's default, unless a
            precision is named here (``{"Precision": "double"}``): in single precision round-off
            biases the switches of the :class:`~protonica.ncmc.NCMCEngine`, and a
            :class:`UserWarning` says so where that engine is to run in it.
        state : str, os.PathLike or file, optional
            A file that :meth:`saveState` wrote. The simulation starts from it as after
            :meth:`loadState`: with its positions, velocities, box, step count and time, and with
            the protonation states that it holds for the sites, whichever engine the simulation
            that saved it had. A plain :class:`openmm.app.Simulation` of the same system writes
            one as well; it holds no protonation states, the sites keep the ones they have, and a
            warning says so. (Such a simulation runs with every site in the first state that the
            force field lists, a histidine doubly protonated. To equilibrate in the states that
            the sites start in, use :meth:`~openmm.app.Simulation.step`, which does not titrate.)
            The temperature and the pressure of a
            barostat come from the file. The pH does not, and the random numbers do not go on
            from it: a run that is given the ``seed`` of the one before repeats its random numbers.

        Raises
        ------
        TypeError
            If ``integrator`` is neither a ``LangevinMiddleIntegrator`` nor a ``CompoundIntegrator``,
            ``seed`` or ``titrationInterval`` is not a whole number, or ``engine`` is not an engine;
            if ``system`` is no ``System`` (the name of a file, say) or ``platform`` no ``Platform``;
            if ``referenceEnergies`` is a mapping (:meth:`ReferenceEnergies.fromDict
            <protonica.referenceenergies.ReferenceEnergies.fromDict>` makes a table of one) or
            anything else that is neither a table nor a path.
        FileNotFoundError
            If ``referenceEnergies`` is a path that names no file, here or among the bundled
            tables, or if there is no file ``state``.
        ValueError
            If no ``referenceEnergies`` are given and the bundled table of the simulation cannot
            be found or cannot serve it (see ``referenceEnergies``); if ``integrator`` is that of
            another simulation, or a ``CompoundIntegrator`` that does not hold two integrators or whose
            propagator cannot hold atoms fixed where the engine's ``freeze`` names some;
            if ``seed`` is negative or ``titrationInterval`` is less than one;
            if ``platformProperties`` come without a ``platform``, or the device of the platform that is
            named computes in single precision only (a GPU of Apple) and they do not ask for that;
            if ``system`` was made for another simulation, or is a copy of one that was;
            if a titration site does not fit ``topology``: its residue index is no residue of the
            topology, an atom of one of its states is not the atom of that name in that residue (the
            sites were taken before the structure was last changed), the residue holds an atom that
            the states do not name, or one name for two atoms, or a state names an atom twice; if a
            titration site is one that another simulation was given; if the simulation cannot start
            from ``state`` (see :meth:`loadState`).
        NotImplementedError
            If ``system`` holds charges or Lennard-Jones parameters of the titration sites in a second force
            besides its ``NonbondedForce``, the generalized Born force of an implicit solvent above all: the
            simulation switches the ``NonbondedForce`` alone.
        """
        _checkKinds(system, titrationSites, platform)
        seed = _resolveSeed(seed)
        decisions, dynamicsSeed = _seedStreams(seed)
        pH = _checkedPH(pH)
        titrationInterval = _checkedInterval(titrationInterval)
        engine = _checkedEngine(engine)
        referenceEnergies = _checkedReferenceEnergies(referenceEnergies)
        # What the body reads of it: the selection held fixed, and the hybrid engine's settings if
        # it is that engine (the NCMC engine otherwise).
        freeze = engine.freeze
        hybrid = engine if isinstance(engine, HybridGBEngine) else None
        # A stock Langevin integrator, as any OpenMM script builds one, is wrapped here: read into a
        # compound now, and taken into the one that runs at the end, when nothing can refuse the call
        # any more (OpenMM gives an integrator to a compound for good).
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
        # Checked before anything is touched: registering the parameter offsets below mutates the
        # caller's System, so an argument combination that cannot work must be rejected while the
        # System is still pristine and the call can simply be retried.
        _checkFreezeAgainstMoveSet(freeze, moveSet)
        # The sites have to be those of the topology: every atom of their states the atom of that
        # name in their residue. (A simulation built without a topology has nothing to compare with.)
        if topology is not None:
            _checkSitesAgainstTopology(topology, titrationSites)
        _checkFreezeAgainstConstraints(freeze, system, topology, titrationSites)
        _refuseTakenSites(titrationSites)
        _refuseUsedSystem(system)
        _refuseOtherCharges(system, titrationSites)
        if not len(titrationSites):
            warnings.warn(
                "This simulation is given no titration site, so its sweeps change nothing. "
                "modeller.getTitrationSites() is empty where addTitratableHydrogens() found nothing to titrate.",
                UserWarning, stacklevel=2)
        # For a compound that is rebuilt below: one seed for its integrators and an Andersen
        # thermostat, and one set of force groups for the dynamics and the switch.
        integratorSeed = compoundRandomSeed(compoundIntegrator, system)
        groups = compoundForceGroups(compoundIntegrator)
        temperature = _compoundTemperature(compoundIntegrator)
        if hybrid is not None:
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
            for site in titrationSites:
                for atom_index in {a.index for s in site.protonationStates for a in s.atoms
                                   if a.index is not None}:
                    lj = {(a.nonbondedParams.sigma, a.nonbondedParams.epsilon)
                          for s in site.protonationStates for a in s.atoms if a.index == atom_index}
                    if len(lj) > 1:
                        raise NotImplementedError(
                            f"The site {site.label} changes Lennard-Jones "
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
            # Found here, before the System is mutated below: the bundled table of the sites'
            # force field, the water and the engine's model, or an error that says what was found.
            referenceEnergies = findReferenceEnergies(titrationSites, topology, system, engine)
        else:
            # A table that is passed is used as it is; what it says of itself is compared with
            # the run, and a difference is told, not refused. (Its temperature is compared when the
            # simulation titrates: a script may heat it first, see _followIntegrator.)
            differing = _disagreements(referenceEnergies, titrationSites, topology, system, engine)
            if differing:
                warnings.warn(
                    f"The table passed as referenceEnergies= says of itself what this simulation "
                    f"does not bear out: {'; '.join(differing)}. It is used as it is.",
                    UserWarning, stacklevel=2)

        saved = None
        if state is not None:
            # Read and checked here, against the System as it was handed in; loaded at the end.
            saved = _checkedState(state, system, ProtonationLambdas(titrationSites), compoundIntegrator,
                                  lambda: _contextParameters(system), stacklevel=2)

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

        # The last that can refuse the call while the System is as it was handed in: a platform that does
        # not work here. The program of the switch, below, is chosen by the platform as well.
        platform, platformProperties = inMixedPrecision(platform, platformProperties, system, stacklevel=3)
        if hybrid is not None and (hybrid.platform is not None or hybrid.platformProperties):
            inMixedPrecision(hybrid.platform, hybrid.platformProperties)            # (and once more for the GB model)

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
            replaced = attachStateDependentTerms(system, topology, titrationSites)
            bindNonbondedExceptions(nonbondedForce, topology, titrationSites, moved=replaced.movedExceptions())
        elif hasStateDependentTerms(titrationSites):
            raise ValueError("The titration sites switch bonded terms with their state, which needs "
                             "the topology; pass topology=.")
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
        # The driver is this simulation's own, made by the engine (a driver passed to the engine
        # is used as it is). Under the hybrid engine the propagator carries the hybrid move's
        # post-acceptance step instead: one instantaneous segment followed by the relaxation.
        driver = hybrid.relaxationDriver() if hybrid is not None else engine.createDriver()
        rebuilt = _switchOnDevice(
            compoundIntegrator, titrationSites, driver,
            thermostat=hybrid is not None and hybrid.relaxationThermostat,
            virtualSites=steppedSwitchNeeded(system, platform), system=system,
            structural=integrator if wrapped else None)
        if rebuilt is not compoundIntegrator and integratorSeed == 0:
            # The caller seeded nothing, so the simulation's seed decides the dynamics too. Only
            # for the compound rebuilt here: one the caller assembled is the caller's to seed.
            integratorSeed = dynamicsSeed
            for index in range(rebuilt.getNumIntegrators()):
                rebuilt.getIntegrator(index).setRandomNumberSeed(integratorSeed)
        madeHere = rebuilt is not compoundIntegrator
        compoundIntegrator = rebuilt
        seedAndersenThermostats(system, integratorSeed)
        seedBarostats(system, integratorSeed)

        # Freeze the chosen selection during each NCMC switch so only the complement (by default
        # the solvent water) relaxes. The mask lives on the NCMC integrator (index 1) alone, so
        # regular MD at index 0 still moves every atom. freeze=None pins nothing, which is legal
        # only for a move set that never reads the geometry (checked above). Without a topology there
        # is nothing to resolve the selection against, and nothing is frozen (synthetic test systems).
        # The mask is written before there is a Context, because it is then what Context.reinitialize()
        # goes back to; but not on a compound that the caller assembled, which may have had a Context
        # that is gone (OpenMM would look into it, and only making another one tells).
        frozenAtoms = None if topology is None else selectFrozenAtoms(topology, freeze, titrationSites=titrationSites)
        if madeHere:
            _holdFixed(compoundIntegrator, frozenAtoms, system)

        try:
            super().__init__(topology, system, compoundIntegrator, platform, platformProperties)
        except mm.OpenMMException as error:
            if "already bound to a context" not in str(error):
                raise
            # (Nothing tells before that an integrator had a Context which is gone: refuseIntegratorInUse.)
            raise ValueError(
                "The integrator was that of a simulation that is gone, and an OpenMM integrator serves one simulation. "
                "This shows only as the Context is made, when the System has been prepared for this simulation: make "
                "both anew, the integrator and the System.") from error
        # The script's integrator is the simulation's, as in OpenMM: it is the one of the compound
        # that propagates the dynamics, so step() calls it, and what is set on it is in force.
        if wrapped:
            self.integrator = integrator
        # The hybrid engine decides its moves on two energies of the solute alone, and not on the
        # work of a switch, a sum of small differences between energies of the whole box.
        if hybrid is None and _runsInSinglePrecision(self.context):
            warnings.warn(
                "This simulation computes in single precision. The work of a titration switch is a sum "
                "of small differences between large energies, and in single precision its round-off "
                "biases the acceptance of the moves, and the reference energies of a calibration. Leave "
                "\"Precision\" out of platformProperties= for mixed precision.",
                UserWarning, stacklevel=2)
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
        MD, index 1 the NCMC switches. This is the compound built for the switching protocol (see
        :func:`~protonica.integrator.rebuildWithNCMCSwitch`). A ``LangevinMiddleIntegrator`` passed to
        the constructor is itself at index 0; a compound that was passed is not the one in use, unless
        the caller assembled it.
        """

        # What _followIntegrator compares the integrators with: whether the switches have the step
        # size and the tolerance of the dynamics, the force groups that the program of the switch was
        # made for (None: a compound the caller assembled), and the temperature the GB model of the
        # hybrid engine is made for below.
        self._oneStepSize = wrapped
        self._forceGroups = groups
        self._builtTemperature = temperature
        self._saidOfTemperature = False

        if not madeHere:
            _holdFixed(compoundIntegrator, frozenAtoms, system)
        self.frozenAtoms = frozenAtoms

        # store protonation control in a dedicated object
        self.protonation  = ProtonationController(self, titrationSites)

        # store titration metadata in a dedicated object
        self._titration_data = TitrationData(titrationSites)

        # store titration control (the move set builds each NCMC stage's proposal sweep;
        # defaults to the two-move base -- single-site + 25% neighbor pair transfers)
        self._engine = engine
        self._driver = driver
        self.titration = TitrationManager(self, moveSet=moveSet,
                                          referenceEnergies=referenceEnergies,
                                          prescreen=prescreen)

        # Solution pH for the acceptance bias; unset (reading it raises) until it is given.
        self._pH: Optional[float] = None
        self.pH = pH
        self._titrationInterval = titrationInterval

        # Whether the switching propagator is one this package built. Its program variables are this
        # simulation's, and so is the mask of the atoms held fixed, also on a caller's own propagator. A
        # saved state or a checkpoint carries them next to the coordinates, so loadState and
        # loadCheckpoint keep them across a load. The other variables of a caller's propagator take
        # whatever a load gives them.
        self._owns_propagator = isOwnPropagator(self.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX))

        if saved is not None:
            self._setState(*saved)
        _takeSites(titrationSites)

    @property
    def titrationSites(self) -> List[TitrationSite]:
        """The titration sites, in the order they were given. Every list with an entry for each
        site has it: :meth:`getProtonationStates`, the records of a protonation log, the exchange
        of a pH replica exchange."""
        return self.titration.titrationData.titrationSites

    @property
    def temperature(self) -> float:
        """The temperature of the simulation in kelvin, read from the integrator of its dynamics
        (``integrator.getTemperature()``), where it is changed as well: ``integrator.setTemperature()``
        is in force from the next step on, and for every sweep after it."""
        return self.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).getTemperature().value_in_unit(u.kelvin)

    @temperature.setter
    def temperature(self, value: Any) -> None:
        raise AttributeError("The temperature is that of the integrator, and is changed there: "
                             "integrator.setTemperature(temperature).")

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
    def random(self) -> Random:
        """The ``random.Random`` every Monte Carlo decision of the simulation is drawn from. It
        decides which sites pair, in which order they are visited, what each proposes, and whether
        a move is accepted, and it gives each draw of new velocities by the engine
        (``rejectionVelocities="reinitialize"``) its seed.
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
        :meth:`run` or :meth:`titrate` continues from the saved protonation states. (The base
        method restores the Context alone, and the next of them would then put the sites back into
        the states the simulation was built in.)

        A state that a plain :class:`~openmm.app.Simulation` of the same system saved is loaded as
        well, whatever its integrator was. It holds no protonation states, and the sites keep theirs.
        Such a simulation runs with every site in the first state that the force field lists; one that
        is to equilibrate in the states the sites start in is this class, with
        :meth:`~openmm.app.Simulation.step`, which does not titrate.

        What is this simulation's and not the file's is kept as it was before the load: the
        structural integrator stays the current one, and the switching propagator keeps its freeze
        mask and its program, even if the file was written under another engine, ``freeze`` or
        switch length. Everything else comes from the file, as for any OpenMM simulation, which
        includes the temperature and pressure of a barostat. The solution pH is not part of a saved
        state; assign it (:attr:`pH`).

        The file is checked before anything is loaded, and a file that is refused leaves the
        simulation as it was.

        Parameters
        ----------
        file : str, os.PathLike or file
            The state file: its name, a path object, or the open file.

        Raises
        ------
        ValueError
            If the file holds no state, or breaks off before its end, or is of another number of
            particles, or holds a parameter of a force that the System does not have (a barostat, a
            restraint);
            if it was written for other titration sites than this simulation's (other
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
        simulation, file)``, and note that :meth:`run` and :meth:`titrate` then start from the
        sites' own states. ``Context.setState`` bypasses this method in the same way. Following it
        with :meth:`ProtonationController.pullCurrentState
        <protonica.protonation.ProtonationController.pullCurrentState>` takes the protonation states
        over and nothing else: the freeze mask and the switch program are then the file's.
        """
        self._setState(*_checkedState(file, self.system, self._lambdas, self.compoundIntegrator,
                                      lambda: set(self.context.getParameters()), stacklevel=2))

    def _setState(self, state: mm.State, carried: bool) -> None:
        """Load a State that :func:`_checkedState` has read, or leave the simulation as it was."""
        kept = self._switchSettings()
        backup = self.context.createCheckpoint()
        try:
            # OpenMM applies the coordinates and the step count first and may still refuse what
            # follows (the parameters of the integrators), hence the way back.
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
        file : str, os.PathLike or file
            The checkpoint file: its name, a path object, or the file opened for reading bytes.

        Raises
        ------
        ValueError
            If the file is a state (:meth:`loadState` loads it), or no checkpoint, or one that breaks
            off within its head; if the checkpoint was written for other titration sites than this
            simulation's, if it holds the parameter of a force that the System does not have (a barostat's),
            or if a site sits between two states in it.

        Warns
        -----
        UserWarning
            If the checkpoint holds no protonation states at all; the sites keep theirs.

        Notes
        -----
        A checkpoint that was cut short behind its head, by a copy that broke off say, is not recognized:
        OpenMM takes what is there. (:meth:`saveCheckpoint` puts a file in its place when it is whole.)

        ``openmm.app.Simulation.loadCheckpoint(simulation, file)`` loads a checkpoint as it is,
        without the checks and without touching the sites' states.
        """
        if isinstance(file, (str, os.PathLike)):
            with open(file, "rb") as handle:
                data = handle.read()
        else:
            data = file.read()
        shown = f"'{os.fspath(file)}'" if isinstance(file, (str, os.PathLike)) else repr(file)
        if data[:5] in (b"<?xml", "<?xml"):
            raise ValueError(f"{shown} is a state and not a checkpoint: loadState() loads it.")
        held = _checkpointParameters(data)
        if held is not None:
            carried = _carriesStates(held, "checkpoint", self._lambdas, stacklevel=2)     # nothing is loaded yet
            there = set(self.context.getParameters().keys())
            unknown = sorted(name for name in held if name not in there and name != SITES_PARAMETER
                             and not name.startswith(GLOBAL_PREFIX))
            if unknown:
                raise ValueError(
                    f"{shown} holds {', '.join(unknown)}, which no force of the System has (MonteCarloPressure is a "
                    f"barostat's; that of a restraint has the name it was given). A checkpoint is continued with the "
                    f"System that it was written with: add the force, or go on from a state (saveState), from which "
                    f"the name can be deleted.")
        kept = self._switchSettings()
        backup = self.context.createCheckpoint()
        if held is None and _checkpointParameters(backup) is not None:
            # This OpenMM writes a head that can be read here, so a file without one is damaged.
            # Loading one that breaks off among the parameters would leave a parameter of whatever
            # was in memory in the Context, for good, and no state saved after that could be loaded.
            raise ValueError(f"{shown} is no checkpoint of this version of OpenMM, or it breaks off.")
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
                carried = _carriesStates(
                    {name: loaded[name] for name in loaded.keys() if loaded[name] != _NOT_IN_CHECKPOINT},
                    "checkpoint", self._lambdas, stacklevel=2)
                for name in marked:                                  # the marks go
                    if loaded[name] == _NOT_IN_CHECKPOINT:
                        self.context.setParameter(
                            name, self._lambdas.identity() if name == SITES_PARAMETER else 0.0)
            self._afterLoad(carried, kept)
        except BaseException:
            self.context.loadCheckpoint(backup)
            raise

    def saveState(self, file) -> None:
        """
        Save the state of the simulation, protonation states included, for :meth:`loadState` or
        ``state=`` to go on from.

        As :meth:`openmm.app.Simulation.saveState`, to a file given by its name, as a path object or
        opened for writing text.
        """
        super().saveState(os.fspath(file) if isinstance(file, os.PathLike) else file)

    def saveCheckpoint(self, file) -> None:
        """
        Save a checkpoint of the simulation, protonation states included, for :meth:`loadCheckpoint`.

        As :meth:`openmm.app.Simulation.saveCheckpoint`, to a file given by its name, as a path object
        or opened for writing bytes. It is read on the same kind of machine, by the same OpenMM.
        """
        super().saveCheckpoint(os.fspath(file) if isinstance(file, os.PathLike) else file)

    def _switchSettings(self):
        """
        What the switching propagator holds now and a load must not replace: every variable of a
        program that this package wrote, and the freeze mask, as they are at this moment (a mask set
        after construction with :func:`~protonica.integrator.setFrozenAtoms` included). ``None`` for a
        propagator without a mask.
        """
        propagator = self.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
        if not hasFreezeMask(propagator):
            return None
        return ({propagator.getGlobalVariableName(i): propagator.getGlobalVariable(i)
                 for i in range(propagator.getNumGlobalVariables()) if self._owns_propagator},
                list(propagator.getPerDofVariableByName(NCMC_MOBILE_VARIABLE)))

    def _afterLoad(self, carried: bool, kept) -> None:
        """
        Finish a load: put back what is this simulation's, and take the protonation states over.

        A saved state and a checkpoint carry the integrator's variables. The structural integrator
        is made the current one, and the switching propagator gets back the freeze mask and, if this
        package built it, the program variables it had before the load (``kept``, from
        :meth:`_switchSettings`), so that the simulation runs the protocol it was running whatever
        simulation wrote the file. Then the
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

    # ----------------------------------------------------------------------
    # Protonation states
    # ----------------------------------------------------------------------
    def getProtonationStates(self, asNames: bool = False) -> List[Union[int, str]]:
        """
        The protonation state of every titration site, in the order of :attr:`titrationSites`.

        Parameters
        ----------
        asNames : bool, default=False
            Give the name of the form each site is in (``"ASH"``, ``"HID"``) in place of the index of
            its state. The four placements of a carboxylic acid's proton are four states of one
            form (:meth:`TitrationSite.getStateNames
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
        Put every titration site into the protonation state given for it.

        The states are in force at once, in the energies as well. Nothing else changes: positions
        and velocities stay, and so do the counts of :meth:`getTitrationStatistics`. If one of the
        states is refused, none is set.

        Parameters
        ----------
        states : sequence of int or str
            One entry for each site, in the order of :attr:`titrationSites`: the index of a state, or
            a name (``"HID"``, ``"protonated"``), as :meth:`TitrationSite.getStateIndex
            <protonica.titration_data.TitrationSite.getStateIndex>` takes it.

        Raises
        ------
        TypeError
            If ``states`` is no sequence, or an entry neither a whole number nor a string.
        ValueError
            If it has not one entry for each site, or a site has no such state.
        """
        sites = self.titrationSites
        if isinstance(states, (str, bytes, Mapping, set, frozenset)):
            raise TypeError(f"The states are given as a list with one entry for each of the {len(sites)} sites, "
                            f"not as {states!r}; setProtonationState(site, state) sets a single one.")
        states = list(states)
        if len(states) != len(sites):
            raise ValueError(f"{len(states)} states were given for {len(sites)} titration sites.")
        self.protonation.setStateVector([site.getStateIndex(state) for site, state in zip(sites, states)])

    def setProtonationState(self, site: Union[int, TitrationSite], state: Union[int, str]) -> None:
        """
        Put one titration site into a protonation state.

        As :meth:`setProtonationStates`, for a single site: the others are left as they are. ::

            for site in simulation.titrationSites:
                if site.residueName == "HIP":
                    simulation.setProtonationState(site, "HIE")

        Parameters
        ----------
        site : int or TitrationSite
            The index of the site in :attr:`titrationSites` (not that of its residue), or the site.
        state : int or str
            The index of the state, or a name.

        Raises
        ------
        TypeError
            If ``site`` or ``state`` is of another type.
        ValueError
            If the simulation has no such site, or the site no such state.
        """
        sites = self.titrationSites
        if isinstance(site, TitrationSite):
            index = next((i for i, own in enumerate(sites) if own is site), None)
            if index is None:
                raise ValueError(f"{site!r} is not one of this simulation's titrationSites.")
        elif _isWholeNumber(site):
            index = int(site)
            if not 0 <= index < len(sites):
                raise ValueError(f"There is no titration site {index}: the simulation has {len(sites)}, counted "
                                 f"from 0 (simulation.titrationSites).")
        else:
            raise TypeError(f"A titration site is given by its index in simulation.titrationSites, or as one of "
                            f"them, not by {site!r}.")
        self.protonation.setState(index, sites[index].getStateIndex(state))

    # ----------------------------------------------------------------------
    # Reference energies and model pKa values
    # ----------------------------------------------------------------------
    def getReferenceEnergies(self) -> ReferenceEnergies:
        """
        The table of reference energies the moves are decided with, as a copy.

        The copy is the caller's: it is read in full, saved (:meth:`ReferenceEnergies.save
        <protonica.referenceenergies.ReferenceEnergies.save>`) or given to another simulation,
        and changing it does not change this simulation. A value of the simulation's own table
        is changed with :meth:`setReferenceEnergy`.

        Returns
        -------
        ReferenceEnergies
            A copy of the table in force.
        """
        return self.titration.referenceEnergies.copy()

    def getReferenceEnergy(self, residue: str, proton: Optional[str] = None) -> float:
        """
        A reference energy in force, as the acceptance of a move looks it up.

        Parameters
        ----------
        residue : str
            The residue, by the key of its titration site
            (:attr:`~protonica.titration_data.TitrationSite.referenceKey`): ``"AS4"``,
            ``"HIP"``, ``"NTERM_GLY"``, not ``"ASP"``.
        proton : str, optional
            The titratable proton. Its own value is returned where it has one, the residue's
            default otherwise; ``None`` (the default) asks for the residue's default.

        Returns
        -------
        float
            The energy in kJ/mol.

        Raises
        ------
        KeyError
            If the table holds no value for the residue, or neither one for the proton nor a
            default.
        """
        return self.titration.referenceEnergies.getReferenceEnergy(residue, proton=proton)

    def setReferenceEnergy(self, residue: str, energy: Any, proton: Optional[str] = None) -> None:
        """
        Set a reference energy of this simulation, for every move from here on.

        Parameters
        ----------
        residue : str
            The residue, by the key of one of this simulation's titration sites (``"AS4"``, not
            ``"ASP"``).
        energy : openmm.unit.Quantity or float
            The energy; a bare number is in kJ/mol.
        proton : str, optional
            The titratable proton the value is for. ``None`` (the default) sets the residue's
            default, which serves every titratable proton without a value of its own.

        Raises
        ------
        ValueError
            If no titration site of this simulation goes by ``residue``, or ``proton`` is no
            titratable proton of it; if ``proton`` is ``None`` and every titratable proton of
            the residue has a value of its own, so that a default would serve none of them
            (histidine: name ``"HD1"`` or ``"HE2"``); if the energy is not finite.
        TypeError
            If the energy is neither a number nor an energy.

        Notes
        -----
        The value belongs to this simulation as it stands: no checkpoint and no saved state
        holds it, so a script that continues a run sets it again, as it passes
        ``referenceEnergies=`` again. What the table says about itself (its force field, its
        water, its conditions) stays as it was.
        """
        self.titration.setReferenceEnergy(residue, energy, proton=proton)

    def getReferencePKas(self) -> Dict[str, Dict[str, float]]:
        """
        The model pKa values in force, as a copy: ``{residue: {"default" or proton: pKa}}``.

        A residue goes by the key of its titration site. ``"default"`` is the pKa of every
        titratable proton that has none of its own, and a proton's name the pKa of the
        deprotonation that removes that proton (histidine has ``"HD1"`` and ``"HE2"``). The
        values are those of ``protonica/data/pKa.json`` where :meth:`setReferencePKa` has not
        changed them. The keys of a residue are its channels, by which the states of its sites
        are grouped into macrostates (:func:`protonica.titration.assignMacrostates`).

        Returns
        -------
        dict
            The values by residue and channel. Changing it does not change the simulation.
        """
        return self.titration.getReferencePKas()

    def getReferencePKa(self, residue: str, proton: Optional[str] = None) -> float:
        """
        A model pKa in force, as the acceptance of a move looks it up.

        Parameters
        ----------
        residue : str
            The residue, by the key of its titration site (``"AS4"``, ``"HIP"``).
        proton : str, optional
            The titratable proton. Its own value is returned where it has one, the residue's
            default otherwise; ``None`` (the default) asks for the residue's default.

        Returns
        -------
        float
            The pKa.

        Raises
        ------
        KeyError
            If there is no pKa for the residue, or neither one for the proton nor a default.
        """
        return self.titration.getReferencePKa(residue, proton=proton)

    def setReferencePKa(self, residue: str, pKa: float, proton: Optional[str] = None) -> None:
        """
        Set a model pKa of this simulation, for every move from here on.

        The model pKa is the experimental pKa of the model compound. The reference energy of the
        same proton is the free energy of removing it in the force field, which does not contain
        the pKa: with another pKa it stays as it is.

        Parameters
        ----------
        residue : str
            The residue, by the key of one of this simulation's titration sites.
        pKa : float
            The pKa, a number without a unit.
        proton : str, optional
            The titratable proton whose deprotonation the value belongs to. ``None`` (the
            default) sets the residue's default, the pKa of every titratable proton without one
            of its own.

        Raises
        ------
        ValueError
            If no titration site of this simulation goes by ``residue``, or ``proton`` is no
            titratable proton of it; if ``proton`` is ``None`` and every titratable proton of
            the residue has a pKa of its own (histidine: name ``"HD1"`` or ``"HE2"``); if the
            pKa is not finite.
        TypeError
            If the pKa is not a number.

        Warns
        -----
        UserWarning
            If the proton had the pKa of its residue's default and the states that carry it become a
            form of their own by the one it has now: the residue then titrates differently even
            where the two values are the same.

        Notes
        -----
        Which states of a site are one macrostate follows the entries of its residue's pKa and
        not the values they hold (:func:`protonica.titration.assignMacrostates`). Changing a
        value therefore leaves the grouping as it is: the two of histidine can be exchanged, or
        made equal. A call that gives a proton, or a residue, its first pKa makes an entry, and
        the grouping is worked out again. A residue of a force field of your own is given its pKa
        this way: one call without ``proton`` for a residue that loses one proton, in however many
        places its states carry it (a carboxylic acid), and one call for each proton where several
        leave at pKa values of their own (histidine). An entry for each place of one proton would
        make as many forms of the acid, and with four of them the residue titrates 0.6 pKa units
        higher.

        Like a reference energy, the value belongs to this simulation as it stands: no
        checkpoint and no saved state holds it.
        """
        self.titration.setReferencePKa(residue, pKa, proton=proton)

    @property
    def engine(self) -> Any:
        """
        The engine this simulation was built with, an :class:`~protonica.ncmc.NCMCEngine` or a
        :class:`~protonica.hybrid.HybridGBEngine`.

        It describes the simulation as it was built, its integrator and its freeze mask among
        them, so it is read and not assigned: another engine is another simulation. The driver a
        move runs, which is this simulation's own, is ``titration.ncmcMove.driver``.
        """
        return self._engine

    @property
    def titrationInterval(self) -> int:
        """
        The number of MD steps between two titration sweeps of :meth:`run`.

        A sweep is made whenever the simulation's step count reaches a multiple of it, so that
        calls of :meth:`run` in a row, and a run continued from a checkpoint, keep one cadence.
        Given to the constructor (500 by default) and assignable between runs.

        Raises
        ------
        TypeError
            On assigning something that is not a whole number.
        ValueError
            On assigning a number below one.
        """
        return self._titrationInterval

    @titrationInterval.setter
    def titrationInterval(self, value: int) -> None:
        self._titrationInterval = _checkedInterval(value)

    def __setattr__(self, name: str, value: Any) -> None:
        # The pH is assigned, not set through a method, so a misspelt name would create an attribute
        # nobody reads and leave the run at the pH it had: refuse the spellings that differ only in
        # their capitals.
        if name != "pH" and name.lower() == "ph" and not hasattr(type(self), name):
            raise AttributeError(f"The pH is assigned as simulation.pH, not as simulation.{name}.")
        # The interval is assigned too, and its misspellings would be as silent.
        if (name != "titrationInterval" and not name.startswith("_")
                and name.replace("_", "").lower() == "titrationinterval" and not hasattr(type(self), name)):
            raise AttributeError(f"The interval between two sweeps is assigned as "
                                 f"simulation.titrationInterval, not as simulation.{name}.")
        if name in _GIVEN_TO_THE_CONSTRUCTOR and not hasattr(type(self), name):
            raise AttributeError(f"{name} is given to the constructor, {name}=, and assigning simulation.{name} "
                                 f"would change nothing. {_GIVEN_TO_THE_CONSTRUCTOR[name]} (A subclass that has an "
                                 f"attribute of this name for itself declares it in its class.)")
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
        Assemble the header of a log (:class:`~protonica.io.CpHMDLogWriter`) from the titratable
        sites, for the reporters that write one.

        One header residue is emitted per titration site, keyed by the site's topology
        residue index (as a string) and stored in site order, so the list that
        :meth:`getProtonationStates` returns lines up with the header's residue order.
        ``chain``, ``resSeq`` and ``insertionCode`` come from the OpenMM topology; a topology-less
        context (synthetic test systems) falls back to an empty chain and the residue index as
        ``resSeq``. ``possible_states`` is the full range of a site's state indices (e.g.
        ``[0, 1]`` for a carboxylate, ``[0, 1, 2]`` for histidine).

        Parameters
        ----------
        systemName : str
            Free-form label for the system, stored verbatim in the header.
        ionicStrength : openmm.unit.Quantity or float
            Ionic strength (a bare number is in mol/L), stored in the header in mol/L (metadata only).
        log_format : str, default=:data:`~protonica.io.PROTONATION_LOG_FORMAT`
            What the log is: a protonation log, or a frame log with one record per trajectory
            frame (:data:`~protonica.io.FRAME_LOG_FORMAT`).

        Returns
        -------
        dict
            The header payload expected by :meth:`CpHMDLogWriter.create
            <protonica.io.CpHMDLogWriter.create>`.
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
        How many titration moves were attempted, switched and accepted so far, with their rates.

        The primary health check of a run: an acceptance rate that is very low means that the
        switching protocol is poorly tuned, and little sampling comes of the compute spent. The
        counts accumulate over every :meth:`titrate` and :meth:`run` since the simulation was
        built or :meth:`resetTitrationStatistics` was called.

        Returns
        -------
        TitrationStatistics
            The counts as they stand now; what is returned does not follow the run.
        """
        return self.titration.getTitrationStatistics()

    def resetTitrationStatistics(self) -> None:
        """
        Start the counts of :meth:`getTitrationStatistics` again from zero, after the equilibration
        say, so that they describe the production alone.
        """
        self.titration.resetTitrationStatistics()

    # ----------------------------------------------------------------------
    # The verbs: dynamics is step(), a sweep is titrate(), run() alternates them
    # ----------------------------------------------------------------------
    def _prepareToTitrate(self, caller: str) -> None:
        """
        What every verb that titrates checks first: that the pH is set, and that the Context holds
        this simulation's own protonation states.

        The dynamics have to run with the charges of each site's ``currentState`` even if the
        ``System`` was parameterized in a different state, so the bookkeeping is pushed into the
        Context (:meth:`ProtonationController.pushCurrentState`; nothing happens once the two
        agree). A Context that holds other states because something was loaded straight into it
        (``Context.setState``, ``Context.loadCheckpoint``) is overwritten likewise, with a warning;
        :meth:`loadState` and :meth:`loadCheckpoint` take the saved states over instead.
        """
        # Fail fast if pH is unset, rather than partway through the first acceptance test.
        self.pH                                          # noqa: B018 (reading it is the check)
        self._followIntegrator()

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
                f"was called on it). {caller} continues from the simulation's own states, "
                f"{self.protonation.getStateVector()}. To continue from the Context's, call "
                f"simulation.protonation.pullCurrentState() first, or load with "
                f"simulation.loadState() or simulation.loadCheckpoint(), which do. The same call "
                f"may have replaced the freeze mask and the variables of the switching propagator "
                f"by those of another simulation; check them, or put the mask back with "
                f"protonica.integrator.setFrozenAtoms.",
                UserWarning, stacklevel=3)
        self.protonation.pushCurrentState()

    def _followIntegrator(self) -> None:
        """
        Bring the sweeps in line with the integrator of the dynamics as it is now, which a script may
        have heated since, or given another step size: as in any OpenMM simulation, what is set on it
        is in force at once. Asked before every sweep.

        The switches take the step size and the constraint tolerance over (from a stock integrator; a
        compound of the caller's has its own for each), and so do the relaxation of the hybrid engine
        and the acceptance of the moves the temperature. What was written into the program of the
        switch or into the GB model when the simulation was made cannot follow, and is refused.
        """
        compound = self.compoundIntegrator
        temperature = _compoundTemperature(compound)
        kelvin = temperature.value_in_unit(u.kelvin)
        if self._forceGroups is not None:
            if any(compound.getIntegrator(index).getIntegrationForceGroups() != self._forceGroups
                   for index in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)):
                raise RuntimeError(
                    "The force groups of the integrator were changed after the simulation was made. The "
                    "switches of its titration moves integrate the groups they were made with, so the moves "
                    "would be decided for another system than the dynamics sample. Set the groups before the "
                    "simulation is made.")
            followStructuralIntegrator(compound, stepSize=self._oneStepSize)
        built = self._builtTemperature.value_in_unit(u.kelvin)
        if (isinstance(self._engine, HybridGBEngine) and self._engine.saltConcentration > 0
                and abs(kelvin - built) > _SAME_TEMPERATURE):
            raise RuntimeError(
                f"The integrator is at {kelvin:g} K, and the salt of the hybrid engine's Generalized Born model "
                f"screens as at {built:g} K, the temperature the simulation was made at. Make the simulation "
                f"with the integrator at the temperature that it titrates at.")
        self.titration.ncmcMove.temperature = temperature
        differing = None if self._saidOfTemperature else _temperatureMismatch(self.titration.referenceEnergies, kelvin)
        if differing is not None:
            self._saidOfTemperature = True
            warnings.warn(
                f"The reference energies of this simulation were {differing}. They depend on the temperature, "
                f"and are used as they are. Those for another temperature come of "
                f"protonica.calibration.calibrateReferenceEnergies(temperature=) and are passed as "
                f"referenceEnergies=.", UserWarning, stacklevel=4)

    def _sweep(self) -> None:
        """One titration sweep, with the integrator as it is now."""
        self._followIntegrator()
        self.titration.runNCMCStage()

    def titrate(self) -> None:
        """
        Make one titration sweep: every titratable site attempts a change of state once.

        The moves are proposed by the simulation's move set and carried out by its engine, at the
        solution pH (:attr:`pH`). The step count and the time of the simulation do not move: a
        nonequilibrium switch runs its own dynamics and hands the clock back as it found it.
        Dynamics is :meth:`~openmm.app.Simulation.step`, and :meth:`run` alternates the two.

        Nothing is written: a record of the protonation states is a reporter's to write, at the
        step it is due at (:class:`~protonica.reporters.ProtonationReporter`).

        Raises
        ------
        AttributeError
            If the solution pH has not been set (:attr:`pH`).
        RuntimeError
            If something was set on the integrator that the switches cannot follow: other force
            groups than those the simulation was made with, or, with the salt of the
            :class:`~protonica.hybrid.HybridGBEngine`, a temperature more than 2 K away from the one
            it was made at.
        """
        self._prepareToTitrate("titrate")
        self.titration.runNCMCStage()

    def run(self, steps: int) -> None:
        """
        Run constant-pH dynamics: ``steps`` MD steps, with a titration sweep whenever the step
        count reaches a multiple of :attr:`titrationInterval`.

        It is a loop over the two public pieces: :meth:`~openmm.app.Simulation.step` to the next
        multiple of the interval (or to the end of the ``steps``), and, where a multiple was
        reached, a sweep as :meth:`titrate` makes one. No sweep is made at the start of a call, so
        ``run(1500)`` at an interval of 500 from step 0 sweeps at steps 500, 1000 and 1500, a
        following ``run(1500)`` at 2000, 2500 and 3000, and a run continued from a checkpoint
        falls into the same cadence.

        Reporters attached to :attr:`reporters` write inside ``step()``, as for any OpenMM
        simulation, so at a multiple of the interval they write first and the sweep follows: a
        trajectory frame and a protonation record written at one step describe one instant, the
        protonation states as they stood before that step's sweep.

        Parameters
        ----------
        steps : int
            The number of MD steps to run. Zero only brings the Context in step with the
            simulation's protonation states.

        Raises
        ------
        TypeError
            If ``steps`` is not a whole number.
        ValueError
            If it is negative.
        AttributeError
            If the solution pH has not been set (:attr:`pH`).
        RuntimeError
            If the integrator was given what the switches cannot follow (see :meth:`titrate`).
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
        Run constant-pH dynamics until an amount of clock time has passed.

        OpenMM's method of this name, with its arguments, for a simulation that titrates: it runs
        as :meth:`run` does, dynamics to the next multiple of :attr:`titrationInterval` and the
        sweep of that step, block after block until ``time`` has gone by. It is what a job with a
        limit on its wall time calls, to go as far as the limit allows and leave a checkpoint to
        continue from.

        The clock is read between two blocks and not inside one, so that the run always ends at a
        multiple of the interval with the sweep of that step made: a checkpoint written at the end
        continues in the same cadence. The price is that the run goes past ``time`` by what is
        left of the block it is in, at most one block of dynamics and one sweep. Leave that much
        of the job's limit over, and more for writing the files.

        Parameters
        ----------
        time : openmm.unit.Quantity or float
            The clock time to run for. A bare number is in hours, as in OpenMM.
        checkpointFile : str, path-like or file, optional
            Written with ``saveCheckpoint()`` when the run ends, and before that at every
            ``checkpointInterval`` if one is given. A checkpoint is bytes: a file given open has
            to be opened for them (``open(name, "wb")``). It is written to from where it stands, once, and is
            not taken with a ``checkpointInterval``.
        stateFile : str, path-like or file, optional
            Written with ``saveState()`` at the same moments. A state is text (XML): a file given
            open has to be opened for it (``open(name, "w")``).
        checkpointInterval : openmm.unit.Quantity or float, optional
            The clock time between two writings of the files while the run goes on (a bare number
            is in hours). They are written after a sweep, so at least one block lies between two.

        Raises
        ------
        TypeError
            If ``time`` or ``checkpointInterval`` is neither a time nor a number, or a file is
            neither a name nor an object to write to, or an open file of the other kind (text for
            the checkpoint, bytes for the state).
        ValueError
            If ``time`` is negative or not a number, or ``checkpointInterval`` is not positive, or is
            given with an open file; if
            a file's name names no file, an open file cannot be written to (it is closed, or
            opened for reading), or both files are the same one (the same name in the same
            directory, two open files on one file, or a name and that file opened).
        FileNotFoundError, PermissionError, IsADirectoryError, OSError
            If a file is named in a directory that does not exist or cannot be written to, is
            itself a directory, or cannot be made there (its name is too long for the temporary
            file that is written first, ``<file>.0.tmp``, which is made and removed to find out).
            All of this is found before anything runs, not at the first writing, when the run
            would be lost.
        AttributeError
            If the solution pH has not been set (:attr:`pH`).
        RuntimeError
            If the integrator was given what the switches cannot follow (see :meth:`titrate`).

        Notes
        -----
        With no time to run for, nothing runs and no file is written, as in OpenMM. A checkpoint
        holds the positions, the velocities, the step count and the protonation states; it holds
        neither the pH nor ``titrationInterval``, which the script that continues gives again
        (see :meth:`loadCheckpoint`).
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
            now = _monotonic()                                 # once a block: after its sweep
            if nextSave is not None and now >= nextSave:
                save()
                unsaved, nextSave = False, now + every
        # The end, unless it has just been written.
        if unsaved:
            save()

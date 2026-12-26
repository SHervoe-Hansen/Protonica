"""
referenceenergies.py: the table of reference deprotonation free energies that a constant-pH
simulation decides its titration moves with, as an object. A :class:`ReferenceEnergies` is made
in memory or read from a JSON file in the schema of ``protonica/data/reference_energies``, is
written back to such a file, and is what :class:`~protonica.cphsimulation.CpHSimulation` takes as
``referenceEnergies=``. A simulation that is given none finds the bundled table that belongs to it
(:func:`findReferenceEnergies`), from the force field of its titration sites (:func:`forceFieldOf`),
its water (:func:`waterModelOf`) and its engine. The module does not import OpenMM until one of
those is asked.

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

import copy
import dataclasses
import json
import math
import os
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ._quantities import inUnit

__all__ = ["ReferenceEnergies", "findReferenceEnergies", "forceFieldOf", "waterModelOf"]

#: The unit of every value of a table, which a file has to declare.
UNITS = "kJ/mol"

#: The name under which a residue keeps the value of every titratable proton without one of its own.
DEFAULT = "default"

# What the numbers of a table are, as every file written here states it.
_QUANTITY = {
    "symbol": "Delta G_ref(A-,i)",
    "name": "reference deprotonation free energy (per titratable proton)",
    "definition": "G_ref(A-) - G_ref(AH): free energy of the deprotonated model "
                  "compound relative to the protonated form.",
    "sign_convention": "Positive => deprotonation disfavored (AH more stable "
                       "than A-).",
}

#: The water models that a table of reference energies is found for, by what tells them apart in
#: a System: the particles of one molecule, the charge of a hydrogen (e), and the Lennard-Jones
#: sigma (nm) and epsilon (kJ/mol) of the oxygen, as OpenMM's own force-field files give them.
WATER_MODELS: Dict[str, Tuple[int, float, float, float]] = {
    "tip3p": (3, 0.417, 0.3150752, 0.635968),
    "tip3pfb": (3, 0.4242243, 0.3177965, 0.6521435),
    "spce": (3, 0.4238, 0.316572, 0.6497752),
    "opc3": (3, 0.447585, 0.317427, 0.6836907),
    "tip4pew": (4, 0.52422, 0.316435, 0.680946),
    "tip4pfb": (4, 0.5258681, 0.3165552, 0.749279),
    "opc": (4, 0.679142, 0.3166552, 0.8903586),
    "tip5p": (5, 0.241, 0.312, 0.66944),
}

#: By how much a molecule of each water model raises the electrostatic potential of a lattice sum, in kJ/mol nm^3 for a
#: unit charge. The potential of a lattice sum is zero on average over the whole box, and that of a water molecule,
#: averaged over the space around it, is negative, because its positive charges lie outside its negative one. So the
#: potential is raised everywhere, by this number times the molecules per volume of the whole box. It is
#: sum(q r^2) / (6 eps0) over the charges of a molecule, r being their distances from its oxygen.
WATER_POTENTIALS: Dict[str, float] = {
    "tip3p": 2.2235, "tip3pfb": 2.5275, "spce": 2.4664, "opc3": 2.4960,
    "tip4pew": 2.7476, "tip4pfb": 2.7701, "opc": 2.9079, "tip5p": 0.5978,
}

# How closely a water has to agree with a row of the table, relative to the row's number. The
# table is rounded to seven digits; its two closest models, tip3pfb and spce, are 1e-3 apart in
# the charge of the hydrogen.
_WATER_TOLERANCE = 1e-4

#: How many molecules of each water model a nm^3 of pure water holds at 298 K and 1 bar, as OpenMM simulates it (with PME).
WATER_DENSITIES: Dict[str, float] = {
    "tip3p": 32.9, "tip3pfb": 33.2, "spce": 33.4, "opc3": 33.2, "tip4pew": 33.2, "tip4pfb": 33.3, "opc": 33.3, "tip5p": 32.9,
}

# The model of the NCMC engine's tables. They hold where the electrostatics are a lattice sum, whose uniform
# background neutralizes a box that a titration has charged: under one of these nonbonded methods.
_CHARGE_ACCUMULATION = "charge_accumulation"
_LATTICE_SUMS = ("Ewald", "PME", "LJPME")

# The units of a table's temperature, ionic strength and water density, as every file written here states them.
_CONDITION_UNITS = {"temperature": "K", "ionic_strength": "mol/L", "water_density": "nm^-3"}


# The records of a file's metadata that the keywords of the constructor write.
_OWN_RECORDS = ("model", "model_description", "forcefield", "water_model", "units", "conditions")


def _bundledDirectory() -> str:
    """The folder of the bundled tables (found when asked, next to this module)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "reference_energies")


def _bundledNames() -> List[str]:
    """The bundled tables by the names :meth:`ReferenceEnergies.load` takes, in order."""
    root = _bundledDirectory()
    names = []
    if os.path.isdir(root):
        for folder in sorted(os.listdir(root)):
            inside = os.path.join(root, folder)
            if os.path.isdir(inside):
                names += [f"{folder}/{name}" for name in sorted(os.listdir(inside))
                          if name.endswith(".json")]
    return names


def _label(value: Any, name: str) -> Optional[str]:
    """A label of a table: a string, or ``None`` where it is not known."""
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{name} must be a string or None, got {type(value).__name__}.")
    return value


def _name(value: Any, what: str) -> str:
    """The name of a residue or of a proton: a string that is not empty."""
    if not isinstance(value, str) or not value:
        raise TypeError(f"{what} must be given by name (a string that is not empty), got "
                        f"{value!r}.")
    return value


def _checkRecords(metadata: Mapping[str, Any]) -> None:
    """Refuse a record of a table's metadata that JSON cannot write, by its name: when the table is
    made, not when it is saved."""
    for key, record in metadata.items():
        try:
            json.dumps({key: record})
        except (TypeError, ValueError) as error:
            raise TypeError(f"The metadata of a table cannot hold this {key!r}: a table is written "
                            f"as JSON, and {error}.") from None


def _parsed(handle: Any, shown: str) -> Any:
    """What an open JSON file holds; ``shown`` names it in a refusal."""
    try:
        return json.load(handle)
    except ValueError as error:
        raise ValueError(f"Not a reference-energy table: {shown} is not a JSON file ({error}).") from None


def _channel(proton: Optional[str]) -> str:
    """
    The name a value is kept under: the proton's, or :data:`DEFAULT` for ``None`` (and for that
    name itself, which is how a file and a mapping spell the default).
    """
    return DEFAULT if proton is None else _name(proton, "A proton")


def _energy(value: Any, what: str) -> float:
    """A reference energy as a number in kJ/mol, which has to be finite."""
    number = inUnit(value, "kilojoule_per_mole", what)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {number}.")
    return number


def _wrongCondition(name: str, value: Any) -> Optional[str]:
    """What a condition of a calibration has to be and is not, or ``None`` for one that is right."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "a finite number"
    if value < 0.0 or (value == 0.0 and name != "ionic_strength"):
        return "above zero" if name != "ionic_strength" else "zero or more"
    return None


def _watersOf(topology: Any) -> List[Any]:
    """The water residues of a topology."""
    from .integrator import WATER_RESIDUE_NAMES
    return [residue for residue in topology.residues() if residue.name in WATER_RESIDUE_NAMES]


def waterModelOf(topology: Any, system: Any) -> Tuple[Optional[str], str]:
    """
    The water model of a solvated system, recognized from one of its water molecules.

    The first water residue of the topology is read (a residue named as
    :data:`protonica.integrator.WATER_RESIDUE_NAMES` has it): the number of its particles, the
    charge of its hydrogens and the Lennard-Jones parameters of its oxygen, as the System's
    ``NonbondedForce`` holds them, are looked up in :data:`WATER_MODELS`. Hydrogen and oxygen are
    known by their element. Every other water residue has to have as many atoms; their
    parameters are not read, a force field giving every water molecule the same.

    A water whose oxygen has its Lennard-Jones terms elsewhere than in the ``NonbondedForce`` is
    not recognized (the waters of OpenMM's CHARMM files, which keep them in a
    ``CustomNonbondedForce``), and neither is a polarizable water.

    Parameters
    ----------
    topology : openmm.app.Topology
        The topology of the system.
    system : openmm.System
        The System, whose ``NonbondedForce`` is read.

    Returns
    -------
    (str or None, str)
        The name of the model (``"tip3p"``, ``"opc"``), or ``None`` where the water is none of
        the table's or there is none; and what was found, in words, for a message.
    """
    import openmm as mm
    waters = _watersOf(topology)
    if not waters:
        return None, "no water (no residue of a water's name in the topology)"
    atoms = list(waters[0].atoms())
    if any(sum(1 for _ in residue.atoms()) != len(atoms) for residue in waters):
        return None, f"water residues that do not all have {len(atoms)} atoms, as the first has"
    nonbonded = next((force for force in system.getForces()
                      if isinstance(force, mm.NonbondedForce)), None)
    if nonbonded is None:
        return None, "water in a System without a NonbondedForce"
    symbols = [None if atom.element is None else atom.element.symbol for atom in atoms]
    if symbols.count("O") != 1 or symbols.count("H") != 2:
        return None, (f"a water residue ({waters[0].name}) with {symbols.count('O')} oxygen and "
                      f"{symbols.count('H')} hydrogen atoms by element")
    kJ, e, nm = (mm.unit.kilojoule_per_mole, mm.unit.elementary_charge, mm.unit.nanometer)
    charges, sigma, epsilon = [], None, None
    for atom, symbol in zip(atoms, symbols):
        charge, atomSigma, atomEpsilon = nonbonded.getParticleParameters(atom.index)
        if symbol == "H":
            charges.append(charge.value_in_unit(e))
        elif symbol == "O":
            sigma, epsilon = atomSigma.value_in_unit(nm), atomEpsilon.value_in_unit(kJ)

    def close(value: float, wanted: float) -> bool:
        return math.isclose(value, wanted, rel_tol=_WATER_TOLERANCE)

    for name, (particles, charge, wantedSigma, wantedEpsilon) in WATER_MODELS.items():
        if (len(atoms) == particles and all(close(found, charge) for found in charges)
                and close(sigma, wantedSigma) and close(epsilon, wantedEpsilon)):
            return name, name
    return None, (f"a water of {len(atoms)} particles with hydrogen charges of "
                  f"{' and '.join(f'{charge:.7g}' for charge in charges)} e and an oxygen of "
                  f"sigma = {sigma:.7g} nm and epsilon = {epsilon:.7g} kJ/mol in the "
                  f"NonbondedForce, which is none of {', '.join(WATER_MODELS)}")


def forceFieldOf(titrationSites: Sequence[Any]) -> Tuple[Optional[str], str]:
    """
    The bundled constant-pH force field that titration sites were made from.

    Every state records the file it was read from (:attr:`ProtonationState.source
    <protonica.titration_data.ProtonationState.source>`), a bundled file by its name wherever it
    lives. Where every state of every site names one and the same bundled file, its label is the
    answer: the file's name before ``-constph.xml`` in lower case, which is what the tables of
    reference energies declare (``"amber10"``, ``"ff19sb"``).

    Parameters
    ----------
    titrationSites : sequence of TitrationSite
        The sites.

    Returns
    -------
    (str or None, str)
        The label, or ``None`` where the sites are not those of one bundled file: there are
        none, a state was made by hand, the states were read from another file or from two, or a
        bundled file's states were given Lennard-Jones parameters of another file. And what was
        found, in words, for a message.
    """
    from .titration_data import bundledForceFieldLabel
    sources: List[str] = []
    byHand: List[str] = []
    for site in titrationSites:
        for state in site.protonationStates:
            if state.source is None:
                if site.referenceKey not in byHand:
                    byHand.append(site.referenceKey)
            elif state.source not in sources:
                sources.append(state.source)
    if byHand:
        return None, (f"states made by hand, which record no file they were read from (those of "
                      f"{', '.join(byHand)})")
    if not sources:
        return None, "no titration site"
    if len(sources) > 1:
        return None, f"states read from {len(sources)} files ({', '.join(sorted(sources))})"
    label = bundledForceFieldLabel(sources[0])
    if label is not None:
        return label, label
    if bundledForceFieldLabel(sources[0].split(" (", 1)[0]) is not None:
        return None, f"states read from {sources[0]}, which are not the states of that file alone"
    return None, f"states read from {sources[0]}, which is not a bundled constant-pH force field"


def _notFound(reason: str) -> ValueError:
    """The error of a simulation whose table cannot be found: why, which tables there are, and
    how one is given."""
    return ValueError(
        f"No table of reference energies was found for this simulation: {reason}. The bundled "
        f"tables are {', '.join(_bundledNames()) or 'none'}, each for the force field, the water "
        f"and the engine's model that its name holds. Any other table is passed as "
        f"referenceEnergies=, a ReferenceEnergies or the path of its file.")


def _hybridMismatches(table: "ReferenceEnergies", titrationSites: Sequence[Any],
                      engine: Any, recordedOnly: bool) -> List[str]:
    """
    Where a table of the hybrid engine was calibrated with other GB settings than the engine's:
    the salt, the two dielectric constants, and the radius of the carboxylate oxygens where a
    carboxylate titrates. Nothing for another engine. A table without the record of the radius was
    calibrated at the model's standard radius (it predates the option), which is compared unless
    ``recordedOnly``. One without a record of a dielectric constant says nothing of it.
    """
    from .hybrid import CARBOXYLATE_RESIDUES, HybridGBEngine
    if not isinstance(engine, HybridGBEngine):
        return []
    found = []
    # The GB salt is part of what a hybrid reference energy is, and a table's name does not carry
    # it, so a table calibrated at another salt would be silently wrong.
    salt = table.ionicStrength
    if salt is not None and not math.isclose(salt, engine.saltConcentration, abs_tol=1e-9):
        found.append(f"they were calibrated at a GB salt of {salt} M, and this run screens at "
                     f"{engine.saltConcentration} M (HybridGBEngine.saltConcentration)")
    gb = table._metadata.get("gb")
    if not isinstance(gb, Mapping):
        gb = {}
    # Every GB energy scales with the dielectric constants: with the inside at 2 for 1, the energy
    # of deprotonating an aspartate moves by more than 100 kJ/mol.
    for record, setting, medium in (("solute_dielectric", "soluteDielectric", "solute"),
                                    ("solvent_dielectric", "solventDielectric", "solvent")):
        calibrated, wanted = gb.get(record), getattr(engine, setting)
        if calibrated is not None and not math.isclose(float(calibrated), wanted, rel_tol=1e-9):
            found.append(f"they were calibrated with a dielectric constant of {calibrated} for the "
                         f"{medium}, and this run uses {wanted} (HybridGBEngine.{setting})")
    # The carboxylate oxygens' GB radius is part of what an AS4/GL4 hybrid reference energy is,
    # and nothing else depends on it.
    recorded = "carboxylate_radius_nm" in gb                                 # (None is the standard radius)
    radius = gb["carboxylate_radius_nm"] if recorded else None
    wanted = engine.carboxylateRadius
    same = (radius is None and wanted is None) or (
        radius is not None and wanted is not None
        and math.isclose(float(radius), wanted, abs_tol=1e-9))
    if not same and (recorded or not recordedOnly) and any(
            site.residueName in CARBOXYLATE_RESIDUES for site in titrationSites):
        found.append(
            f"they were calibrated with the carboxylate-oxygen GB radius at "
            f"{'the standard value' if radius is None else f'{radius} nm'}, and this run uses "
            f"{'the standard value' if wanted is None else f'{wanted} nm'} "
            f"(HybridGBEngine.carboxylateRadius) and titrates a carboxylate, whose reference "
            f"energy depends on it")
    return found


# A table is taken to be for the temperature of a simulation up to this difference, in K, so that a
# run at 300 K uses one of 298.15 K without a word. (A reference energy changes with the
# temperature by the entropy of deprotonation.)
_SAME_TEMPERATURE = 2.0

#: The settings in the ``"gb"`` record of a table of the hybrid engine that its energies depend on.
_OF_THE_GB_ENERGY = ("model", "saltcon_M", "carboxylate_radius_nm", "solute_dielectric", "solvent_dielectric")


def _temperatureMismatch(table: "ReferenceEnergies", temperature: float) -> Optional[str]:
    """That a table was calibrated at another temperature than ``temperature``, in K, in words;
    ``None`` where the two are the same (within :data:`_SAME_TEMPERATURE`) or the table does not say."""
    calibrated = table.temperature
    if calibrated is None or abs(calibrated - temperature) <= _SAME_TEMPERATURE:
        return None
    return f"calibrated at {calibrated:g} K, and this simulation is at {temperature:g} K"


def _methodWithoutLatticeSum(system: Any) -> Optional[str]:
    """The nonbonded method of a System, by its name, unless it is a lattice sum (or the System has no
    ``NonbondedForce``): ``None`` then."""
    from openmm import NonbondedForce
    for force in system.getForces():
        if isinstance(force, NonbondedForce):
            method = force.getNonbondedMethod()
            if method in [getattr(NonbondedForce, name) for name in _LATTICE_SUMS]:
                return None
            return next(name for name in ("NoCutoff", "CutoffNonPeriodic", "CutoffPeriodic")
                        if getattr(NonbondedForce, name) == method)
    return None


def findReferenceEnergies(titrationSites: Sequence[Any], topology: Any, system: Any,
                          engine: Any) -> "ReferenceEnergies":
    """
    The bundled table of reference energies that belongs to a simulation, found from its data.

    Three things are asked: the force field of the titration sites (:func:`forceFieldOf`), the
    water model (:func:`waterModelOf`), and the model of the engine (its ``referenceModel``). The
    table is ``<force field>_<water>/<model>.json`` among the bundled ones, and it has to say of
    itself what its name says. There is no table to fall back on: a table calibrated for another
    force field, another water or another engine is not used in its place.

    The tables of the NCMC engine were calibrated under a lattice sum, whose uniform background
    neutralizes the box, so its System has to compute the electrostatics as one (Ewald, PME or LJPME).
    The table that is found has to hold a value for every titratable proton of every site, and,
    for the hybrid engine, to have been calibrated with the engine's GB salt, its dielectric
    constants and, where a carboxylate titrates, its radius of the carboxylate oxygens. Its
    temperature (:attr:`ReferenceEnergies.temperature`) is not asked for here, and nothing is said
    of the salt in the box.

    This is what :class:`~protonica.cphsimulation.CpHSimulation` does when it is given no
    ``referenceEnergies``; it warns if it titrates at another temperature than the one the table
    was calibrated at. A simulation without titration sites gets an empty table.

    Parameters
    ----------
    titrationSites : sequence of TitrationSite
        The sites of the simulation.
    topology : openmm.app.Topology
        Its topology.
    system : openmm.System
        Its System.
    engine : NCMCEngine or HybridGBEngine
        Its engine.

    Returns
    -------
    ReferenceEnergies
        The table, a new object at every call.

    Raises
    ------
    ValueError
        If one of the three cannot be told, no table is bundled for them, the System of an NCMC engine
        has no lattice sum, or the table cannot serve the simulation. The message says what was
        found, which tables are bundled and how a table is given.
    """
    from .titration_data import _toggling_names
    sites = list(titrationSites)
    if not sites:
        return ReferenceEnergies()
    forcefield, found = forceFieldOf(sites)
    if forcefield is None:
        raise _notFound(f"the force field of its titration sites is not one that a table is "
                        f"bundled for ({found})")
    if topology is None:
        raise _notFound("it has no topology, so its water model is not known")
    water, found = waterModelOf(topology, system)
    if water is None:
        raise _notFound(f"its water model is not known ({found})")
    model = engine.referenceModel
    name = f"{forcefield}_{water}/{model}.json"
    if name not in _bundledNames():
        hybrid = ("; the reference energies of the hybrid engine are GB charging free energies of "
                  "one GB model, which those of another model do not stand in for, and the "
                  "hybrid-solvent guide has their calibration" if model.startswith("hybrid_") else "")
        raise _notFound(f"none is bundled for the force field {forcefield}, the water {water} "
                        f"and the model {model} of its engine (it would be {name}){hybrid}")
    method = _methodWithoutLatticeSum(system) if model == _CHARGE_ACCUMULATION else None
    if method is not None:
        raise ValueError(
            f"The nonbonded method of this System is {method}"
            + (", the default of createSystem()" if method == "NoCutoff" else "")
            + f": build it with nonbondedMethod=PME. The bundled reference energies of this simulation, {name}, "
              f"were calibrated with a lattice sum, whose background neutralizes the charge that a titration "
              f"leaves in the box. Energies for another method are passed as referenceEnergies=.")
    table = ReferenceEnergies.load(os.path.join(_bundledDirectory(), *name.split("/")))
    said = (table.forcefield, table.waterModel, table.model)
    if said != (forcefield, water, model):
        raise ValueError(
            f"The bundled table {name} says of itself that it is for the force field {said[0]!r}, "
            f"the water {said[1]!r} and the model {said[2]!r}, which is not what its name says, so "
            f"it is not used. Pass the table this simulation is to use as referenceEnergies=.")
    mismatches = _hybridMismatches(table, sites, engine, recordedOnly=False)
    if mismatches:
        raise ValueError(
            f"The reference energies of the bundled table {name} do not belong to this engine: "
            f"{'; '.join(mismatches)}. Match the calibration, or calibrate for these settings and "
            f"pass the result as referenceEnergies=.")
    missing: List[str] = []
    for site in sites:
        for proton in _toggling_names(site):
            channels = table._residues.get(site.referenceKey, {})
            if proton not in channels and DEFAULT not in channels:
                if f"{site.referenceKey}:{proton}" not in missing:
                    missing.append(f"{site.referenceKey}:{proton}")
    if missing:
        raise ValueError(
            f"The bundled table {name} holds no reference energy for {', '.join(missing)}, which "
            f"titrate in this simulation (the table holds {', '.join(table.getResidues())}). "
            f"Leave their residues out of the titration, or pass a table that holds them as "
            f"referenceEnergies=.")
    return table


def _disagreements(table: "ReferenceEnergies", titrationSites: Sequence[Any], topology: Any,
                   system: Any, engine: Any) -> List[str]:
    """
    Where a table that was passed in says of itself what the data of the run answers otherwise:
    its force field, its water model, its model, the lattice sum of the NCMC engine's, and for the
    hybrid engine the GB settings it records. One sentence for each; none for what the table does not
    name, and none for a question the data cannot answer. (Its temperature is compared when the run
    titrates: :func:`_temperatureMismatch`.)
    """
    sites = list(titrationSites)
    found = []
    forcefield = forceFieldOf(sites)[0] if sites else None
    if table.forcefield is not None and forcefield is not None and table.forcefield != forcefield:
        found.append(f"it is for the force field {table.forcefield!r}, and the titration sites "
                     f"are those of {forcefield!r}")
    water = waterModelOf(topology, system)[0] if topology is not None else None
    if table.waterModel is not None and water is not None and table.waterModel != water:
        found.append(f"it is for the water model {table.waterModel!r}, and the water of this "
                     f"system is {water!r}")
    model = engine.referenceModel
    if table.model is not None and table.model != model:
        # (What a table of another model records are not this engine's settings.)
        return found + [f"it is of the model {table.model!r}, and the engine's is {model!r} "
                        f"({type(engine).__name__}.referenceModel)"]
    method = _methodWithoutLatticeSum(system) if table.model == _CHARGE_ACCUMULATION else None
    if method is not None:
        found.append(f"it is of the model {table.model!r}, whose energies hold for a lattice sum "
                     f"(nonbondedMethod=PME), and the nonbonded method of this System is {method}")
    return found + [f"by its records, {sentence}"
                    for sentence in _hybridMismatches(table, sites, engine, recordedOnly=True)]


class ReferenceEnergies:
    """
    A table of reference deprotonation free energies, and what it was calibrated for.

    The acceptance of a titration move holds, for every proton that the move adds or removes,
    the model pKa of that proton and its reference energy: the free energy of deprotonating the
    model compound in the force field, the water model and the neutralization scheme of the run
    (see :func:`protonica.titration.protonationBias`). A table holds those energies by residue
    and proton. It is what :class:`~protonica.cphsimulation.CpHSimulation` takes as
    ``referenceEnergies=``, what the files of ``protonica/data/reference_energies`` hold, and
    what :func:`protonica.calibration.calibrateReferenceEnergies` measures.

    A residue is named as its titration site names it
    (:attr:`~protonica.titration_data.TitrationSite.referenceKey`): ``"AS4"``, ``"GL4"``,
    ``"HIP"``, ``"LYS"``, ``"NTERM_GLY"``, not ``"ASP"``. A residue has one value for all of its
    titratable protons, its default, or a value for a proton by the proton's name, or both, the
    default then serving the protons that have none of their own. Histidine has two, ``"HD1"``
    and ``"HE2"``, each the energy of removing that proton from HIP.

    Energies are given as ``openmm.unit`` quantities or as bare numbers in kJ/mol, and are
    handed back as numbers in kJ/mol.

    Parameters
    ----------
    energies : mapping, optional
        ``{residue: energy}`` for a residue's default, or ``{residue: {proton: energy}}`` for
        its protons one by one (``"default"`` there is the default). ``None`` (the default) is
        the blank table, which a calibration starts from. A table as a file holds it, with its
        ``"metadata"`` and ``"residues"`` blocks, is not this mapping: :meth:`fromDict` makes a
        table of that.
    forcefield : str, optional
        The label of the constant-pH force field the energies were calibrated for, such as
        ``"amber10"``.
    waterModel : str, optional
        The water model they were calibrated in, such as ``"tip3p"``.
    model : str, optional
        The neutralization scheme, which is the engine's: ``"charge_accumulation"`` for the NCMC
        engine, ``"hybrid_obc1"`` for the hybrid engine with OBC1.
    temperature : openmm.unit.Quantity or float, optional
        The temperature of the calibration; a bare number is in K.
    ionicStrength : openmm.unit.Quantity or float, optional
        Its ionic strength; a bare number is in mol/L.
    waterDensity : openmm.unit.Quantity or float, optional
        How many water molecules its boxes held for each nm^3 of their whole volume (a bare number is in nm^-3).
        The energies of the NCMC engine depend on it, and from it the pH of a run in a box with less water is
        corrected (:func:`protonica.calibration.boxOffset`).
    description : str, optional
        A sentence on how the energies were obtained.
    metadata : mapping, optional
        Further records for the metadata block of the file, kept as they are (the ``"gb"``
        record of a hybrid table, a record of the protocol): what JSON can hold, strings, numbers,
        lists and mappings of Python's own. The records that the keywords above write cannot be
        given here.

    Examples
    --------
    >>> energies = ReferenceEnergies({"AS4": -160.8, "HIP": {"HD1": -79.9, "HE2": -66.6}},
    ...                              forcefield="amber10", waterModel="tip3p",
    ...                              model="charge_accumulation")
    >>> energies.getReferenceEnergy("HIP", proton="HE2")
    -66.6
    >>> energies.save("my_energies.json")                           # doctest: +SKIP
    >>> shipped = ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json")
    >>> shipped.waterModel
    'tip3p'
    """

    def __init__(self, energies: Optional[Mapping[str, Any]] = None, *,
                 forcefield: Optional[str] = None, waterModel: Optional[str] = None,
                 model: Optional[str] = None, temperature: Any = None, ionicStrength: Any = None,
                 waterDensity: Any = None, description: Optional[str] = None,
                 metadata: Optional[Mapping[str, Any]] = None) -> None:
        description = _label(description, "description")
        self._metadata: Dict[str, Any] = {
            "model": _label(model, "model"),
            "model_description": "" if description is None else description,
            "forcefield": _label(forcefield, "forcefield"),
            "water_model": _label(waterModel, "waterModel"),
            "units": UNITS,
            "quantity": copy.deepcopy(_QUANTITY),
            "conditions": {
                "temperature": inUnit(temperature, "kelvin", "temperature", optional=True),
                "ionic_strength": inUnit(ionicStrength, "molar", "ionicStrength", optional=True),
                "water_density": inUnit(waterDensity, "nanometer**-3", "waterDensity", optional=True),
                "units": dict(_CONDITION_UNITS),
            },
        }
        for name in _CONDITION_UNITS:
            value = self._condition(name)
            if value is not None and _wrongCondition(name, value):
                raise ValueError(f"The {name.replace('_', ' ')} has to be {_wrongCondition(name, value)}, and is {value!r}.")
        if metadata is not None:
            if not isinstance(metadata, Mapping):
                raise TypeError(f"metadata must be a mapping of further records, got "
                                f"{type(metadata).__name__}.")
            own = [key for key in metadata if key in _OWN_RECORDS]
            if own:
                raise ValueError(f"metadata cannot hold {', '.join(map(repr, own))}: the keywords "
                                 f"of ReferenceEnergies write those records.")
            _checkRecords(metadata)
            self._metadata.update(copy.deepcopy(dict(metadata)))
        self._residues: Dict[str, Dict[str, float]] = {}
        self._calibrations: Dict[str, Dict[str, Any]] = {}      # see getChannelCalibration
        if energies is not None:
            if not isinstance(energies, Mapping):
                raise TypeError(f"energies must map residues to energies, got "
                                f"{type(energies).__name__}.")
            blocks = [key for key in ("metadata", "residues") if key in energies]
            if blocks:
                # Taken as it is, the two blocks of a file would be two residues of those names.
                raise ValueError(
                    f"energies maps residues to their energies, and this one holds "
                    f"{' and '.join(map(repr, blocks))}: a table as a file holds it, with its "
                    f"\"metadata\" and \"residues\" blocks, is made with "
                    f"ReferenceEnergies.fromDict().")
            for residue, value in energies.items():
                if isinstance(value, Mapping):
                    self._residues.setdefault(_name(residue, "A residue"), {})
                    for proton, energy in value.items():
                        self.setReferenceEnergy(residue, energy, proton=_name(proton, "A proton"))
                else:
                    self.setReferenceEnergy(residue, value)

    # ------------------------------------------------------------------
    # What the table was calibrated for
    # ------------------------------------------------------------------

    @property
    def forcefield(self) -> Optional[str]:
        """The label of the force field the energies were calibrated for, or ``None``."""
        return self._metadata.get("forcefield")

    @property
    def waterModel(self) -> Optional[str]:
        """The water model they were calibrated in, or ``None``."""
        return self._metadata.get("water_model")

    @property
    def model(self) -> Optional[str]:
        """The neutralization scheme they belong to, or ``None``."""
        return self._metadata.get("model")

    @property
    def description(self) -> Optional[str]:
        """The file's sentence on how the energies were obtained (empty where none was given)."""
        return self._metadata.get("model_description")

    @property
    def temperature(self) -> Optional[float]:
        """The temperature of the calibration in K, or ``None``."""
        return self._condition("temperature")

    @property
    def ionicStrength(self) -> Optional[float]:
        """The ionic strength of the calibration in mol/L, or ``None``."""
        return self._condition("ionic_strength")

    @property
    def waterDensity(self) -> Optional[float]:
        """The water molecules per nm^3 of the whole box in the calibration, or ``None``."""
        return self._condition("water_density")

    def _condition(self, name: str) -> Optional[float]:
        conditions = self._metadata.get("conditions")
        value = conditions.get(name) if isinstance(conditions, Mapping) else None
        return None if value is None else float(value)

    # ------------------------------------------------------------------
    # The energies
    # ------------------------------------------------------------------

    def getReferenceEnergy(self, residue: str, proton: Optional[str] = None) -> float:
        """
        The reference energy of a residue's proton, as the acceptance looks it up.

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
            The energy in kJ/mol.

        Raises
        ------
        KeyError
            If the table holds no value for the residue, or neither one for the proton nor a
            default.
        """
        channels = self._residues.get(_name(residue, "A residue"))
        name = _channel(proton)
        if channels is None:
            raise KeyError(f"the table holds no reference energy for residue {residue!r} (it "
                           f"holds {', '.join(self._residues) or 'none'})")
        if name in channels:
            return channels[name]
        if DEFAULT in channels:
            return channels[DEFAULT]
        if proton is None:
            raise KeyError(f"residue {residue!r} has no default reference energy, only one for "
                           f"each of {', '.join(channels) or 'no proton'}: name the proton")
        raise KeyError(f"residue {residue!r} has no reference energy for proton {proton!r} and "
                       f"no default (it has {', '.join(channels) or 'none'})")

    def setReferenceEnergy(self, residue: str, energy: Any, proton: Optional[str] = None) -> None:
        """
        Set the reference energy of a residue, or of one of its protons.

        Parameters
        ----------
        residue : str
            The residue, by the key of its titration site.
        energy : openmm.unit.Quantity or float
            The energy; a bare number is in kJ/mol.
        proton : str, optional
            The titratable proton the value is for. ``None`` (the default) sets the residue's
            default, which serves every proton that has no value of its own.

        Notes
        -----
        What the table says about itself stays as it was: a table that was read, changed here
        and saved still carries the description and the conditions of the file it came from.
        """
        residue = _name(residue, "A residue")
        name = _channel(proton)
        value = _energy(energy, "energy")
        self._residues.setdefault(residue, {})[name] = value

    def update(self, other: "ReferenceEnergies") -> None:
        """
        Take over the values of another table, as ``dict.update`` does: a residue that both have gets those of the other.

        A run needs the energies of all its sites in one table. This puts those of a residue of your own, which you have calibrated,
        beside the bundled ones of the others. The energies of the NCMC engine depend on how much of a box is water, so each value
        is given for the :attr:`waterDensity` of this table. What was taken from where is kept in the metadata (``"updates"``).

        Parameters
        ----------
        other : ReferenceEnergies
            The table to take from. It is not changed.

        Raises
        ------
        ValueError
            If the two say that they are for different water models, neutralization schemes, temperatures (by more than 2 K), or settings of the
            hybrid engine.

        Warns
        -----
        UserWarning
            If one of them names its water density and the other does not: the values are then taken as they are.

        Notes
        -----
        A blank table becomes one like the other, with its labels and its conditions.
        """
        if not isinstance(other, ReferenceEnergies):
            raise TypeError(f"update() takes a table, not a {type(other).__name__}: ReferenceEnergies.load() reads one from a file.")
        records = [{"waterModel": table.waterModel, "model": table.model, "temperature": table.temperature, **{
            f"{name} of the Generalized Born model": value for name, value in (table._metadata.get("gb") or {}).items() if name in _OF_THE_GB_ENERGY}}
            for table in (self, other)]
        for name, here in records[0].items():
            there = records[1].get(name)
            if None not in (here, there) and (abs(here - there) > _SAME_TEMPERATURE if name == "temperature" else here != there):
                raise ValueError(f"One run cannot have both tables: {name} is {here} in this one, and {there} in the other.")
        if not self._residues:
            own, conditions = ({name: value for name, value in record.items() if value is not None}
                               for record in ({name: self._metadata.get(name) for name in ("forcefield", "water_model", "model")}, self._metadata.get("conditions", {})))
            self._metadata = {**copy.deepcopy(other._metadata), **own}
            self._metadata["conditions"] = {**self._metadata.get("conditions", {}), **conditions}
        shift, densities = 0.0, (self.waterDensity, other.waterDensity)
        if None not in densities:
            shift = WATER_POTENTIALS.get(self.waterModel or other.waterModel or "", 0.0) * (densities[1] - densities[0])
        elif densities != (None, None):
            warnings.warn("Only one of the two tables says how much water the boxes of its calibration held (waterDensity), so the values of the other are taken as "
                          "they are. They can be off by some hundredths of a pH unit, and by up to 0.8 if its boxes had not relaxed at constant pressure (pressure=None)."
                          + (" The pKa of runs with this table are not corrected for their box, because it is this one that does not say it."
                             if self.waterDensity is None else ""), UserWarning, stacklevel=2)
        for residue, channels in other._residues.items():
            self._residues[residue] = {proton: energy + shift for proton, energy in channels.items()}
            self._calibrations.pop(residue, None)
        for residue, measured in other._calibrations.items():
            self._calibrations[residue] = {proton: dataclasses.replace(
                own, deltaG=own.deltaG + shift, deltaGRefined=None if own.deltaGRefined is None else own.deltaGRefined + shift) for proton, own in measured.items()}
        self._metadata.setdefault("updates", []).append({
            "residues": other.getResidues(), "forcefield": other.forcefield, "description": other.description, "water_density": other.waterDensity,
            "added_kJ_per_mol": shift})

    def getResidues(self) -> List[str]:
        """The residues the table holds, by the keys of their sites, in the order it got them."""
        return list(self._residues)

    def getChannels(self, residue: str) -> List[str]:
        """
        What a residue has values under, in the order the table got them: ``"default"`` for the
        value that serves every titratable proton without one of its own, and the names of the
        protons that have one.

        Raises
        ------
        KeyError
            If the table does not hold the residue.
        """
        channels = self._residues.get(_name(residue, "A residue"))
        if channels is None:
            raise KeyError(f"the table holds no reference energy for residue {residue!r} (it "
                           f"holds {', '.join(self._residues) or 'none'})")
        return list(channels)

    def getChannelCalibration(self, residue: str, proton: Optional[str] = None) -> Any:
        """
        What the calibration that made this table measured for a residue's proton: the estimate,
        its standard error and, where the channel was validated, the protonated fraction, the
        refined value and the pKa it was titrated at.

        The table that :func:`~protonica.calibration.calibrateReferenceEnergies` returns has
        this, and a :meth:`copy` of it. It is not written to a file, so a table that was read has
        none, and :meth:`setReferenceEnergy` does not change it: it is a record of what was
        measured, and the table's own value may be another by now.

        Parameters
        ----------
        residue : str
            The residue, by the key of its titration site.
        proton : str, optional
            The titratable proton, looked up as :meth:`getReferenceEnergy` looks it up: the
            residue's default channel answers for a proton without a channel of its own, and for
            ``None``.

        Returns
        -------
        ChannelCalibration
            See :class:`protonica.calibration.ChannelCalibration`.

        Raises
        ------
        KeyError
            If nothing was measured for it, in this table.
        """
        channels = self._calibrations.get(_name(residue, "A residue"), {})
        for name in (_channel(proton), DEFAULT):
            if name in channels:
                return channels[name]
        measured = ", ".join(f"{key}:{name}" for key, names in self._calibrations.items()
                             for name in names)
        raise KeyError(
            f"no calibration of {residue}:{_channel(proton)} is kept with this table (it has "
            f"{measured or 'none: it was made by hand or read from a file, which does not hold them'})")

    def asDict(self) -> Dict[str, Any]:
        """
        The table as a file holds it: ``{"metadata": {...}, "residues": {residue: {proton or
        "default": energy in kJ/mol}}}``. A copy: changing it does not change the table.
        """
        return {"metadata": copy.deepcopy(self._metadata),
                "residues": {residue: dict(channels)
                             for residue, channels in self._residues.items()}}

    def _residueTable(self) -> Dict[str, Any]:
        """``{"residues": ...}`` over the table's own values, not a copy: what the acceptance
        reads at every move (:func:`protonica.titration.protonationBias`). Not to be changed."""
        return {"residues": self._residues}

    @classmethod
    def fromDict(cls, table: Mapping[str, Any]) -> "ReferenceEnergies":
        """
        The table of a mapping in the schema of a file, which is what :meth:`asDict` hands out
        and what ``json.load`` makes of a file: ``{"metadata": {...}, "residues": {residue:
        {proton or "default": energy in kJ/mol}}}``. The inverse of :meth:`asDict`.

        Parameters
        ----------
        table : mapping
            The two blocks. The metadata block is kept as it is given (a copy of it), with every
            record it holds.

        Returns
        -------
        ReferenceEnergies
            A table of its own: changing the mapping afterwards does not change it.

        Raises
        ------
        TypeError
            If ``table`` is no mapping.
        ValueError
            If it is not in the schema, or declares its energies in another unit than kJ/mol.
        """
        if not isinstance(table, Mapping):
            raise TypeError(f"A table is made from a mapping with a \"metadata\" and a "
                            f"\"residues\" block, not from a {type(table).__name__}.")
        return cls._fromFile(dict(table), "the mapping")

    def copy(self) -> "ReferenceEnergies":
        """A table of its own with the same energies, the same metadata and the same calibrations
        (:meth:`getChannelCalibration`)."""
        return copy.deepcopy(self)

    def __copy__(self) -> "ReferenceEnergies":
        return self.copy()                           # copy.copy() would share the energies

    def __eq__(self, other: Any) -> bool:
        """Two tables are equal when they hold the same energies under the same residues and
        protons, and the same metadata. (What a calibration measured beside them,
        :meth:`getChannelCalibration`, is not compared.)"""
        if not isinstance(other, ReferenceEnergies):
            return NotImplemented
        return self._residues == other._residues and self._metadata == other._metadata

    __hash__ = None                                  # a table can be changed

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, file: Any) -> "ReferenceEnergies":
        """
        Read a table from a JSON file in the schema of ``protonica/data/reference_energies``.

        Parameters
        ----------
        file : str, os.PathLike or file object
            The file. A relative path that names no file is looked for among the bundled tables,
            so that those load by their names: ``"amber10_tip3p/charge_accumulation.json"``.

        Returns
        -------
        ReferenceEnergies
            The table, with every record of the file's metadata block kept as it was read, for
            :meth:`save` to write.

        Raises
        ------
        FileNotFoundError
            If there is no such file, here or among the bundled tables.
        ValueError
            If the file is not JSON or not in the schema, or declares its energies in another unit
            than kJ/mol, its temperature in another than K or its ionic strength in another than
            mol/L.
        """
        if hasattr(file, "read"):
            shown = getattr(file, "name", None) or "the file"
            payload = _parsed(file, shown)
        else:
            try:
                path = os.fspath(file)
            except TypeError:
                hint = (" (ReferenceEnergies.fromDict() makes a table of a mapping)"
                        if isinstance(file, Mapping) else "")
                raise TypeError(f"A table is read from a path or an open file, not from a "
                                f"{type(file).__name__}{hint}.") from None
            shown = path
            if not os.path.isfile(path) and not os.path.isabs(path):
                bundled = os.path.join(_bundledDirectory(), path)
                if os.path.isfile(bundled):
                    path = bundled
                else:
                    raise FileNotFoundError(
                        f"No reference-energy file {shown!r} here ({os.path.abspath(path)}), and "
                        f"none of that name among the bundled tables "
                        f"({', '.join(_bundledNames()) or 'none'}).")
            with open(path, "r", encoding="utf-8") as handle:
                payload = _parsed(handle, shown)
        return cls._fromFile(payload, shown)

    @classmethod
    def _fromFile(cls, payload: Any, shown: str) -> "ReferenceEnergies":
        """The table of a parsed file or of a mapping, checked against the schema; ``shown``
        names it in a message."""
        if not isinstance(payload, dict) or not isinstance(payload.get("residues"), dict) \
                or not isinstance(payload.get("metadata"), dict):
            raise ValueError(f"Not a reference-energy table: {shown} has to hold a "
                             f"\"metadata\" and a \"residues\" block.")
        other = [key for key in payload if key not in ("metadata", "residues")]
        if other:
            raise ValueError(f"Not the schema of a reference-energy file: {shown} holds "
                             f"{', '.join(map(repr, other))} beside its \"metadata\" and "
                             f"\"residues\" blocks.")
        units = payload["metadata"].get("units")
        if units != UNITS:
            raise ValueError(f"Reference energies in {shown} are declared in {units!r}; "
                             f"the acceptance expects {UNITS!r}.")
        conditions = payload["metadata"].get("conditions")
        if isinstance(conditions, Mapping):
            declared = conditions.get("units")
            for name, unit in _CONDITION_UNITS.items():
                words, value = name.replace("_", " "), conditions.get(name)
                if isinstance(declared, Mapping) and declared.get(name, unit) != unit:
                    raise ValueError(f"The {words} in {shown} is declared in {declared[name]!r}; it "
                                     f"is read in {unit!r}.")
                if value is not None and _wrongCondition(name, value):
                    raise ValueError(f"The {words} in {shown} has to be {_wrongCondition(name, value)}, and is "
                                     f"{value!r}.")
        _checkRecords(payload["metadata"])
        table = cls.__new__(cls)
        table._metadata = copy.deepcopy(payload["metadata"])
        table._residues = {}
        table._calibrations = {}
        for residue, channels in payload["residues"].items():
            if not isinstance(channels, dict):
                raise ValueError(f"In {shown}, the entry of residue {residue!r} has to map "
                                 f"protons (or \"default\") to energies, and is {channels!r}.")
            kept = table._residues.setdefault(_name(residue, "A residue"), {})
            for proton, energy in channels.items():
                try:
                    kept[_name(proton, "A proton")] = _energy(energy, "energy")
                except (TypeError, ValueError):
                    raise ValueError(f"In {shown}, the reference energy of {residue}:{proton} "
                                     f"has to be a finite number, and is {energy!r}.") from None
        return table

    def save(self, file: Any) -> None:
        """
        Write the table as a JSON file in the schema of ``protonica/data/reference_energies``.

        Parameters
        ----------
        file : str, os.PathLike or file object
            Where to write. An existing file is replaced.
        """
        # Written out in full before the file is opened, which empties one that exists.
        text = json.dumps(self.asDict(), indent=2) + "\n"
        if hasattr(file, "write"):
            file.write(text)
            return
        try:
            path = os.fspath(file)
        except TypeError:
            raise TypeError(f"A table is written to a path or an open file, not to a "
                            f"{type(file).__name__}.") from None
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def __repr__(self) -> str:
        labels = ", ".join(f"{name}={getattr(self, name)!r}"
                           for name in ("forcefield", "waterModel", "model"))
        return f"ReferenceEnergies({labels}, residues={list(self._residues)})"

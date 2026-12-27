"""
referenceenergies.py: The table of reference deprotonation free energies for the titration moves.

A constant-pH simulation uses these energies to accept or reject its titration moves. A
:class:`ReferenceEnergies` object contains such a table. It is created in memory or read from a JSON
file with the schema of ``protonica/data/reference_energies``, and it can be written to such a file
again. :class:`~protonica.cphsimulation.CpHSimulation` takes the object as ``referenceEnergies=``.

A simulation without this argument uses the bundled table that belongs to it
(:func:`findReferenceEnergies`). The table is found from the force field of the titration sites
(:func:`forceFieldOf`), the water model (:func:`waterModelOf`) and the engine. The module imports
OpenMM only when one of these functions is called.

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

#: The unit of every value in a table. A file must declare this unit.
UNITS = "kJ/mol"

#: The key for the default value of a residue. This value is used for every titratable proton that
#: does not have a separate one.
DEFAULT = "default"

# A description of the values in a table, which is written into every file.
_QUANTITY = {
    "symbol": "Delta G_ref(A-,i)",
    "name": "reference deprotonation free energy (per titratable proton)",
    "definition": "G_ref(A-) - G_ref(AH): free energy of the deprotonated model "
                  "compound relative to the protonated form.",
    "sign_convention": "A positive value means that deprotonation is unfavorable "
                       "(AH is more stable than A-).",
}

#: The water models for which a table of reference energies can be found, with the numbers that
#: distinguish them in a System. These are the number of particles in a molecule, the charge of a
#: hydrogen (e), and the Lennard-Jones sigma (nm) and epsilon (kJ/mol) of the oxygen. The values are
#: those of the force-field files of OpenMM.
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

#: The amount by which one molecule of each water model raises the electrostatic potential of a
#: lattice sum, in kJ/mol nm^3 for a unit charge.
#:
#: In a lattice sum, the average of the potential over the whole box is zero. The potential of a
#: water molecule, averaged over the space around it, is negative, because its positive charges lie
#: outside its negative one. The potential is therefore raised everywhere in the box, by this number
#: times the number of molecules per volume of the whole box. The number is sum(q r^2) / (6 eps0)
#: over the charges of a molecule, where r is their distance from the oxygen.
WATER_POTENTIALS: Dict[str, float] = {
    "tip3p": 2.2235, "tip3pfb": 2.5275, "spce": 2.4664, "opc3": 2.4960,
    "tip4pew": 2.7476, "tip4pfb": 2.7701, "opc": 2.9079, "tip5p": 0.5978,
}

# A water is recognized as one of the models if its numbers agree with the row of the table to
# within this relative difference. The table is rounded to seven digits. Its two closest models,
# tip3pfb and spce, differ by 1e-3 in the charge of the hydrogen.
_WATER_TOLERANCE = 1e-4

#: The number of molecules per nm^3 of pure water at 298 K and 1 bar for each water model. The
#: values come from simulations with OpenMM and PME.
WATER_DENSITIES: Dict[str, float] = {
    "tip3p": 32.9, "tip3pfb": 33.2, "spce": 33.4, "opc3": 33.2, "tip4pew": 33.2, "tip4pfb": 33.3, "opc": 33.3, "tip5p": 32.9,
}

# The model of the tables for the NCMC engine. These tables are valid only if the electrostatics are
# calculated with a lattice sum, which is the case for the nonbonded methods below. The uniform
# background of a lattice sum neutralizes a box that a titration has charged.
_CHARGE_ACCUMULATION = "charge_accumulation"
_LATTICE_SUMS = ("Ewald", "PME", "LJPME")

# The units of the temperature, the ionic strength and the water density, as they are written into
# every file.
_CONDITION_UNITS = {"temperature": "K", "ionic_strength": "mol/L", "water_density": "nm^-3"}


# The metadata records that the keywords of the constructor write.
_OWN_RECORDS = ("model", "model_description", "forcefield", "water_model", "units", "conditions")


def _bundledDirectory() -> str:
    """Return the directory of the bundled tables. It is found at every call, from the location of
    this module."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "reference_energies")


def _bundledNames() -> List[str]:
    """Return the sorted names of the bundled tables, in the form that
    :meth:`ReferenceEnergies.load` accepts."""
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
    """Check a label of a table and return it. It must be a string, or ``None`` if it is not known."""
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{name} must be a string or None, got {type(value).__name__}.")
    return value


def _name(value: Any, what: str) -> str:
    """Check the name of a residue or proton and return it. It must be a string that is not empty."""
    if not isinstance(value, str) or not value:
        raise TypeError(f"{what} must be given by name (a string that is not empty), got "
                        f"{value!r}.")
    return value


def _checkRecords(metadata: Mapping[str, Any]) -> None:
    """Check that JSON can write every metadata record of a table.

    This is checked when the table is created and not only when it is saved. The error names the
    record."""
    for key, record in metadata.items():
        try:
            json.dumps({key: record})
        except (TypeError, ValueError) as error:
            raise TypeError(f"The metadata of a table cannot contain this {key!r}, because a table is written as "
                            f"JSON ({error}).") from None


def _parsed(handle: Any, shown: str) -> Any:
    """Return the content of an open JSON file. ``shown`` is the name of the file in an error
    message."""
    try:
        return json.load(handle)
    except ValueError as error:
        raise ValueError(f"{shown} is not a table of reference energies, because it is not a JSON file ({error}).") from None


def _channel(proton: Optional[str]) -> str:
    """
    Return the key under which the value of a proton is stored.

    This is the name of the proton, or :data:`DEFAULT` for ``None``. The name of the default itself
    is also accepted, because files and mappings use it.
    """
    return DEFAULT if proton is None else _name(proton, "A proton")


def _energy(value: Any, what: str) -> float:
    """Return a reference energy as a number in kJ/mol. The energy must be finite."""
    number = inUnit(value, "kilojoule_per_mole", what)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {number}.")
    return number


def _wrongCondition(name: str, value: Any) -> Optional[str]:
    """Return what the value of a calibration condition must be, or ``None`` if the given value is
    valid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "a finite number"
    if value < 0.0 or (value == 0.0 and name != "ionic_strength"):
        return "above zero" if name != "ionic_strength" else "zero or more"
    return None


def _watersOf(topology: Any) -> List[Any]:
    """Return the water residues of a topology."""
    from .integrator import WATER_RESIDUE_NAMES
    return [residue for residue in topology.residues() if residue.name in WATER_RESIDUE_NAMES]


def waterModelOf(topology: Any, system: Any) -> Tuple[Optional[str], str]:
    """
    Recognize the water model of a solvated system from one of its water molecules.

    A residue is water if its name is in :data:`protonica.integrator.WATER_RESIDUE_NAMES`. Only the
    first water residue of the topology is read. The number of its particles, the charge of its
    hydrogens and the Lennard-Jones parameters of its oxygen are looked up in :data:`WATER_MODELS`,
    with the parameters from the ``NonbondedForce`` of the System. Hydrogen and oxygen are
    identified by their element. All other water residues must have the same number of atoms. Their
    parameters are not read, because a force field gives every water molecule the same ones.

    A water is not recognized if the Lennard-Jones terms of its oxygen are not in the
    ``NonbondedForce``. This is the case for the water models in the CHARMM files of OpenMM, which
    have them in a ``CustomNonbondedForce``. A polarizable water is not recognized either.

    Parameters
    ----------
    topology : openmm.app.Topology
        The topology of the system.
    system : openmm.System
        The System with the ``NonbondedForce`` that is read.

    Returns
    -------
    (str or None, str)
        The name of the model (``"tip3p"``, ``"opc"``), or ``None`` if there is no water or if it is
        not in the table. The second value describes what was found, for use in a message.
    """
    import openmm as mm
    waters = _watersOf(topology)
    if not waters:
        return None, "no water (no residue of a water's name in the topology)"
    atoms = list(waters[0].atoms())
    if any(sum(1 for _ in residue.atoms()) != len(atoms) for residue in waters):
        return None, f"water residues that do not all have {len(atoms)} atoms like the first one"
    nonbonded = next((force for force in system.getForces()
                      if isinstance(force, mm.NonbondedForce)), None)
    if nonbonded is None:
        return None, "the water is in a System without a NonbondedForce"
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
                  f"{' and '.join(f'{charge:.7g}' for charge in charges)} e and an oxygen of sigma = {sigma:.7g} "
                  f"nm and epsilon = {epsilon:.7g} kJ/mol in the NonbondedForce, which is not one of "
                  f"{', '.join(WATER_MODELS)}")


def forceFieldOf(titrationSites: Sequence[Any]) -> Tuple[Optional[str], str]:
    """
    Return the bundled constant-pH force field from which titration sites were made.

    Every state contains the file from which it was read (:attr:`ProtonationState.source
    <protonica.titration_data.ProtonationState.source>`). For a bundled file this is the file name,
    wherever the file is stored. If all states of all sites come from the same bundled file, the
    label of this file is returned. The label is the file name before ``-constph.xml`` in lower case
    (``"amber10"``, ``"ff19sb"``). The tables of reference energies contain the same label.

    Parameters
    ----------
    titrationSites : sequence of TitrationSite
        The sites.

    Returns
    -------
    (str or None, str)
        The label, or ``None`` if the sites do not come from one bundled file. This has one of these
        reasons:

        - There are no sites.
        - A state was created in a script.
        - The states were read from another file or from two files.
        - The states of a bundled file were given Lennard-Jones parameters of another file.

        The second value describes what was found, for use in a message.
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
        return None, (f"states without a record of the file they were read from ({', '.join(byHand)})")
    if not sources:
        return None, "no titration site"
    if len(sources) > 1:
        return None, f"states read from {len(sources)} files ({', '.join(sorted(sources))})"
    label = bundledForceFieldLabel(sources[0])
    if label is not None:
        return label, label
    if bundledForceFieldLabel(sources[0].split(" (", 1)[0]) is not None:
        return None, f"states read from {sources[0]}, which were changed or extended by something else"
    return None, f"states read from {sources[0]}, which is not a bundled constant-pH force field"


def _notFound(reason: str) -> ValueError:
    """Return the error for a simulation whose table cannot be found. It gives the reason, the
    tables that exist, and the way to pass another one."""
    return ValueError(
        f"No table of reference energies was found for this simulation, because {reason}. The bundled tables are "
        f"{', '.join(_bundledNames()) or 'none'}. The name of a table contains its force field, its water model "
        "and the model of its engine. Pass any other table as referenceEnergies=, either as a ReferenceEnergies "
        "or as the path of its file.")


def _hybridMismatches(table: "ReferenceEnergies", titrationSites: Sequence[Any],
                      engine: Any, recordedOnly: bool) -> List[str]:
    """
    Return the differences between the GB settings of a hybrid table and those of the engine.

    The settings are the salt, the two dielectric constants and, if a carboxylate titrates, the
    radius of the carboxylate oxygens. The result is empty for any other engine. A table without a
    record of the radius is older than this option, so it was calibrated with the standard radius of
    the model. The standard radius is then compared, unless ``recordedOnly`` is set. A dielectric
    constant that the table does not record is not compared.
    """
    from .hybrid import CARBOXYLATE_RESIDUES, HybridGBEngine
    if not isinstance(engine, HybridGBEngine):
        return []
    found = []
    # A hybrid reference energy depends on the GB salt, but the name of a table does not contain it.
    # Without this check, a table that was calibrated with another salt would give wrong results
    # without a warning.
    salt = table.ionicStrength
    if salt is not None and not math.isclose(salt, engine.saltConcentration, abs_tol=1e-9):
        found.append(f"they were calibrated with a GB salt concentration of {salt} M, but this run uses "
                     f"{engine.saltConcentration} M (HybridGBEngine.saltConcentration)")
    gb = table._metadata.get("gb")
    if not isinstance(gb, Mapping):
        gb = {}
    # Every GB energy scales with the dielectric constants. If the inner one is 2 instead of 1, the
    # energy of deprotonating an aspartate changes by more than 100 kJ/mol.
    for record, setting, medium in (("solute_dielectric", "soluteDielectric", "solute"),
                                    ("solvent_dielectric", "solventDielectric", "solvent")):
        calibrated, wanted = gb.get(record), getattr(engine, setting)
        if calibrated is not None and not math.isclose(float(calibrated), wanted, rel_tol=1e-9):
            found.append(f"they were calibrated with a dielectric constant of {calibrated} for the {medium}, but "
                         f"this run uses {wanted} (HybridGBEngine.{setting})")
    # Only the hybrid reference energies of AS4 and GL4 depend on the GB radius of the carboxylate
    # oxygens.
    recorded = "carboxylate_radius_nm" in gb                                 # None is the standard radius
    radius = gb["carboxylate_radius_nm"] if recorded else None
    wanted = engine.carboxylateRadius
    same = (radius is None and wanted is None) or (
        radius is not None and wanted is not None
        and math.isclose(float(radius), wanted, abs_tol=1e-9))
    if not same and (recorded or not recordedOnly) and any(
            site.residueName in CARBOXYLATE_RESIDUES for site in titrationSites):
        found.append(
            f"they were calibrated with {'the standard value' if radius is None else f'{radius} nm'} as the GB "
            "radius of the carboxylate oxygens, but this run uses "
            f"{'the standard value' if wanted is None else f'{wanted} nm'} (HybridGBEngine.carboxylateRadius) and "
            "titrates a carboxylate, whose reference energy depends on this radius")
    return found


# There is no warning if the temperatures of a table and a simulation differ by no more than this
# (in K). A run at 300 K can therefore use a table for 298.15 K. A reference energy changes with the
# temperature because of the entropy of deprotonation.
_SAME_TEMPERATURE = 2.0

#: The settings in the ``"gb"`` record of a hybrid table on which its energies depend.
_OF_THE_GB_ENERGY = ("model", "saltcon_M", "carboxylate_radius_nm", "solute_dielectric", "solvent_dielectric")


def _temperatureMismatch(table: "ReferenceEnergies", temperature: float) -> Optional[str]:
    """Return a text saying that a table was calibrated at a temperature other than ``temperature``
    (in K).

    The result is ``None`` if the two temperatures agree to within :data:`_SAME_TEMPERATURE`, or if
    the table does not contain its temperature."""
    calibrated = table.temperature
    if calibrated is None or abs(calibrated - temperature) <= _SAME_TEMPERATURE:
        return None
    return f"calibrated at {calibrated:g} K, but this simulation is at {temperature:g} K"


def _methodWithoutLatticeSum(system: Any) -> Optional[str]:
    """Return the name of the nonbonded method of a System if it is not a lattice sum.

    The result is ``None`` for a lattice sum and for a System without a ``NonbondedForce``."""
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
    Find the bundled table of reference energies that belongs to a simulation.

    Three properties of the simulation determine the table. These are the force field of the
    titration sites (:func:`forceFieldOf`), the water model (:func:`waterModelOf`), and the model of
    the engine (its ``referenceModel``). The table is ``<force field>_<water>/<model>.json`` among
    the bundled ones, and the labels in the file must agree with its name. If this table does not
    exist, there is no replacement for it. A table for another force field, another water or another
    engine is not used.

    The tables of the NCMC engine were calibrated with a lattice sum, whose uniform background
    neutralizes the box. The System of this engine must therefore use a lattice sum for its
    electrostatics as well (Ewald, PME or LJPME). The table must contain a value for every
    titratable proton of every site. A table of the hybrid engine must also have been calibrated
    with the GB salt and the dielectric constants of the engine. If a carboxylate titrates, the
    radius of the carboxylate oxygens must agree as well. Neither the temperature of the table
    (:attr:`ReferenceEnergies.temperature`) nor the salt in the box is checked here.

    A :class:`~protonica.cphsimulation.CpHSimulation` calls this function if no
    ``referenceEnergies`` are given. It gives a warning if it titrates at a temperature other than
    that of the calibration. A simulation without titration sites gets an empty table.

    Parameters
    ----------
    titrationSites : sequence of TitrationSite
        The sites of the simulation.
    topology : openmm.app.Topology
        The topology of the simulation.
    system : openmm.System
        The System of the simulation.
    engine : NCMCEngine or HybridGBEngine
        The engine of the simulation.

    Returns
    -------
    ReferenceEnergies
        The table. Every call returns a new object.

    Raises
    ------
    ValueError
        In these cases:

        * One of the three properties cannot be determined.
        * There is no bundled table for them.
        * The System of an NCMC engine has no lattice sum.
        * The table does not fit the simulation.

        The message says what was found, which tables are bundled and how a table is passed.
    """
    from .titration_data import _toggling_names
    sites = list(titrationSites)
    if not sites:
        return ReferenceEnergies()
    forcefield, found = forceFieldOf(sites)
    if forcefield is None:
        raise _notFound(f"no table is bundled for the force field of its titration sites ({found})")
    if topology is None:
        raise _notFound("it has no topology, so its water model is not known")
    water, found = waterModelOf(topology, system)
    if water is None:
        raise _notFound(f"its water model is not known ({found})")
    model = engine.referenceModel
    name = f"{forcefield}_{water}/{model}.json"
    if name not in _bundledNames():
        hybrid = ((". The reference energies of the hybrid engine are GB charging free energies, which are "
                     "only valid for one GB model. The hybrid-solvent guide describes their calibration" if model.startswith("hybrid_") else
                     ""))
        raise _notFound(f"none is bundled for the force field {forcefield}, the water {water} and the model "
                        f"{model} of its engine (its name would be {name}){hybrid}")
    method = _methodWithoutLatticeSum(system) if model == _CHARGE_ACCUMULATION else None
    if method is not None:
        raise ValueError(
            f"The nonbonded method of this System is {method}"
            + (", the default of createSystem()" if method == "NoCutoff" else "")
            + ". Create the System with nonbondedMethod=PME. The bundled reference energies for this simulation, "
            f"{name}, were calibrated with a lattice sum, whose background neutralizes the charge that a "
            "titration leaves in the box. Energies for another method must be passed as referenceEnergies=.")
    table = ReferenceEnergies.load(os.path.join(_bundledDirectory(), *name.split("/")))
    said = (table.forcefield, table.waterModel, table.model)
    if said != (forcefield, water, model):
        raise ValueError(
            f"The metadata of the bundled table {name} does not match its name. According to the metadata, the "
            f"table is for the force field {said[0]!r}, the water {said[1]!r} and the model {said[2]!r}, so it is "
            "not used. Pass the table for this simulation as referenceEnergies=.")
    mismatches = _hybridMismatches(table, sites, engine, recordedOnly=False)
    if mismatches:
        raise ValueError(
            f"The reference energies of the bundled table {name} are not valid for this engine, because "
            f"{', and '.join(mismatches)}. Use the settings of the calibration, or calibrate for your settings and "
            "pass the result as referenceEnergies=.")
    missing: List[str] = []
    for site in sites:
        for proton in _toggling_names(site):
            channels = table._residues.get(site.referenceKey, {})
            if proton not in channels and DEFAULT not in channels:
                if f"{site.referenceKey}:{proton}" not in missing:
                    missing.append(f"{site.referenceKey}:{proton}")
    if missing:
        raise ValueError(
            f"The bundled table {name} has no reference energy for {', '.join(missing)}, which titrate in this "
            f"simulation. It has values for {', '.join(table.getResidues())}. Exclude these residues from the "
            "titration, or pass a table that contains them as referenceEnergies=.")
    return table


def _disagreements(table: "ReferenceEnergies", titrationSites: Sequence[Any], topology: Any,
                   system: Any, engine: Any) -> List[str]:
    """
    Return the differences between what a given table says about itself and the data of the run.

    There is one sentence for each difference. The force field, the water model and the model are
    compared. A table of the NCMC engine also needs a lattice sum. For the hybrid engine, the GB
    settings in the table are compared. There is no sentence for something that the table does not
    contain or that cannot be determined from the data. The temperature is compared later, when the
    run titrates (:func:`_temperatureMismatch`).
    """
    sites = list(titrationSites)
    found = []
    forcefield = forceFieldOf(sites)[0] if sites else None
    if table.forcefield is not None and forcefield is not None and table.forcefield != forcefield:
        found.append(f"it is for the force field {table.forcefield!r}, but the titration sites are from "
                     f"{forcefield!r}")
    water = waterModelOf(topology, system)[0] if topology is not None else None
    if table.waterModel is not None and water is not None and table.waterModel != water:
        found.append(f"it is for the water model {table.waterModel!r}, but the water of this system is {water!r}")
    model = engine.referenceModel
    if table.model is not None and table.model != model:
        # The records of a table for another model are not settings of this engine, so they are not
        # compared.
        return found + [f"it is for the model {table.model!r}, but the model of the engine is {model!r} "
                        f"({type(engine).__name__}.referenceModel)"]
    method = _methodWithoutLatticeSum(system) if table.model == _CHARGE_ACCUMULATION else None
    if method is not None:
        found.append(f"it is for the model {table.model!r}, whose energies are only valid with a lattice sum "
                     f"(nonbondedMethod=PME), but the nonbonded method of this System is {method}")
    return found + [f"its energies {sentence.removeprefix('they ')}"
                    for sentence in _hybridMismatches(table, sites, engine, recordedOnly=True)]


class ReferenceEnergies:
    """
    A table of reference deprotonation free energies, with the conditions of their calibration.

    The acceptance criterion of a titration move contains the model pKa and the reference energy of
    every proton that the move adds or removes (see :func:`protonica.titration.protonationBias`).
    The reference energy is the free energy of deprotonating the model compound, in the force field,
    the water model and the neutralization scheme of the run. A table contains these energies by
    residue and proton. It is passed to :class:`~protonica.cphsimulation.CpHSimulation` as
    ``referenceEnergies=``. The files in ``protonica/data/reference_energies`` contain such tables,
    and :func:`protonica.calibration.calibrateReferenceEnergies` measures new ones.

    A residue has the same name as in its titration site
    (:attr:`~protonica.titration_data.TitrationSite.referenceKey`). Examples are ``"AS4"`` (not
    ``"ASP"``), ``"GL4"``, ``"HIP"``, ``"LYS"`` and ``"NTERM_GLY"``. A residue can have one default
    value for all of its titratable protons, separate values for its protons, or both. The default
    is then used for the protons without a separate value. Histidine has two values, ``"HD1"`` and
    ``"HE2"``. Each of them is the energy of removing this proton from HIP.

    Energies are given as ``openmm.unit`` quantities or as numbers in kJ/mol. They are returned as
    numbers in kJ/mol.

    Parameters
    ----------
    energies : mapping, optional
        ``{residue: energy}`` for the default of a residue, or ``{residue: {proton: energy}}`` for
        its separate protons, where the key ``"default"`` stands for the default. ``None`` (the
        default) creates an empty table, from which a calibration starts. The content of a file,
        with its ``"metadata"`` and ``"residues"`` blocks, is not accepted here. :meth:`fromDict`
        makes a table from it.
    forcefield : str, optional
        The label of the constant-pH force field for which the energies were calibrated, such as
        ``"amber10"``.
    waterModel : str, optional
        The water model in which they were calibrated, such as ``"tip3p"``.
    model : str, optional
        The neutralization scheme of the engine. It is ``"charge_accumulation"`` for the NCMC engine
        and ``"hybrid_obc1"`` for the hybrid engine with OBC1.
    temperature : openmm.unit.Quantity or float, optional
        The temperature of the calibration. A number without a unit is in K.
    ionicStrength : openmm.unit.Quantity or float, optional
        The ionic strength of the calibration. A number without a unit is in mol/L.
    waterDensity : openmm.unit.Quantity or float, optional
        The number of water molecules per nm^3 of the whole box in the calibration. A number without
        a unit is in nm^-3. The energies of the NCMC engine depend on this density. It is also used
        to correct the pH of a run in a box with less water
        (:func:`protonica.calibration.boxOffset`).
    description : str, optional
        A sentence that says how the energies were obtained.
    metadata : mapping, optional
        Additional records for the metadata block of the file, such as the ``"gb"`` record of a
        hybrid table or a record of the protocol. They are stored without changes. They can only
        contain what JSON can store, which means Python strings, numbers, lists and mappings. The
        records that the keywords above write cannot be given here.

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
                raise ValueError(f"The {name.replace('_', ' ')} must be {_wrongCondition(name, value)}, not "
                                 f"{value!r}.")
        if metadata is not None:
            if not isinstance(metadata, Mapping):
                raise TypeError(f"metadata must be a mapping of further records, got "
                                f"{type(metadata).__name__}.")
            own = [key for key in metadata if key in _OWN_RECORDS]
            if own:
                raise ValueError(f"metadata cannot contain {', '.join(map(repr, own))}. Use the keyword arguments "
                                 "of ReferenceEnergies for these records.")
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
                # Without this check, the two blocks of a file would become two residues with these
                # names.
                raise ValueError(
                    "energies must map residues to their energies, but this mapping contains "
                    f"{' and '.join(map(repr, blocks))}. If it is the content of a file, with its \"metadata\" and "
                    '"residues" blocks, use ReferenceEnergies.fromDict().')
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
        """The label of the force field for which the energies were calibrated, or ``None``."""
        return self._metadata.get("forcefield")

    @property
    def waterModel(self) -> Optional[str]:
        """The water model in which the energies were calibrated, or ``None``."""
        return self._metadata.get("water_model")

    @property
    def model(self) -> Optional[str]:
        """The neutralization scheme to which the energies belong, or ``None``."""
        return self._metadata.get("model")

    @property
    def description(self) -> Optional[str]:
        """The sentence that says how the energies were obtained. It is empty if none was given."""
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
        """The number of water molecules per nm^3 of the whole box in the calibration, or ``None``."""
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
        Return the reference energy of a proton, as it is used for the acceptance of a move.

        Parameters
        ----------
        residue : str
            The residue, given by the key of its titration site (``"AS4"``, ``"HIP"``).
        proton : str, optional
            The titratable proton. If it has a separate value, this value is returned, and otherwise
            the default of the residue. ``None`` (the default) returns the default of the residue.

        Returns
        -------
        float
            The energy in kJ/mol.

        Raises
        ------
        KeyError
            If the table has no value for the residue, or if it has neither a value for the proton
            nor a default.
        """
        channels = self._residues.get(_name(residue, "A residue"))
        name = _channel(proton)
        if channels is None:
            raise KeyError(f"the table has no reference energy for residue {residue!r} (it has "
                           f"{', '.join(self._residues) or 'none'})")
        if name in channels:
            return channels[name]
        if DEFAULT in channels:
            return channels[DEFAULT]
        if proton is None:
            raise KeyError(f"residue {residue!r} has no default reference energy (it has values for "
                           f"{', '.join(channels) or 'no proton'}), so the name of the proton is needed")
        raise KeyError(f"residue {residue!r} has no reference energy for proton {proton!r} and "
                       f"no default (it has {', '.join(channels) or 'none'})")

    def setReferenceEnergy(self, residue: str, energy: Any, proton: Optional[str] = None) -> None:
        """
        Set the reference energy of a residue or of one of its protons.

        Parameters
        ----------
        residue : str
            The residue, given by the key of its titration site.
        energy : openmm.unit.Quantity or float
            The energy. A number without a unit is in kJ/mol.
        proton : str, optional
            The titratable proton to which the value belongs. ``None`` (the default) sets the
            default of the residue, which is used for every proton without a separate value.

        Notes
        -----
        The metadata of the table does not change. If a table is read from a file, changed here and
        saved, it still contains the description and the conditions of the original file.
        """
        residue = _name(residue, "A residue")
        name = _channel(proton)
        value = _energy(energy, "energy")
        self._residues.setdefault(residue, {})[name] = value

    def update(self, other: "ReferenceEnergies") -> None:
        """
        Add the values of another table to this one, in the same way as ``dict.update``.

        If both tables contain a residue, it gets the values of the other table.

        A run needs the energies of all its sites in one table. This method adds the energies of a
        residue that the user has calibrated to the bundled energies of the other residues. The
        energies of the NCMC engine depend on how much of a box is water. Each value is therefore
        converted to the :attr:`waterDensity` of this table. The metadata record ``"updates"`` says
        which values came from which table.

        Parameters
        ----------
        other : ReferenceEnergies
            The table from which the values are taken. It is not changed.

        Raises
        ------
        ValueError
            If the two tables have different water models, neutralization schemes or settings of the
            hybrid engine, or if their temperatures differ by more than 2 K. Only records that both
            tables contain are compared.

        Warns
        -----
        UserWarning
            If only one of the tables contains its water density. The values are then taken without
            a conversion.

        Notes
        -----
        An empty table becomes a table like the other one, with its labels and its conditions.
        """
        if not isinstance(other, ReferenceEnergies):
            raise TypeError(f"update() needs a table, not a {type(other).__name__}. ReferenceEnergies.load() "
                            "reads one from a file.")
        records = [{"waterModel": table.waterModel, "model": table.model, "temperature": table.temperature, **{
            f"{name} of the Generalized Born model": value for name, value in (table._metadata.get("gb") or {}).items() if name in _OF_THE_GB_ENERGY}}
            for table in (self, other)]
        for name, here in records[0].items():
            there = records[1].get(name)
            if None not in (here, there) and (abs(here - there) > _SAME_TEMPERATURE if name == "temperature" else here != there):
                raise ValueError(f"The two tables cannot be used in one run, because {name} is {here} in this one "
                                 f"and {there} in the other.")
        if not self._residues:
            own, conditions = ({name: value for name, value in record.items() if value is not None}
                               for record in ({name: self._metadata.get(name) for name in ("forcefield", "water_model", "model")}, self._metadata.get("conditions", {})))
            self._metadata = {**copy.deepcopy(other._metadata), **own}
            self._metadata["conditions"] = {**self._metadata.get("conditions", {}), **conditions}
        shift, densities = 0.0, (self.waterDensity, other.waterDensity)
        if None not in densities:
            shift = WATER_POTENTIALS.get(self.waterModel or other.waterModel or "", 0.0) * (densities[1] - densities[0])
        elif densities != (None, None):
            warnings.warn("Only one of the two tables contains the water density of its calibration boxes "
                          "(waterDensity), so the values of the other table are used without a correction. They "
                          "can be wrong by some hundredths of a pH unit, and by up to 0.8 if its boxes had not "
                          "relaxed at constant pressure (pressure=None)."
                          + (" This table has no water density, so the pKa values of runs with it are not "
                             "corrected for their box." if self.waterDensity is None else
                             ""), UserWarning, stacklevel=2)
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
        """Return the residues in the table, by the keys of their sites, in the order in which they
        were added."""
        return list(self._residues)

    def getChannels(self, residue: str) -> List[str]:
        """
        Return the keys under which a residue has values, in the order in which they were added.

        The key ``"default"`` belongs to the value for every titratable proton without a separate
        one. The other keys are the names of the protons that have a separate value.

        Raises
        ------
        KeyError
            If the table does not contain the residue.
        """
        channels = self._residues.get(_name(residue, "A residue"))
        if channels is None:
            raise KeyError(f"the table has no reference energy for residue {residue!r} (it has "
                           f"{', '.join(self._residues) or 'none'})")
        return list(channels)

    def getChannelCalibration(self, residue: str, proton: Optional[str] = None) -> Any:
        """
        Return what the calibration of this table measured for a proton.

        The result contains the estimate and its standard error. If the channel was validated, it
        also contains the protonated fraction, the refined value and the pKa at which it was
        titrated.

        The table that :func:`~protonica.calibration.calibrateReferenceEnergies` returns contains
        this result, and so does a :meth:`copy` of it. The result is not written to a file, so a
        table that was read from a file does not have it. :meth:`setReferenceEnergy` does not change
        it, because it is a record of what was measured. The value in the table may therefore be a
        different one by now.

        Parameters
        ----------
        residue : str
            The residue, given by the key of its titration site.
        proton : str, optional
            The titratable proton. It is looked up in the same way as in :meth:`getReferenceEnergy`.
            For ``None``, and for a proton without a separate channel, the default channel of the
            residue is used.

        Returns
        -------
        ChannelCalibration
            See :class:`protonica.calibration.ChannelCalibration`.

        Raises
        ------
        KeyError
            If this table has no measurement for the proton.
        """
        channels = self._calibrations.get(_name(residue, "A residue"), {})
        for name in (_channel(proton), DEFAULT):
            if name in channels:
                return channels[name]
        measured = ", ".join(f"{key}:{name}" for key, names in self._calibrations.items()
                             for name in names)
        raise KeyError(
            f"this table has no calibration record for {residue}:{_channel(proton)} (it has "
            f"{measured or 'none, because it was created by hand or read from a file, which does not contain them'})")

    def asDict(self) -> Dict[str, Any]:
        """
        Return the table in the form in which a file contains it.

        This is ``{"metadata": {...}, "residues": {residue: {proton or "default": energy in
        kJ/mol}}}``. The result is a copy, so changing it does not change the table.
        """
        return {"metadata": copy.deepcopy(self._metadata),
                "residues": {residue: dict(channels)
                             for residue, channels in self._residues.items()}}

    def _residueTable(self) -> Dict[str, Any]:
        """Return ``{"residues": ...}`` with the values of the table itself and not with a copy.

        The acceptance reads these values at every move
        (:func:`protonica.titration.protonationBias`). They must not be changed."""
        return {"residues": self._residues}

    @classmethod
    def fromDict(cls, table: Mapping[str, Any]) -> "ReferenceEnergies":
        """
        Create a table from a mapping with the schema of a file. This is the inverse of
        :meth:`asDict`.

        The mapping is ``{"metadata": {...}, "residues": {residue: {proton or "default": energy in
        kJ/mol}}}``. It can be the result of :meth:`asDict` or the content of a file, as
        ``json.load`` returns it.

        Parameters
        ----------
        table : mapping
            The two blocks. The metadata block is copied with all its records.

        Returns
        -------
        ReferenceEnergies
            A new table. It does not change if the mapping is changed afterwards.

        Raises
        ------
        TypeError
            If ``table`` is not a mapping.
        ValueError
            If the mapping does not have the schema, or if its energies are not in kJ/mol.
        """
        if not isinstance(table, Mapping):
            raise TypeError('A table is created from a mapping with a "metadata" and a "residues" block, not '
                            f"from a {type(table).__name__}.")
        return cls._fromFile(dict(table), "the mapping")

    def copy(self) -> "ReferenceEnergies":
        """Return an independent copy of the table, with the same energies, metadata and
        calibrations (:meth:`getChannelCalibration`)."""
        return copy.deepcopy(self)

    def __copy__(self) -> "ReferenceEnergies":
        return self.copy()                           # a plain copy.copy() would share the energies

    def __eq__(self, other: Any) -> bool:
        """Return whether two tables have the same energies for the same residues and protons, and
        the same metadata.

        The results of a calibration (:meth:`getChannelCalibration`) are not compared."""
        if not isinstance(other, ReferenceEnergies):
            return NotImplemented
        return self._residues == other._residues and self._metadata == other._metadata

    __hash__ = None                                  # a table can be changed, so it has no hash

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, file: Any) -> "ReferenceEnergies":
        """
        Read a table from a JSON file with the schema of ``protonica/data/reference_energies``.

        Parameters
        ----------
        file : str, os.PathLike or file object
            The file. If a relative path does not exist, it is looked up among the bundled tables.
            These can therefore be loaded by their names, for example
            ``"amber10_tip3p/charge_accumulation.json"``.

        Returns
        -------
        ReferenceEnergies
            The table. Every metadata record of the file is kept as it was read, so that
            :meth:`save` can write it again.

        Raises
        ------
        FileNotFoundError
            If the file does not exist, neither at its path nor among the bundled tables.
        ValueError
            If the file is not JSON or does not have the schema. The error is also raised if the
            energies are not in kJ/mol, or if the temperature, the ionic strength or the water
            density is declared in a unit other than K, mol/L and nm^-3 or has a value that is not
            possible.
        """
        if hasattr(file, "read"):
            shown = getattr(file, "name", None) or "the file"
            payload = _parsed(file, shown)
        else:
            try:
                path = os.fspath(file)
            except TypeError:
                hint = ((" (use ReferenceEnergies.fromDict() for a mapping)" if isinstance(file, Mapping) else ""))
                raise TypeError(f"A table is read from a path or an open file, not from a "
                                f"{type(file).__name__}{hint}.") from None
            shown = path
            if not os.path.isfile(path) and not os.path.isabs(path):
                bundled = os.path.join(_bundledDirectory(), path)
                if os.path.isfile(bundled):
                    path = bundled
                else:
                    raise FileNotFoundError(
                        f"There is no file {shown!r} ({os.path.abspath(path)}), and no bundled table has this "
                        f"name. The bundled tables are {', '.join(_bundledNames()) or 'none'}.")
            with open(path, "r", encoding="utf-8") as handle:
                payload = _parsed(handle, shown)
        return cls._fromFile(payload, shown)

    @classmethod
    def _fromFile(cls, payload: Any, shown: str) -> "ReferenceEnergies":
        """Check the content of a file or a mapping against the schema, and return it as a table.

        ``shown`` is the name of the file in an error message."""
        if not isinstance(payload, dict) or not isinstance(payload.get("residues"), dict) \
                or not isinstance(payload.get("metadata"), dict):
            raise ValueError(f'{shown} is not a table of reference energies, because it must contain a "metadata" '
                             'and a "residues" block.')
        other = [key for key in payload if key not in ("metadata", "residues")]
        if other:
            raise ValueError(f'{shown} is not a valid table of reference energies. In addition to its "metadata" '
                             f"and \"residues\" blocks it contains {', '.join(map(repr, other))}.")
        units = payload["metadata"].get("units")
        if units != UNITS:
            raise ValueError(f"The reference energies in {shown} have the unit {units!r}, but the acceptance "
                             f"needs {UNITS!r}.")
        conditions = payload["metadata"].get("conditions")
        if isinstance(conditions, Mapping):
            declared = conditions.get("units")
            for name, unit in _CONDITION_UNITS.items():
                words, value = name.replace("_", " "), conditions.get(name)
                if isinstance(declared, Mapping) and declared.get(name, unit) != unit:
                    raise ValueError(f"The {words} in {shown} has the unit {declared[name]!r}, but it must have "
                                     f"the unit {unit!r}.")
                if value is not None and _wrongCondition(name, value):
                    raise ValueError(f"The {words} in {shown} must be {_wrongCondition(name, value)}, not "
                                     f"{value!r}.")
        _checkRecords(payload["metadata"])
        table = cls.__new__(cls)
        table._metadata = copy.deepcopy(payload["metadata"])
        table._residues = {}
        table._calibrations = {}
        for residue, channels in payload["residues"].items():
            if not isinstance(channels, dict):
                raise ValueError(f'In {shown}, the entry of residue {residue!r} must map protons (or "default") '
                                 f"to energies, but it is {channels!r}.")
            kept = table._residues.setdefault(_name(residue, "A residue"), {})
            for proton, energy in channels.items():
                try:
                    kept[_name(proton, "A proton")] = _energy(energy, "energy")
                except (TypeError, ValueError):
                    raise ValueError(f"In {shown}, the reference energy of {residue}:{proton} must be a finite "
                                     f"number, not {energy!r}.") from None
        return table

    def save(self, file: Any) -> None:
        """
        Write the table to a JSON file with the schema of ``protonica/data/reference_energies``.

        Parameters
        ----------
        file : str, os.PathLike or file object
            The file to write. An existing file is replaced.
        """
        # The text is complete before the file is opened, because opening it empties an existing
        # file.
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

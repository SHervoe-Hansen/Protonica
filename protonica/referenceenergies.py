"""
referenceenergies.py: the table of reference deprotonation free energies that a constant-pH
simulation decides its titration moves with, as an object. A :class:`ReferenceEnergies` is made
in memory or read from a JSON file in the schema of ``protonica/data/reference_energies``, is
written back to such a file, and is what :class:`~protonica.cphsimulation.CpHSimulation` takes as
``referenceEnergies=``. The module does not import OpenMM.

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
import json
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ._quantities import inUnit

__all__ = ["ReferenceEnergies"]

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

# How closely a water has to agree with a row of the table, relative to the row's number. The
# table is rounded to seven digits; its two closest models, tip3pfb and spce, are 1e-3 apart in
# the charge of the hydrogen.
_WATER_TOLERANCE = 1e-4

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
    from .integrator import WATER_RESIDUE_NAMES
    waters = [residue for residue in topology.residues() if residue.name in WATER_RESIDUE_NAMES]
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
    description : str, optional
        A sentence on how the energies were obtained.
    metadata : mapping, optional
        Further records for the metadata block of the file, kept as they are (the ``"gb"``
        record of a hybrid table, a record of the protocol). The records that the keywords
        above write cannot be given here.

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
                 description: Optional[str] = None,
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
                "units": {"temperature": "K", "ionic_strength": "mol/L"},
            },
        }
        if metadata is not None:
            if not isinstance(metadata, Mapping):
                raise TypeError(f"metadata must be a mapping of further records, got "
                                f"{type(metadata).__name__}.")
            own = [key for key in metadata if key in _OWN_RECORDS]
            if own:
                raise ValueError(f"metadata cannot hold {', '.join(map(repr, own))}: the keywords "
                                 f"of ReferenceEnergies write those records.")
            self._metadata.update(copy.deepcopy(dict(metadata)))
        self._residues: Dict[str, Dict[str, float]] = {}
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
        """A table of its own with the same energies and the same metadata."""
        return copy.deepcopy(self)

    def __eq__(self, other: Any) -> bool:
        """Two tables are equal when they hold the same energies under the same residues and
        protons, and the same metadata."""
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
            The table, with the file's metadata block kept as it was read, so that
            :meth:`save` writes the file back unchanged.

        Raises
        ------
        FileNotFoundError
            If there is no such file, here or among the bundled tables.
        ValueError
            If the file is not in the schema, or declares its energies in another unit than
            kJ/mol.
        """
        if hasattr(file, "read"):
            shown = getattr(file, "name", None) or "the file"
            payload = json.load(file)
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
                payload = json.load(handle)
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
        table = cls.__new__(cls)
        table._metadata = copy.deepcopy(payload["metadata"])
        table._residues = {}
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
        payload = self.asDict()
        if hasattr(file, "write"):
            json.dump(payload, file, indent=2)
            file.write("\n")
            return
        try:
            path = os.fspath(file)
        except TypeError:
            raise TypeError(f"A table is written to a path or an open file, not to a "
                            f"{type(file).__name__}.") from None
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")

    def __repr__(self) -> str:
        labels = ", ".join(f"{name}={getattr(self, name)!r}"
                           for name in ("forcefield", "waterModel", "model"))
        return f"ReferenceEnergies({labels}, residues={list(self._residues)})"

"""
titration_data.py: Provides the data classes for titration sites and protonation states.

They contain the titration data of a constant-pH molecular dynamics (CpHMD) simulation. This
includes the titration sites, their protonation states, the charges and the Lennard-Jones
parameters.

This software is part of the Protonica project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi
    Yuming Sun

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

import json
import numbers
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np


def _inTuples(record: Any, *names: str) -> None:
    """Convert the given fields of an immutable record to tuples.

    A list inside the record could still be changed."""
    for name in names:
        object.__setattr__(record, name, tuple(getattr(record, name)))


@dataclass(frozen=True)
class NonBondedParams:
    """
    Nonbonded parameters of a single atom in one protonation state.

    Attributes
    ----------
    charge : float
        Partial charge in units of the elementary charge.
    sigma : float
        Lennard-Jones ``sigma`` in nanometers.
    epsilon : float
        Lennard-Jones ``epsilon`` in kJ/mol.
    """

    charge: float = 0.0
    sigma: float = 0.0
    epsilon: float = 0.0


@dataclass(frozen=True)
class ExceptionParams:
    """
    Parameters of a single nonbonded exception (a scaled 1-4 pair) in one protonation state.

    OpenMM stores every exception of a ``NonbondedForce`` as ``(particle1, particle2, chargeProd,
    sigma, epsilon)``. If a 1-4 pair contains a titratable atom, its ``chargeProd`` depends on the
    protonation state. It must change with the charge of the atom, in the same way as the parameters
    of the particle itself. If the force field varies ``sigma`` and ``epsilon`` between the states,
    these depend on the state as well. This record contains the index, the particles and the scaled
    parameters of the exception for one state. The parameter offsets that the switches change are
    built from these values, together with the offsets of the particles.

    Attributes
    ----------
    exceptionIndex : int
        Index of this exception in the ``NonbondedForce`` (the ``k`` in
        :meth:`openmm.NonbondedForce.setExceptionParameters`). It is the same in all states. Only
        the parameters below change.
    particle1, particle2 : int
        Topology indices of the two particles. ``setExceptionParameters`` needs them together with
        the index. They are the same in all states.
    chargeProduct : float
        Scaled product of the two charges in this state, ``coulomb14scale * q_i * q_j``, in units of
        the elementary charge squared.
    sigma : float
        Combined Lennard-Jones ``sigma`` of the pair in nanometers.
    epsilon : float
        Scaled combined Lennard-Jones ``epsilon`` of the pair, ``lj14scale * sqrt(epsilon_i *
        epsilon_j)``, in kJ/mol.
    """

    exceptionIndex: int
    particle1: int = -1
    particle2: int = -1
    chargeProduct: float = 0.0
    sigma: float = 0.0
    epsilon: float = 0.0


@dataclass(frozen=True)
class Atom:
    """
    Name, index and nonbonded parameters of a single atom in one protonation state.

    Attributes
    ----------
    name : str
        Name of the atom in the topology, such as ``"OD1"``.
    index : int, optional
        Zero-based index of the atom in the OpenMM ``Topology`` and ``System``. It is ``None`` in
        the states of a force field. The states of a site belong to a topology, so their atoms have
        an index (see :meth:`protonica.modeller.CpHModeller.getTitrationSites`).
    nonbondedParams : NonBondedParams
        Charge and Lennard-Jones parameters of the atom in this state.
    """

    name: str = ""
    index: Optional[int] = None
    nonbondedParams: NonBondedParams = field(default_factory=NonBondedParams)
    #: The atom type of the atom in this state, if the force field gives one. The bonded terms of a
    #: state are derived from these types (see
    #: :meth:`protonica.cphforcefield.CpHForceField.getResidueStates`).
    atomType: Optional[str] = None


@dataclass(frozen=True)
class BondTerm:
    """
    A harmonic bond of a protonation state, with its atoms given by name.

    An atom of the residue before this one is called ``-<name>``, and an atom of the residue after
    it is called ``+<name>``. Through a peptide bond only ``-C`` and ``+N`` can occur. The units are
    those of OpenMM, with ``length`` in nm and ``k`` in kJ/mol/nm^2.
    """
    atoms: Tuple[str, str]
    length: float
    k: float

    def __post_init__(self) -> None:
        _inTuples(self, "atoms")


@dataclass(frozen=True)
class AngleTerm:
    """A harmonic angle of a protonation state, with its atoms given by name.

    ``angle`` is in rad and ``k`` is in kJ/mol/rad^2."""
    atoms: Tuple[str, str, str]
    angle: float
    k: float

    def __post_init__(self) -> None:
        _inTuples(self, "atoms")


@dataclass(frozen=True)
class TorsionTerm:
    """
    One periodic term of a proper or improper torsion of a protonation state.

    The atoms are given by name, in the order in which the force field lists them. ``phase`` is in
    rad and ``k`` is in kJ/mol.
    """
    atoms: Tuple[str, str, str, str]
    periodicity: int
    phase: float
    k: float

    def __post_init__(self) -> None:
        _inTuples(self, "atoms")


@dataclass(frozen=True)
class CMAPTerm:
    """
    The CMAP correction of a protonation state.

    ``atoms`` contains the eight atom names of its two dihedrals, first those of the first dihedral
    and then those of the second. ``energies`` contains the map in the format of OpenMM. It has
    ``size * size`` energies in kJ/mol, and the first angle varies fastest. Both angles start at 0
    and increase in steps of ``2 pi / size``.
    """
    atoms: Tuple[str, ...]
    size: int
    energies: Tuple[float, ...]

    def __post_init__(self) -> None:
        _inTuples(self, "atoms", "energies")


@dataclass(frozen=True)
class ProtonationState:
    """
    A single protonation microstate of a titratable residue.

    It contains everything that can change with the protonation state. This includes the partial
    charges of the atoms, their Lennard-Jones parameters if they are used, the reference free energy
    and the number of protons.

    A state is immutable, and so are the atoms and terms in it. When its residue becomes a site of a
    system, a state gets atom indices, a macrostate and 1-4 exceptions. They are stored in a new
    state, which replaces the old one in :attr:`TitrationSite.protonationStates`. Use
    :func:`dataclasses.replace` to create a state that differs from another one. A sequence can be
    given as a list and is stored as a tuple.

    Attributes
    ----------
    atoms : tuple of Atom
        The atoms whose parameters define this state, in the order of the force field.
    exceptions : tuple of ExceptionParams
        The scaled 1-4 exceptions that involve titratable atoms of this residue, with their
        ``chargeProd``, ``sigma`` and ``epsilon`` in this state. They have the same order in every
        state of a site. The tuple is empty until
        :func:`protonica.nonbondedexceptions.bindNonbondedExceptions` connects the site to a
        ``NonbondedForce``. It stays empty if the system has no such exceptions.
    referenceEnergy : float
        The ``g_k`` of the ``<State>`` in the force-field file. It is ``0.0`` in both bundled files
        and is not used. The reference energies that decide the moves come from a table
        (:class:`~protonica.referenceenergies.ReferenceEnergies`).
    protonCount : int
        Number of titratable protons in this state.
    bonds, angles, torsions : tuple of BondTerm / AngleTerm / TorsionTerm
        The bonded terms of the atoms of the residue in this state, by atom names. They are empty if
        the states of the force field differ only in their charges (``amber10-constph.xml``). If a
        state changes atom types, the force field fills them (see
        :meth:`protonica.cphforcefield.CpHForceField.getResidueStates`). The terms whose parameters
        differ between the states are then switched together with the charges
        (:mod:`protonica.stateterms`).
    cmap : CMAPTerm, optional
        The CMAP correction of the residue in this state, if the force field has one.
    macrostate : hashable, optional
        A key that identifies the macrostate to which this microstate belongs. States with the same
        key represent the same form, such as the syn and anti microstates of a carboxylate, and
        ``SingleSiteMove`` treats them as one. Different tautomers, such as HID and HIE, have
        different keys and are sampled as separate macrostates. The key contains the names of the
        pKa entries for the protons of this state. It is assigned by
        :func:`protonica.titration.assignMacrostates`. If it is ``None``, no key was assigned, and
        the moves group the states by :attr:`protonCount` instead.

        The key is only used to group the states. The pH bias and the selection of proton transfers
        use :attr:`protonCount`.
    source : str, optional
        The origin of the state, as recorded by :class:`~protonica.cphforcefield.CpHForceField`. For
        a bundled constant-pH force field this is the file name (``"amber10-constph.xml"``,
        ``"ff19SB-constph.xml"``). These files are recognized by their content, wherever they are
        stored. For any other XML file it is the absolute path. It is ``None`` for a state that was
        created in another way.

        A table of reference free energies is calibrated for the states of one force field.
        :class:`~protonica.cphsimulation.CpHSimulation` uses the source to find the bundled table
        for its sites. :func:`bundledForceFieldLabel` returns the label that the table has for a
        bundled file.
    """

    atoms: Sequence[Atom] = ()
    exceptions: Sequence[ExceptionParams] = ()
    referenceEnergy: float = 0.0
    protonCount: int = 0
    macrostate: Optional[Any] = None
    bonds: Sequence[BondTerm] = ()
    angles: Sequence[AngleTerm] = ()
    torsions: Sequence[TorsionTerm] = ()
    cmap: Optional[CMAPTerm] = None
    source: Optional[str] = None

    def __post_init__(self) -> None:
        _inTuples(self, "atoms", "exceptions", "bonds", "angles", "torsions")

    def getAtomNames(self) -> List[str]:
        """
        Return the atom names of this state, in the order of the force field.

        Returns
        -------
        list of str
            The name of every atom in :attr:`atoms`.
        """
        return [atom.name for atom in self.atoms]


def _isHydrogen(name: str) -> bool:
    """Return whether an atom name is that of a hydrogen.

    The name of a hydrogen begins with an H, after any digits (``"1HD1"``)."""
    return name.lstrip("0123456789")[:1].upper() == "H"


def _toggling_protons(old_state: ProtonationState,
                      new_state: ProtonationState) -> List[Tuple[str, int]]:
    """
    Find the titratable protons that change between two protonation states.

    A proton toggles if its partial charge changes between zero (a dummy, ``n_i = 0``) and a nonzero
    value (a real proton, ``n_i = 1``). More than one proton can toggle in a transition. For
    example, both HD1 and HE2 toggle when a histidine changes between its tautomers HID and HIE. A
    heavy atom whose charge is zero in one of the states is not counted as a proton.

    Parameters
    ----------
    old_state, new_state : ProtonationState
        The states before and after the proposed change. The atoms are matched by name.

    Returns
    -------
    list of (str, int)
        ``(atom_name, nu)`` for every toggling proton, sorted by atom name. ``nu = n'_i - n_i`` is
        +1 for an added proton, whose charge becomes nonzero, and -1 for a removed one.
    """
    old_charges = {atom.name: atom.nonbondedParams.charge for atom in old_state.atoms}
    new_charges = {atom.name: atom.nonbondedParams.charge for atom in new_state.atoms}

    toggling: List[Tuple[str, int]] = []
    for name in sorted(filter(_isHydrogen, old_charges.keys() & new_charges.keys())):
        old_zero = old_charges[name] == 0
        new_zero = new_charges[name] == 0
        if old_zero != new_zero:
            toggling.append((name, 1 if old_zero else -1))
    return toggling


def _toggling_names(site: Any) -> List[str]:
    """
    Return the names of all protons that toggle between any two states of a site, sorted.

    These are the hydrogens that have no charge in one state and a charge in another. The list
    contains every name that :func:`_toggling_protons` can return for the site. These are also all
    the names for which the acceptance test can need a pKa and a reference energy.
    """
    without, charged = set(), set()
    for state in site.protonationStates:
        for atom in state.atoms:
            (without if atom.nonbondedParams.charge == 0 else charged).add(atom.name)
    return sorted(filter(_isHydrogen, without & charged))


#: The Amber names of a side chain with and without its titratable proton, by the name of its
#: template.
_FORM_NAMES = {
    "AS4": ("ASH", "ASP"), "GL4": ("GLH", "GLU"), "CYS": ("CYS", "CYM"), "LYS": ("LYS", "LYN"), "TYR": ("TYR", "TYM"),
}
#: The Amber names of a histidine (the template "HIP"), by the ring protons that it has.
_HISTIDINE_NAMES = {("HD1", "HE2"): "HIP", ("HD1",): "HID", ("HE2",): "HIE"}


@dataclass
class TitrationSite:
    """
    A titratable residue of a system with all its protonation states.

    It connects the atoms of the topology (their names and, once assigned, their indices) with the
    protonation states from the force field. The kernels for the CpHMD proposals and for NCMC use
    this class.

    Attributes
    ----------
    residueIndex : int
        Index of the residue in the OpenMM topology.
    residueName : str
        Name of the residue template that contains the states of the site. Examples are ``"AS4"``,
        ``"GL4"`` and ``"HIP"``, and for a terminus ``"NALA"`` and ``"CALA4"``.
    protonationStates : list of ProtonationState
        All protonation states of the residue. The states themselves are immutable.
    currentState : int, default=0
        Index of the current state in :attr:`protonationStates`.
    family : str, optional
        The family that is given in the ``<Protons>`` block of the template (``family="NTERM"``).
        The pKa and the reference free energy of the site are looked up under this name, and all
        templates of the family share them. The titratable termini of ``ff19SB-constph.xml`` have
        families. If it is ``None``, the residue name is used instead.
    residueId : str, optional
        The number of the residue in its chain, with its insertion code. This is the number in a PDB
        file and in ``Residue.id`` of OpenMM. It is ``None`` for a site that was created without a
        topology.
    chainId : str, optional
        The name of the chain, or ``None`` if the chain has no name.
    """

    residueIndex: int
    residueName: str
    protonationStates: List[ProtonationState]
    currentState: int = 0
    family: Optional[str] = None
    residueId: Optional[str] = None
    chainId: Optional[str] = None

    @property
    def referenceKey(self) -> str:
        """The key under which the pKa and the reference free energies of the site are looked up.

        It is the family of the site, or the residue name if the site has no family."""
        return self.family if self.family is not None else self.residueName

    @property
    def label(self) -> str:
        """The name of the site for messages, such as ``"AS4 52 of chain A (index 51)"``.

        The index in parentheses is that of the residue in the topology. If the number of the
        residue is not known, the label is ``"AS4 (residue index 51)"``."""
        if self.residueId is None:
            return f"{self.residueName} (residue index {self.residueIndex})"
        chain = f" of chain {self.chainId}" if self.chainId else ""
        return f"{self.residueName} {self.residueId}{chain} (index {self.residueIndex})"

    def __repr__(self) -> str:
        names = self.getStateNames()
        name = f" ({names[self.currentState]})" if self.currentState in range(len(names)) else ""
        return f"<TitrationSite {self.label}: state {self.currentState}{name} of {len(names)}>"

    def getTitratableHydrogens(self) -> List[str]:
        """
        Return the names of the titratable (dummy) hydrogens of this residue.

        A hydrogen is titratable if its partial charge is zero in at least one protonation state and
        nonzero in at least one other. It then changes between a real proton and a dummy without
        charge when the residue is protonated or deprotonated. The name of the atom must also be
        that of a hydrogen, which starts with ``H`` after any digits. A heavy atom whose charge is
        zero in one of the states is therefore not included.

        Returns
        -------
        list of str
            The names of these hydrogens, sorted.
        """
        return _toggling_names(self)

    def getAtomNames(self) -> List[str]:
        """
        Return the atom names of this site, taken from its first state.

        Returns
        -------
        list of str
            The atom names, or an empty list if the site has no states.
        """
        if not self.protonationStates:
            return []
        return [atom.name for atom in self.protonationStates[0].atoms]

    def getAtomIndices(self) -> List[Optional[int]]:
        """
        Return the topology indices of the atoms of this site, taken from its first state.

        Returns
        -------
        list of int
            The atom indices, or an empty list if the site has no states. An index is ``None`` until
            the site belongs to a topology.
        """
        if not self.protonationStates:
            return []
        return [atom.index for atom in self.protonationStates[0].atoms]

    def getCurrentState(self) -> ProtonationState:
        """
        Return the current protonation state.

        Returns
        -------
        ProtonationState
            The state at index :attr:`currentState`.
        """
        return self.protonationStates[self.currentState]

    def getRandomState(self, rng: Optional[np.random.Generator] = None) -> ProtonationState:
        """
        Return a random protonation state that is not the current one.

        Parameters
        ----------
        rng : numpy.random.Generator, optional
            The random number generator to use. By default, a new generator is created.

        Returns
        -------
        ProtonationState
            A state other than :attr:`currentState`. All other states have the same probability.

        Raises
        ------
        ValueError
            If the site has fewer than two protonation states.
        """
        if len(self.protonationStates) <= 1:
            raise ValueError("At least 2 states are needed to choose another one")

        if rng is None:
            rng = np.random.default_rng()

        indices = list(range(len(self.protonationStates)))
        indices.remove(self.currentState)

        random_index = int(rng.choice(indices))
        return self.protonationStates[random_index]

    def getCurrentStateIndex(self) -> int:
        """
        Return the index of the current protonation state.

        Returns
        -------
        int
            The value of :attr:`currentState`.
        """
        return self.currentState

    def getState(self, index: int) -> ProtonationState:
        """
        Return a protonation state by its index.

        Parameters
        ----------
        index : int
            Index in :attr:`protonationStates`.

        Returns
        -------
        ProtonationState
            The state with this index.
        """
        return self.protonationStates[index]

    def getNumStates(self) -> int:
        """
        Return the number of protonation states.

        Returns
        -------
        int
            ``len(self.protonationStates)``.
        """
        return len(self.protonationStates)

    def getStateNames(self) -> List[str]:
        """
        Return the names of the protonation states, in their order.

        A name describes which protons the residue has. States that differ only in the position of
        one proton therefore have the same name. For example, the four placements of the proton on
        an aspartic acid are all called ``"ASH"``. Side chains have their Amber names (``"ASP"`` and
        ``"ASH"``, ``"GLU"`` and ``"GLH"``, ``"HIP"``, ``"HID"`` and ``"HIE"``, ``"CYS"`` and
        ``"CYM"``, ``"LYS"`` and ``"LYN"``, ``"TYR"`` and ``"TYM"``). For any other site, such as a
        chain end, the names are ``"protonated"`` and ``"deprotonated"``. If the states of a site
        have more than two different numbers of protons, a state is named by its titratable protons
        (``"HA1+HA2"``).

        Returns
        -------
        list of str
            One name for each of :attr:`protonationStates`.
        """
        titratable = set(self.getTitratableHydrogens())
        held = [tuple(sorted(atom.name for atom in state.atoms
                             if atom.name in titratable and atom.nonbondedParams.charge != 0))
                for state in self.protonationStates]
        if self.residueName == "HIP" and all(protons in _HISTIDINE_NAMES for protons in held):
            return [_HISTIDINE_NAMES[protons] for protons in held]
        counts = [state.protonCount for state in self.protonationStates]
        if len(set(counts)) == 2:
            names = _FORM_NAMES.get(self.residueName, ("protonated", "deprotonated"))
            return [names[count == min(counts)] for count in counts]
        return ["+".join(protons) or "deprotonated" for protons in held]

    def getStateIndex(self, state: Union[int, str]) -> int:
        """
        Return the index of a protonation state that is given by its index or its name.

        Several states can have the same name (:meth:`getStateNames`). If the current state of the
        site has this name, its index is returned, and otherwise that of the first state with the
        name. Every site also accepts ``"protonated"`` for its states with the most protons and
        ``"deprotonated"`` for those with the fewest. This does not work if these states have more
        than one name. A deprotonated histidine, for example, is ``"HID"`` or ``"HIE"``.

        Parameters
        ----------
        state : int or str
            The index of a state in :attr:`protonationStates`, or a name.

        Returns
        -------
        int
            The index.

        Raises
        ------
        TypeError
            If ``state`` is neither a whole number nor a string.
        ValueError
            If the site has no state with this index or name, or if ``"protonated"`` or
            ``"deprotonated"`` could mean more than one of its names.
        """
        where = self.label
        if isinstance(state, str):
            names = self.getStateNames()
            found = [index for index, name in enumerate(names) if name == state]
            if not found and state in ("protonated", "deprotonated") and names:
                counts = [one.protonCount for one in self.protonationStates]
                wanted = max(counts) if state == "protonated" else min(counts)
                found = [index for index, count in enumerate(counts) if count == wanted]
                several = list(dict.fromkeys(names[index] for index in found))
                if len(several) > 1:
                    raise ValueError(f"{where} has several names for its {state} form: "
                                     f"{', '.join(several)}. Give one of these names.")
            if not found:
                raise ValueError(f"{where} has no protonation state named {state!r}. The names of its states are "
                                 f"{', '.join(dict.fromkeys(names)) or 'nothing'}.")
            return self.currentState if self.currentState in found else found[0]
        if isinstance(state, (bool, np.bool_)) or not isinstance(state, numbers.Integral):
            raise TypeError(f"A protonation state must be given by its index or its name, not as {state!r}.")
        if not 0 <= state < len(self.protonationStates):
            raise ValueError(f"{where} has no protonation state {state}. It has {len(self.protonationStates)} "
                             "states, counted from 0.")
        return int(state)


class TitrationData:
    """
    The titration sites of a simulation, in the form in which a move set receives them.

    Parameters
    ----------
    titrationSites : list of TitrationSite
        The titratable residues with their protonation states, for example from
        :meth:`protonica.modeller.CpHModeller.getTitrationSites`.

    Attributes
    ----------
    titrationSites : list of TitrationSite
        The same sites, in the same order.
    """

    def __init__(self, titrationSites: List[TitrationSite]) -> None:
        self.titrationSites = titrationSites


# ---------------------------------------------------------------------------
# Bonded terms across the states of a site
# ---------------------------------------------------------------------------

def orientedKey(names: Sequence[str]) -> Tuple[str, ...]:
    """Return a key for a bonded term that does not depend on the direction in which it was written."""
    forward, backward = tuple(names), tuple(reversed(names))
    return min(forward, backward)


def bondedTermTables(state: ProtonationState) -> Dict[str, Dict[Tuple[str, ...], Any]]:
    """
    Return the bonded terms of a state as dictionaries.

    The result is ``{"bonds": {key: (length, k)}, "angles": {key: (angle, k)}, "torsions": {key:
    [(periodicity, phase, k), ...]}}``. A key is a tuple of atom names that does not depend on the
    direction of the term. The lists of the torsions are sorted.
    """
    bonds = {tuple(sorted(t.atoms)): (t.length, t.k) for t in state.bonds}
    angles = {orientedKey(t.atoms): (t.angle, t.k) for t in state.angles}
    torsions: Dict[Tuple[str, ...], List[Tuple[int, float, float]]] = {}
    for t in state.torsions:
        torsions.setdefault(orientedKey(t.atoms), []).append((t.periodicity, t.phase, t.k))
    for terms in torsions.values():
        terms.sort()
    return {"bonds": bonds, "angles": angles, "torsions": torsions}


def stateDependentTerms(site: "TitrationSite") -> Dict[str, List[Tuple[str, ...]]]:
    """
    Return the bonded terms of a site whose parameters differ between any two of its states.

    The result is ``{"bonds": [keys], "angles": [keys], "torsions": [keys], "cmap": [atoms]}``. A
    torsion is included if its list of periodic terms differs. This is also the case if it has a
    term in one state and none in another, where its energy is zero. The entry ``cmap`` contains the
    CMAP atoms if the map differs between the states.

    Raises
    ------
    ValueError
        If some states have a CMAP term and others do not, or if the CMAP atoms differ.
    """
    states = site.protonationStates
    tables = [bondedTermTables(s) for s in states]
    out: Dict[str, List[Tuple[str, ...]]] = {}
    for kind, absent in (("bonds", None), ("angles", None), ("torsions", [])):
        keys = sorted({k for t in tables for k in t[kind]})
        out[kind] = [k for k in keys
                     if any(t[kind].get(k, absent) != tables[0][kind].get(k, absent) for t in tables[1:])]
    cmaps = [s.cmap for s in states]
    if any(c is None for c in cmaps) != all(c is None for c in cmaps):
        raise ValueError(f"{site.label}: some states have a CMAP term and others do not")
    out["cmap"] = []
    if cmaps[0] is not None:
        if any(c.atoms != cmaps[0].atoms for c in cmaps):
            raise ValueError(f"{site.label}: the CMAP atoms differ between states")
        if any(c.size != cmaps[0].size or list(c.energies) != list(cmaps[0].energies) for c in cmaps[1:]):
            out["cmap"] = [cmaps[0].atoms]
    return out


def modelPKas() -> Dict[str, Any]:
    """
    Return the experimental pKa values of the model compounds from ``protonica/data/pKa.json``.

    The format is ``{"residues": {residue: {proton or "default": pKa}}, ...}``. The file is read
    again at each call, so the caller can change the dictionary.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pKa.json")
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def favoredState(site: TitrationSite, pKaMap: Dict[str, Any], pH: float) -> int:
    """
    Return the index of the most populated state of a model compound with these pKa values at a pH.

    The weight of a state is the product of ``10**(pKa - pH)`` over the titratable protons that it
    has. The pH enters the acceptance of a move in the same way
    (:func:`~protonica.titration.protonationBias`). All states of one form have the same weight,
    such as the four placements of the proton on a carboxylate. Two forms also have the same weight
    at the pKa between them. If several states have the highest weight, the first one is returned.

    Parameters
    ----------
    site : TitrationSite
        The site. Only its states and its key are used.
    pKaMap : dict
        The pKa values, as returned by :func:`modelPKas`.
    pH : float
        The pH.

    Raises
    ------
    ValueError
        If a titratable proton of the site has no pKa.
    """
    entry = pKaMap["residues"].get(site.referenceKey, {})
    titratable = set(site.getTitratableHydrogens())
    weights = []
    for state in site.protonationStates:
        weight = 0.0                                     # the decadic logarithm of the weight
        for atom in state.atoms:
            if atom.name in titratable and atom.nonbondedParams.charge != 0:
                pKa = entry.get(atom.name, entry.get("default"))
                if pKa is None:
                    raise ValueError(f"There is no model pKa for the proton {atom.name} of {site.referenceKey}, "
                                     "so the most stable state at a given pH is not known. With pH=None, "
                                     "addTitratableHydrogens() starts every site in the first state that the "
                                     "force field lists for it.")
                weight += pKa - pH
        weights.append(weight)
    return weights.index(max(weights))


#: The XML file of the bundled constant-pH force field whose states differ only in their charges.
SHIPPED_FORCE_FIELD = "amber10-constph.xml"

#: The end of the file name of every bundled constant-pH force field. A state that was read from one
#: of these files has the file name as its source.
BUNDLED_FORCE_FIELD_SUFFIX = "-constph.xml"


def bundledForceFieldLabel(source: Optional[str]) -> Optional[str]:
    """
    Return the label of the bundled constant-pH force field from which a state was read.

    The tables of reference energies use the same label. It is the part of the file name before
    ``-constph.xml`` in lower case. The label of ``"amber10-constph.xml"`` is ``"amber10"``, and
    that of ``"ff19SB-constph.xml"`` is ``"ff19sb"``.

    The result is ``None`` for every other ``source``:

    - the path of a file that is not bundled
    - an open file
    - a state that was created in a script
    - a state that took Lennard-Jones parameters from another file, which its source mentions after
      the name
    """
    if not isinstance(source, str) or not source.endswith(BUNDLED_FORCE_FIELD_SUFFIX):
        return None
    name = source[:-len(BUNDLED_FORCE_FIELD_SUFFIX)]
    if not name or any(mark in name for mark in ("/", "\\", "<", " ")):
        return None                                      # a path or a description, not the name of a file
    return name.lower()


def hasStateDependentTerms(sites: Sequence["TitrationSite"]) -> bool:
    """Return whether any site has bonded, CMAP or Lennard-Jones terms that depend on its state."""
    for site in sites:
        if any(stateDependentTerms(site).values()):
            return True
        for name in site.getAtomNames():
            lj = {(a.nonbondedParams.sigma, a.nonbondedParams.epsilon)
                  for s in site.protonationStates for a in s.atoms if a.name == name}
            if len(lj) > 1:
                return True
    return False

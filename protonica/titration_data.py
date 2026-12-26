"""
titration_data.py: Provides dataclasses and data structures to store and manage
titration information for constant-pH molecular dynamics (CpHMD) simulations,
including titration sites, protonation states, charges, and Lennard-Jones parameters.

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

import json
import numbers
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np


@dataclass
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


@dataclass
class ExceptionParams:
    """
    Parameters of a single non-bonded exception (a scaled 1-4 pair) in one state.

    OpenMM stores every ``NonbondedForce`` exception as
    ``(particle1, particle2, chargeProd, sigma, epsilon)``. For a 1-4 pair that
    involves a titratable atom, ``chargeProd`` (and, if the force field varies them,
    ``sigma``/``epsilon``) are state-dependent: they must track the atom's charge as it
    (de)protonates, exactly as the per-particle parameters do. This record caches, per
    protonation state, the exception's identity and its scaled parameters, from which the
    parameter offsets that the switches drive are built alongside the particle offsets.

    Attributes
    ----------
    exceptionIndex : int
        Index of this exception in the ``NonbondedForce`` (the ``k`` accepted by
        :meth:`openmm.NonbondedForce.setExceptionParameters`). Stable across states -- only
        the parameters below change.
    particle1, particle2 : int
        Topology indices of the exception's two particles. ``setExceptionParameters``
        requires them alongside the index, and they are identical across states.
    chargeProduct : float
        Scaled product of the two partners' charges, ``coulomb14scale * q_i * q_j`` (units
        of elementary charge squared), for this state.
    sigma : float
        Combined Lennard-Jones ``sigma`` of the pair in nanometers.
    epsilon : float
        Scaled combined Lennard-Jones ``epsilon`` of the pair in kJ/mol,
        ``lj14scale * sqrt(epsilon_i * epsilon_j)``.
    """

    exceptionIndex: int
    particle1: int = -1
    particle2: int = -1
    chargeProduct: float = 0.0
    sigma: float = 0.0
    epsilon: float = 0.0


@dataclass
class Atom:
    """
    Identity and nonbonded parameters of a single atom within a protonation state.

    Attributes
    ----------
    name : str
        Atom name as it appears in the topology (e.g. ``"OD1"``).
    index : int, optional
        Zero-based index of the atom in the OpenMM ``Topology``/``System``. This is
        left ``None`` in the force-field definition and is assigned once the state is
        bound to a concrete topology (see
        :meth:`protonica.modeller.CpHModeller.getTitrationSites`).
    nonbondedParams : NonBondedParams
        Charge and Lennard-Jones parameters of this atom in the owning state.
    """

    name: str = ""
    index: Optional[int] = None
    nonbondedParams: NonBondedParams = field(default_factory=NonBondedParams)
    #: The force-field atom type the atom has in the owning state, when the force field names one;
    #: the bonded terms of a state are derived from these types (see
    #: :meth:`protonica.cphforcefield.CpHForceField.getResidueStates`).
    atomType: Optional[str] = None


@dataclass
class BondTerm:
    """
    A harmonic bond of a protonation state, by atom names.

    An atom of the preceding residue is named ``-<name>`` and one of the following residue
    ``+<name>``; through a peptide bond only ``-C`` and ``+N`` can occur. Units are OpenMM's:
    ``length`` in nm, ``k`` in kJ/mol/nm^2.
    """
    atoms: Tuple[str, str]
    length: float
    k: float


@dataclass
class AngleTerm:
    """A harmonic angle of a protonation state, by atom names; ``angle`` in rad, ``k`` in kJ/mol/rad^2."""
    atoms: Tuple[str, str, str]
    angle: float
    k: float


@dataclass
class TorsionTerm:
    """
    One periodic term of a proper or improper torsion of a protonation state, by atom names, in
    the order the force field wrote it; ``phase`` in rad, ``k`` in kJ/mol.
    """
    atoms: Tuple[str, str, str, str]
    periodicity: int
    phase: float
    k: float


@dataclass
class CMAPTerm:
    """
    The CMAP correction of a protonation state: the eight atom names of its two dihedrals (the
    first then the second), and the map as OpenMM stores it: ``size * size`` energies in kJ/mol,
    the first angle varying fastest, both angles from 0 in steps of ``2 pi / size``.
    """
    atoms: Tuple[str, ...]
    size: int
    energies: List[float]


@dataclass
class ProtonationState:
    """
    A single protonation microstate of a titratable residue.

    Stores everything that may change when switching between protonation states:
    the per-atom nonbonded parameters (partial charges, and Lennard-Jones terms if
    used), the reference free energy, and the proton count.

    Attributes
    ----------
    atoms : list of Atom
        The atoms whose parameters define this state, in force-field definition order.
    exceptions : list of ExceptionParams
        The scaled 1-4 non-bonded exceptions involving this residue's titratable atoms,
        with the ``chargeProd``/``sigma``/``epsilon`` they take in this state. Empty until
        the site is bound to a concrete ``NonbondedForce`` by
        :func:`protonica.nonbondedexceptions.bindNonbondedExceptions`; empty also for systems
        that define no such exceptions. Kept in the same order across every state of a site,
        so the writers can zip the from/to lists during an NCMC switch.
    referenceEnergy : float
        Reference free energy ``g_k`` for this state (from the XML force field).
        Note: these values are not yet calibrated for the explicit-solvent model and
        are currently all ``0.0``; see the project notes on reference energies.
    protonCount : int
        Number of titratable protons present in this state.
    bonds, angles, torsions : list of BondTerm / AngleTerm / TorsionTerm
        The bonded terms the residue's atoms take part in while in this state, by atom names.
        Empty for a force field whose states differ in their charges only (the shipped
        constant-pH force field); filled by the force field when a state changes atom types
        (see :meth:`protonica.cphforcefield.CpHForceField.getResidueStates`), in which case the
        terms whose parameters differ between states are switched along with the charges
        (:mod:`protonica.stateterms`).
    cmap : CMAPTerm, optional
        The residue's CMAP correction in this state, when the force field has one.
    macrostate : hashable, optional
        Degeneracy-grouping key identifying which macrostate this microstate belongs to.
        States that share a key are representationally degenerate (e.g. a carboxylate's
        syn/anti microstates) and are collapsed by ``SingleSiteMove``; distinct tautomers
        (HID vs HIE) carry distinct keys and are sampled as separate macrostates. The key
        is the state's channel signature (the pKa entries of the protons it carries, by
        their names), assigned by :func:`protonica.titration.assignMacrostates`. Left ``None`` when unassigned, in
        which case the move base falls back to grouping by :attr:`protonCount`.

        See Also
        --------
        This is the degeneracy key only; :attr:`protonCount` remains the stoichiometry
        used for the pH bias and for proton-transfer targeting.
    source : str, optional
        Where the state was read from, as :class:`~protonica.cphforcefield.CpHForceField`
        records it: the file name of a bundled constant-pH force field
        (``"amber10-constph.xml"``, ``"ff19SB-constph.xml"``), recognized by its content
        wherever the file lives, otherwise the absolute path of the XML file; ``None`` for a
        state built otherwise. A table of reference free energies is calibrated for the states
        of one force field, and this is how :class:`~protonica.cphsimulation.CpHSimulation`
        finds the bundled table of its sites (:func:`bundledForceFieldLabel` gives the label a
        table declares for a bundled file).
    """

    atoms: List[Atom] = field(default_factory=list)
    exceptions: List[ExceptionParams] = field(default_factory=list)
    referenceEnergy: float = 0.0
    protonCount: int = 0
    macrostate: Optional[Any] = None
    bonds: List[BondTerm] = field(default_factory=list)
    angles: List[AngleTerm] = field(default_factory=list)
    torsions: List[TorsionTerm] = field(default_factory=list)
    cmap: Optional[CMAPTerm] = None
    source: Optional[str] = None

    def getAtomNames(self) -> List[str]:
        """
        Return the atom names of this state, in definition order.

        Returns
        -------
        list of str
            The name of every atom in :attr:`atoms`.
        """
        return [atom.name for atom in self.atoms]


def _toggling_protons(old_state: ProtonationState,
                      new_state: ProtonationState) -> List[Tuple[str, int]]:
    """
    Identify the titratable protons that change between two protonation states.

    A proton "toggles" when its partial charge switches between zero (deprotonated dummy,
    ``n_i = 0``) and non-zero (real proton, ``n_i = 1``). A transition can toggle more than
    one proton: a histidine HID<->HIE tautomerization swaps both HD1 and HE2.

    Parameters
    ----------
    old_state, new_state : ProtonationState
        The states before and after the proposed change; atoms are matched by name.

    Returns
    -------
    list of (str, int)
        ``(atom_name, nu)`` for every toggling proton, with ``nu = n'_i - n_i`` (+1 for a
        proton added, zero -> non-zero; -1 for one removed). Sorted by atom name.
    """
    old_charges = {atom.name: atom.nonbondedParams.charge for atom in old_state.atoms}
    new_charges = {atom.name: atom.nonbondedParams.charge for atom in new_state.atoms}

    toggling: List[Tuple[str, int]] = []
    for name in sorted(old_charges.keys() & new_charges.keys()):
        old_zero = old_charges[name] == 0
        new_zero = new_charges[name] == 0
        if old_zero != new_zero:
            toggling.append((name, 1 if old_zero else -1))
    return toggling


def _toggling_names(site: Any) -> List[str]:
    """
    The names of the atoms that toggle between some two states of a site, sorted: every name
    :func:`_toggling_protons` can report for it, and so every name the acceptance can ask a pKa
    and a reference energy for (an atom that is without charge in one state and charged in
    another).
    """
    without, charged = set(), set()
    for state in site.protonationStates:
        for atom in state.atoms:
            (without if atom.nonbondedParams.charge == 0 else charged).add(atom.name)
    return sorted(without & charged)


#: What AMBER calls a side chain with its titratable proton and without it, by the name of its template.
_FORM_NAMES = {
    "AS4": ("ASH", "ASP"), "GL4": ("GLH", "GLU"), "CYS": ("CYS", "CYM"), "LYS": ("LYS", "LYN"), "TYR": ("TYR", "TYM"),
}
#: What it calls a histidine (the template "HIP"), by the ring protons it holds.
_HISTIDINE_NAMES = {("HD1", "HE2"): "HIP", ("HD1",): "HID", ("HE2",): "HIE"}


@dataclass
class TitrationSite:
    """
    All protonation states of a single titratable residue in a system.

    Links topology information (atom names and, once assigned, atom indices) to the
    protonation-state data from the force field, providing a structured view for the
    CpHMD proposal and NCMC kernels.

    Attributes
    ----------
    residueIndex : int
        Index of the residue in the OpenMM topology.
    residueName : str
        Name of the residue template whose states the site has (e.g. ``"AS4"``, ``"GL4"``,
        ``"HIP"``; a terminus: ``"NALA"``, ``"CALA4"``).
    protonationStates : list of ProtonationState
        All enumerated protonation states for this residue.
    currentState : int, default=0
        Index into :attr:`protonationStates` of the currently active state.
    family : str, optional
        The family the template's ``<Protons>`` block names (``family="NTERM"``), under which the
        site's pKa and reference free energy are looked up, shared by every template of the family
        (the titratable termini of ``ff19SB-constph.xml``). ``None``: the residue name is the key.
    residueId : str, optional
        The number of the residue in its chain, with its insertion code: what a PDB file calls it, and
        ``Residue.id`` in OpenMM. ``None`` for a site made without a topology.
    chainId : str, optional
        The name of the chain, ``None`` where it has none.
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
        """The key of the site's pKa and reference free energies: its family, else its residue name."""
        return self.family if self.family is not None else self.residueName

    @property
    def label(self) -> str:
        """The site as a message names it: ``"AS4 52 of chain A (index 51)"``, with the residue's index in the
        topology in brackets, or ``"AS4 (residue index 51)"`` where the number of the residue is not known."""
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

        A hydrogen is considered titratable if its partial charge is zero in at least
        one protonation state and non-zero in at least one other -- i.e. it toggles
        between a real proton and a charge-free dummy as the residue (de)protonates --
        and its atom name denotes a hydrogen (starts with ``H``, ignoring any leading
        digits), so a heavy atom that merely reaches zero charge is not misclassified.

        Returns
        -------
        list of str
            Names of the toggling hydrogens (unordered).
        """
        charge_state = {}
        result = set()

        for state in self.protonationStates:
            for atom in state.atoms:
                name = atom.name
                charge = atom.nonbondedParams.charge

                if name not in charge_state:
                    charge_state[name] = {"zero": False, "nonzero": False}

                if charge == 0:
                    charge_state[name]["zero"] = True
                else:
                    charge_state[name]["nonzero"] = True

                # A titratable proton both toggles (charge-free dummy <-> real proton) AND is a
                # hydrogen. Require the hydrogen name -- after any leading digits, e.g. the "1" in
                # "1HD1" -- so a heavy atom whose charge merely happens to reach exactly 0.0 in some
                # state is not misreported as a titratable proton (which would corrupt the pH-bias
                # and macrostate logic that consume this list).
                if (charge_state[name]["zero"] and charge_state[name]["nonzero"]
                        and name.lstrip("0123456789")[:1].upper() == "H"):
                    result.add(name)

        return list(result)

    def getAtomNames(self) -> List[str]:
        """
        Return the atom names of this site (taken from the first state).

        Returns
        -------
        list of str
            Atom names, or an empty list if no states are defined.
        """
        if not self.protonationStates:
            return []
        return [atom.name for atom in self.protonationStates[0].atoms]

    def getAtomIndices(self) -> List[Optional[int]]:
        """
        Return the topology atom indices of this site (taken from the first state).

        Returns
        -------
        list of int
            Atom indices, or an empty list if no states are defined. Entries are
            ``None`` until the site has been bound to a concrete topology.
        """
        if not self.protonationStates:
            return []
        return [atom.index for atom in self.protonationStates[0].atoms]

    def getCurrentState(self) -> ProtonationState:
        """
        Return the currently active protonation state.

        Returns
        -------
        ProtonationState
            The state at index :attr:`currentState`.
        """
        return self.protonationStates[self.currentState]

    def getRandomState(self, rng: Optional[np.random.Generator] = None) -> ProtonationState:
        """
        Return a random protonation state different from the current one.

        Parameters
        ----------
        rng : numpy.random.Generator, optional
            Random number generator to draw from. A default generator is created if
            none is supplied.

        Returns
        -------
        ProtonationState
            A uniformly chosen state other than :attr:`currentState`.

        Raises
        ------
        ValueError
            If the site has fewer than two protonation states.
        """
        if len(self.protonationStates) <= 1:
            raise ValueError("Need at least 2 states to get an alternative")

        if rng is None:
            rng = np.random.default_rng()

        indices = list(range(len(self.protonationStates)))
        indices.remove(self.currentState)

        random_index = int(rng.choice(indices))
        return self.protonationStates[random_index]

    def getCurrentStateIndex(self) -> int:
        """
        Return the index of the currently active protonation state.

        Returns
        -------
        int
            The value of :attr:`currentState`.
        """
        return self.currentState

    def getState(self, index: int) -> ProtonationState:
        """
        Return a protonation state by index.

        Parameters
        ----------
        index : int
            Index into :attr:`protonationStates`.

        Returns
        -------
        ProtonationState
            The requested state.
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
        Return the name of every protonation state, in their order.

        A name says which protons the residue holds, so states that differ only in where one proton
        sits share it: the four placements on an aspartic acid are all ``"ASH"``. The side chains have
        the names that AMBER gives them (``"ASP"`` and ``"ASH"``, ``"GLU"`` and ``"GLH"``, ``"HIP"``,
        ``"HID"`` and ``"HIE"``, ``"CYS"`` and ``"CYM"``, ``"LYS"`` and ``"LYN"``, ``"TYR"`` and
        ``"TYM"``). Any other site, a chain end say, is ``"protonated"`` or ``"deprotonated"``, and one
        whose states have more than two numbers of protons is named by the titratable protons that a
        state holds (``"HA1+HA2"``).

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
        Return the index of a protonation state that is given by its index or by a name.

        Several states can have one name (:meth:`getStateNames`). It gives the one the site is in, if
        that has the name, and otherwise the first. Every site takes ``"protonated"`` and
        ``"deprotonated"`` as well, for its states with the most protons and those with the fewest,
        unless these have more than one name: a deprotonated histidine is ``"HID"`` or ``"HIE"``.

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
            If the site has no state of that index or name, or ``"protonated"`` or ``"deprotonated"``
            could be more than one of its names.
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
                    raise ValueError(f"{where} is {state} as {' and as '.join(several)}. Give one of these names.")
            if not found:
                raise ValueError(f"{where} has no protonation state named {state!r}; its states are named "
                                 f"{', '.join(dict.fromkeys(names)) or 'nothing'}.")
            return self.currentState if self.currentState in found else found[0]
        if isinstance(state, (bool, np.bool_)) or not isinstance(state, numbers.Integral):
            raise TypeError(f"A protonation state is given by its index or by its name, not by {state!r}.")
        if not 0 <= state < len(self.protonationStates):
            raise ValueError(f"{where} has no protonation state {state}; it has {len(self.protonationStates)}, "
                             f"counted from 0.")
        return int(state)


class TitrationData:
    """
    Lightweight, indexed accessor over a collection of :class:`TitrationSite` objects.

    ``TitrationData`` wraps a list of titration sites (those of
    :meth:`protonica.modeller.CpHModeller.getTitrationSites`, say) and
    exposes convenient ``(siteIndex, stateIndex)`` lookups of the per-state charges,
    reference energies, proton counts, and atom indices. It is a thin metadata accessor
    over the same sites the Monte Carlo proposal and NCMC kernels use -- those read the
    ``protonationStates`` directly rather than through these accessors. It does not modify
    the OpenMM ``System``; it only organizes existing metadata for fast access.

    Parameters
    ----------
    titrationSites : list of TitrationSite
        The titratable residues (with their protonation states) to manage.

    Attributes
    ----------
    titrationSites : list of TitrationSite
        The wrapped titration sites, in the order supplied.
    """

    def __init__(self, titrationSites: List[TitrationSite]) -> None:
        self.titrationSites = titrationSites

    def getNumSites(self) -> int:
        """
        Return the number of titration sites.

        Returns
        -------
        int
            ``len(self.titrationSites)``.
        """
        return len(self.titrationSites)

    def getAtomIndices(self, siteIndex: int) -> List[Optional[int]]:
        """
        Return the topology atom indices for a site.

        Parameters
        ----------
        siteIndex : int
            Index of the titration site.

        Returns
        -------
        list of int
            Atom indices for the site (``None`` entries until bound to a topology).
        """
        return self.titrationSites[siteIndex].getAtomIndices()

    def getCharges(self, siteIndex: int, stateIndex: int) -> List[float]:
        """
        Return the per-atom partial charges of a given state of a site.

        Parameters
        ----------
        siteIndex : int
            Index of the titration site.
        stateIndex : int
            Index of the protonation state within that site.

        Returns
        -------
        list of float
            Partial charges, in the site's atom order.
        """
        state = self.titrationSites[siteIndex].protonationStates[stateIndex]
        return [atom.nonbondedParams.charge for atom in state.atoms]

    def getReferenceEnergy(self, siteIndex: int, stateIndex: int) -> float:
        """
        Return the per-state ``g_k`` carried on the constant-pH force-field XML ``<State>``.

        Parameters
        ----------
        siteIndex : int
            Index of the titration site.
        stateIndex : int
            Index of the protonation state within that site.

        Returns
        -------
        float
            The state's ``g_k`` as read from the force-field XML. This is a placeholder
            (``0.0`` for every shipped state) and is **not** the calibrated reference free
            energy the sampler applies: the acceptance criterion uses the per-proton
            ``Delta G_ref`` loaded from ``data/reference_energies/`` by
            :class:`~protonica.titration.TitrationManager`, not this field.
        """
        return self.titrationSites[siteIndex].protonationStates[stateIndex].referenceEnergy

    def getProtonCount(self, siteIndex: int, stateIndex: int) -> int:
        """
        Return the proton count of a given state of a site.

        Parameters
        ----------
        siteIndex : int
            Index of the titration site.
        stateIndex : int
            Index of the protonation state within that site.

        Returns
        -------
        int
            Number of titratable protons in the state.
        """
        return self.titrationSites[siteIndex].protonationStates[stateIndex].protonCount


# ---------------------------------------------------------------------------
# Bonded terms across the states of a site
# ---------------------------------------------------------------------------

def orientedKey(names: Sequence[str]) -> Tuple[str, ...]:
    """A key that identifies a bonded term independently of the direction it was written in."""
    forward, backward = tuple(names), tuple(reversed(names))
    return min(forward, backward)


def bondedTermTables(state: ProtonationState) -> Dict[str, Dict[Tuple[str, ...], Any]]:
    """
    The bonded terms of a state as dictionaries keyed by oriented atom-name tuples.

    Returns ``{"bonds": {key: (length, k)}, "angles": {key: (angle, k)},
    "torsions": {key: [(periodicity, phase, k), ...]}}``, the torsion lists sorted.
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
    The bonded terms of a site whose parameters differ between any two of its states.

    Returns ``{"bonds": [keys], "angles": [keys], "torsions": [keys], "cmap": [atoms]}``; a
    torsion key counts as different when its list of periodic terms differs (a 4-tuple that
    has a term in one state and none in another is included: its energy is zero there). The
    ``cmap`` entry holds the CMAP atoms when the map differs between states.

    Raises
    ------
    ValueError
        If some states carry a CMAP term and others none, or the CMAP atoms differ.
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
        raise ValueError(f"{site.label}: some states carry a CMAP term and others do not")
    out["cmap"] = []
    if cmaps[0] is not None:
        if any(c.atoms != cmaps[0].atoms for c in cmaps):
            raise ValueError(f"{site.label}: the CMAP atoms differ between states")
        if any(c.size != cmaps[0].size or list(c.energies) != list(cmaps[0].energies) for c in cmaps[1:]):
            out["cmap"] = [cmaps[0].atoms]
    return out


def modelPKas() -> Dict[str, Any]:
    """
    The experimental pKa values of the model compounds, as ``protonica/data/pKa.json`` holds them:
    ``{"residues": {residue: {proton or "default": pKa}}, ...}``. The file is read at each call, so
    the dictionary is the caller's own.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pKa.json")
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def favouredState(site: TitrationSite, pKaMap: Dict[str, Any], pH: float) -> int:
    """
    The protonation state that a model compound with these pKa values is found in most at a pH.

    A state weighs the product of ``10**(pKa - pH)`` over the titratable protons it holds, which is
    how the pH enters the acceptance of a move (:func:`~protonica.titration.protonationBias`). The
    states of one form weigh the same (the four placements of a carboxylate's proton), and so do two
    forms at the pKa between them; the first of the heaviest states is the one returned.

    Parameters
    ----------
    site : TitrationSite
        The site; only its states and its key are read.
    pKaMap : dict
        As :func:`modelPKas` returns it.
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
        weight = 0.0                                     # its decadic logarithm
        for atom in state.atoms:
            if atom.name in titratable and atom.nonbondedParams.charge != 0:
                pKa = entry.get(atom.name, entry.get("default"))
                if pKa is None:
                    raise ValueError(f"No model pKa is known for the proton {atom.name} of {site.referenceKey}, so "
                                     f"the state that a pH favours is not known either. With pH=None, "
                                     f"addTitratableHydrogens() starts every site in the first state that the force "
                                     f"field lists for it.")
                weight += pKa - pH
        weights.append(weight)
    return weights.index(max(weights))


#: The shipped constant-pH force field (the name of its XML file), which the shipped reference free
#: energies are calibrated for.
SHIPPED_FORCE_FIELD = "amber10-constph.xml"

#: What the file name of a bundled constant-pH force field ends with. A state read from one of
#: them records that file name as its source.
BUNDLED_FORCE_FIELD_SUFFIX = "-constph.xml"


def bundledForceFieldLabel(source: Optional[str]) -> Optional[str]:
    """
    The label of the bundled constant-pH force field that a state's ``source`` names, as the
    tables of reference energies declare it: the file's name before ``-constph.xml`` in lower
    case (``"amber10"`` for ``"amber10-constph.xml"``, ``"ff19sb"`` for ``"ff19SB-constph.xml"``).
    ``None`` for every other source: the path of a file that is not bundled, an open file, a
    state built by hand, and a state that took Lennard-Jones parameters from another file (its
    source says so after the name).
    """
    if not isinstance(source, str) or not source.endswith(BUNDLED_FORCE_FIELD_SUFFIX):
        return None
    name = source[:-len(BUNDLED_FORCE_FIELD_SUFFIX)]
    if not name or any(mark in name for mark in ("/", "\\", "<", " ")):
        return None                                      # a path or a description, not a file's name
    return name.lower()


def hasStateDependentTerms(sites: Sequence["TitrationSite"]) -> bool:
    """Whether any site switches a bonded or CMAP term, or a Lennard-Jones parameter, with its state."""
    for site in sites:
        if any(stateDependentTerms(site).values()):
            return True
        for name in site.getAtomNames():
            lj = {(a.nonbondedParams.sigma, a.nonbondedParams.epsilon)
                  for s in site.protonationStates for a in s.atoms if a.name == name}
            if len(lj) > 1:
                return True
    return False

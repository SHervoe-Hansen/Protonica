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

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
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
    exception_index : int
        Index of this exception in the ``NonbondedForce`` (the ``k`` accepted by
        :meth:`openmm.NonbondedForce.setExceptionParameters`). Stable across states -- only
        the parameters below change.
    particle1, particle2 : int
        Topology indices of the exception's two particles. ``setExceptionParameters``
        requires them alongside the index, and they are identical across states.
    charge_product : float
        Scaled product of the two partners' charges, ``coulomb14scale * q_i * q_j`` (units
        of elementary charge squared), for this state.
    sigma : float
        Combined Lennard-Jones ``sigma`` of the pair in nanometers.
    epsilon : float
        Scaled combined Lennard-Jones ``epsilon`` of the pair in kJ/mol,
        ``lj14scale * sqrt(epsilon_i * epsilon_j)``.
    """

    exception_index: int
    particle1: int = -1
    particle2: int = -1
    charge_product: float = 0.0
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
        left ``None`` in the force-field definition and is assigned by the builder
        once the state is bound to a concrete topology (see
        :meth:`protonica.protonationbuilder.ProtonationBuilder._buildTitrationSite`).
    nonbonded_params : NonBondedParams
        Charge and Lennard-Jones parameters of this atom in the owning state.
    """

    name: str = ""
    index: Optional[int] = None
    nonbonded_params: NonBondedParams = field(default_factory=NonBondedParams)
    #: The force-field atom type the atom has in the owning state, when the force field names one;
    #: the bonded terms of a state are derived from these types (see
    #: :meth:`protonica.cphforcefield.CpHForceField.getResidueStates`).
    atom_type: Optional[str] = None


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
        :func:`protonica.protonationbuilder.bindNonbondedExceptions`; empty also for systems
        that define no such exceptions. Kept in the same order across every state of a site,
        so the writers can zip the from/to lists during an NCMC switch.
    reference_energy : float
        Reference free energy ``g_k`` for this state (from the XML force field).
        Note: these values are not yet calibrated for the explicit-solvent model and
        are currently all ``0.0``; see the project notes on reference energies.
    proton_count : int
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
        is the state's pKa signature, assigned by
        :func:`protonica.titration.assign_macrostates`. Left ``None`` when unassigned, in
        which case the move base falls back to grouping by :attr:`proton_count`.

        See Also
        --------
        This is the degeneracy key only; :attr:`proton_count` remains the stoichiometry
        used for the pH bias and for proton-transfer targeting.
    source : str, optional
        Where the state was read from, as :class:`~protonica.cphforcefield.CpHForceField`
        records it: :data:`SHIPPED_FORCE_FIELD` for the shipped constant-pH force field,
        recognized by its content wherever the file lives, otherwise the absolute path of the
        XML file; ``None`` for a state built otherwise. The shipped reference free energies are
        calibrated for the shipped force field's states only, which
        :class:`~protonica.cphsimulation.CpHSimulation` checks before it uses them.
    """

    atoms: List[Atom] = field(default_factory=list)
    exceptions: List[ExceptionParams] = field(default_factory=list)
    reference_energy: float = 0.0
    proton_count: int = 0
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
    old_charges = {atom.name: atom.nonbonded_params.charge for atom in old_state.atoms}
    new_charges = {atom.name: atom.nonbonded_params.charge for atom in new_state.atoms}

    toggling: List[Tuple[str, int]] = []
    for name in sorted(old_charges.keys() & new_charges.keys()):
        old_zero = old_charges[name] == 0
        new_zero = new_charges[name] == 0
        if old_zero != new_zero:
            toggling.append((name, 1 if old_zero else -1))
    return toggling


@dataclass
class TitrationSite:
    """
    All protonation states of a single titratable residue in a system.

    Links topology information (atom names and, once assigned, atom indices) to the
    protonation-state data from the force field, providing a structured view for the
    CpHMD proposal and NCMC kernels.

    Attributes
    ----------
    residue_index : int
        Index of the residue in the OpenMM topology.
    residue_name : str
        Name of the residue template whose states the site has (e.g. ``"AS4"``, ``"GL4"``,
        ``"HIP"``; a terminus: ``"NALA"``, ``"CALA4"``).
    protonation_states : list of ProtonationState
        All enumerated protonation states for this residue.
    current_state : int, default=0
        Index into :attr:`protonation_states` of the currently active state.
    family : str, optional
        The family the template's ``<Protons>`` block names (``family="NTERM"``), under which the
        site's pKa and reference free energy are looked up, shared by every template of the family
        (the titratable termini of ``ff19SB-constph.xml``). ``None``: the residue name is the key.
    """

    residue_index: int
    residue_name: str
    protonation_states: List[ProtonationState]
    current_state: int = 0
    family: Optional[str] = None

    @property
    def reference_key(self) -> str:
        """The key of the site's pKa and reference free energies: its family, else its residue name."""
        return self.family if self.family is not None else self.residue_name

    def __repr__(self) -> str:
        family = "" if self.family is None else f", family={self.family!r}"
        return (
            f"TitrationSite(residue_name={self.residue_name!r}, "
            f"residue_index={self.residue_index}, "
            f"protonation_states={self.protonation_states}, "
            f"current_state={self.current_state}{family})"
        )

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

        for state in self.protonation_states:
            for atom in state.atoms:
                name = atom.name
                charge = atom.nonbonded_params.charge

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
        if not self.protonation_states:
            return []
        return [atom.name for atom in self.protonation_states[0].atoms]

    def getAtomIndices(self) -> List[Optional[int]]:
        """
        Return the topology atom indices of this site (taken from the first state).

        Returns
        -------
        list of int
            Atom indices, or an empty list if no states are defined. Entries are
            ``None`` until the site has been bound to a concrete topology by the builder.
        """
        if not self.protonation_states:
            return []
        return [atom.index for atom in self.protonation_states[0].atoms]

    def getCurrentState(self) -> ProtonationState:
        """
        Return the currently active protonation state.

        Returns
        -------
        ProtonationState
            The state at index :attr:`current_state`.
        """
        return self.protonation_states[self.current_state]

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
            A uniformly chosen state other than :attr:`current_state`.

        Raises
        ------
        ValueError
            If the site has fewer than two protonation states.
        """
        if len(self.protonation_states) <= 1:
            raise ValueError("Need at least 2 states to get an alternative")

        if rng is None:
            rng = np.random.default_rng()

        indices = list(range(len(self.protonation_states)))
        indices.remove(self.current_state)

        random_index = int(rng.choice(indices))
        return self.protonation_states[random_index]

    def getCurrentStateIndex(self) -> int:
        """
        Return the index of the currently active protonation state.

        Returns
        -------
        int
            The value of :attr:`current_state`.
        """
        return self.current_state

    def getState(self, index: int) -> ProtonationState:
        """
        Return a protonation state by index.

        Parameters
        ----------
        index : int
            Index into :attr:`protonation_states`.

        Returns
        -------
        ProtonationState
            The requested state.
        """
        return self.protonation_states[index]

    def getNumStates(self) -> int:
        """
        Return the number of protonation states.

        Returns
        -------
        int
            ``len(self.protonation_states)``.
        """
        return len(self.protonation_states)


class TitrationData:
    """
    Lightweight, indexed accessor over a collection of :class:`TitrationSite` objects.

    ``TitrationData`` wraps the list of titration sites produced by the builder and
    exposes convenient ``(site_index, state_index)`` lookups of the per-state charges,
    reference energies, proton counts, and atom indices. It is a thin metadata accessor
    over the same sites the Monte Carlo proposal and NCMC kernels use -- those read the
    ``protonation_states`` directly rather than through these accessors. It does not modify
    the OpenMM ``System``; it only organizes existing metadata for fast access.

    Parameters
    ----------
    titration_sites : list of TitrationSite
        The titratable residues (with their protonation states) to manage.

    Attributes
    ----------
    titration_sites : list of TitrationSite
        The wrapped titration sites, in the order supplied.
    """

    def __init__(self, titration_sites: List[TitrationSite]) -> None:
        self.titration_sites = titration_sites

    def getNumSites(self) -> int:
        """
        Return the number of titration sites.

        Returns
        -------
        int
            ``len(self.titration_sites)``.
        """
        return len(self.titration_sites)

    def getAtomIndices(self, site_index: int) -> List[Optional[int]]:
        """
        Return the topology atom indices for a site.

        Parameters
        ----------
        site_index : int
            Index of the titration site.

        Returns
        -------
        list of int
            Atom indices for the site (``None`` entries until bound to a topology).
        """
        return self.titration_sites[site_index].getAtomIndices()

    def getCharges(self, site_index: int, state_index: int) -> List[float]:
        """
        Return the per-atom partial charges of a given state of a site.

        Parameters
        ----------
        site_index : int
            Index of the titration site.
        state_index : int
            Index of the protonation state within that site.

        Returns
        -------
        list of float
            Partial charges, in the site's atom order.
        """
        state = self.titration_sites[site_index].protonation_states[state_index]
        return [atom.nonbonded_params.charge for atom in state.atoms]

    def getReferenceEnergy(self, site_index: int, state_index: int) -> float:
        """
        Return the per-state ``g_k`` carried on the constant-pH force-field XML ``<State>``.

        Parameters
        ----------
        site_index : int
            Index of the titration site.
        state_index : int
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
        return self.titration_sites[site_index].protonation_states[state_index].reference_energy

    def getProtonCount(self, site_index: int, state_index: int) -> int:
        """
        Return the proton count of a given state of a site.

        Parameters
        ----------
        site_index : int
            Index of the titration site.
        state_index : int
            Index of the protonation state within that site.

        Returns
        -------
        int
            Number of titratable protons in the state.
        """
        return self.titration_sites[site_index].protonation_states[state_index].proton_count


# ---------------------------------------------------------------------------
# Bonded terms across the states of a site
# ---------------------------------------------------------------------------

def oriented_key(names: Sequence[str]) -> Tuple[str, ...]:
    """A key that identifies a bonded term independently of the direction it was written in."""
    forward, backward = tuple(names), tuple(reversed(names))
    return min(forward, backward)


def bonded_term_tables(state: ProtonationState) -> Dict[str, Dict[Tuple[str, ...], Any]]:
    """
    The bonded terms of a state as dictionaries keyed by oriented atom-name tuples.

    Returns ``{"bonds": {key: (length, k)}, "angles": {key: (angle, k)},
    "torsions": {key: [(periodicity, phase, k), ...]}}``, the torsion lists sorted.
    """
    bonds = {tuple(sorted(t.atoms)): (t.length, t.k) for t in state.bonds}
    angles = {oriented_key(t.atoms): (t.angle, t.k) for t in state.angles}
    torsions: Dict[Tuple[str, ...], List[Tuple[int, float, float]]] = {}
    for t in state.torsions:
        torsions.setdefault(oriented_key(t.atoms), []).append((t.periodicity, t.phase, t.k))
    for terms in torsions.values():
        terms.sort()
    return {"bonds": bonds, "angles": angles, "torsions": torsions}


def state_dependent_terms(site: "TitrationSite") -> Dict[str, List[Tuple[str, ...]]]:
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
    states = site.protonation_states
    tables = [bonded_term_tables(s) for s in states]
    out: Dict[str, List[Tuple[str, ...]]] = {}
    for kind, absent in (("bonds", None), ("angles", None), ("torsions", [])):
        keys = sorted({k for t in tables for k in t[kind]})
        out[kind] = [k for k in keys
                     if any(t[kind].get(k, absent) != tables[0][kind].get(k, absent) for t in tables[1:])]
    cmaps = [s.cmap for s in states]
    if any(c is None for c in cmaps) != all(c is None for c in cmaps):
        raise ValueError(f"{site.residue_name} {site.residue_index}: some states carry a CMAP term and others do not")
    out["cmap"] = []
    if cmaps[0] is not None:
        if any(c.atoms != cmaps[0].atoms for c in cmaps):
            raise ValueError(f"{site.residue_name} {site.residue_index}: the CMAP atoms differ between states")
        if any(c.size != cmaps[0].size or list(c.energies) != list(cmaps[0].energies) for c in cmaps[1:]):
            out["cmap"] = [cmaps[0].atoms]
    return out


#: The shipped constant-pH force field (the name of its XML file), which the shipped reference free
#: energies are calibrated for, and the label their files declare for it in their metadata.
SHIPPED_FORCE_FIELD = "amber10-constph.xml"
SHIPPED_REFERENCE_LABEL = "amber10"


def foreign_state_sources(sites: Sequence["TitrationSite"]) -> List[str]:
    """
    The XML files, other than :data:`SHIPPED_FORCE_FIELD`, that the sites' states were read from
    (their absolute paths): states the shipped reference free energies are not calibrated for.
    States with no recorded source (built by hand) are not counted.
    """
    return sorted({state.source for site in sites for state in site.protonation_states
                   if state.source is not None and state.source != SHIPPED_FORCE_FIELD})


def has_state_dependent_terms(sites: Sequence["TitrationSite"]) -> bool:
    """Whether any site switches a bonded or CMAP term, or a Lennard-Jones parameter, with its state."""
    for site in sites:
        if any(state_dependent_terms(site).values()):
            return True
        for name in site.getAtomNames():
            lj = {(a.nonbonded_params.sigma, a.nonbonded_params.epsilon)
                  for s in site.protonation_states for a in s.atoms if a.name == name}
            if len(lj) > 1:
                return True
    return False

"""
moves.py: Monte Carlo moves and the MoveSet that turns one NCMC stage into a sweep over all
titratable sites, for constant-pH molecular dynamics (CpHMD) simulations.

A move is a class that proposes a change of the protonation state for the site or the sites that it
is given. It returns a :class:`Proposal`. Each move is responsible for its own detailed balance. If
its proposal is asymmetric in a way that has to be corrected, it reports ``logQFwd`` and ``logQRev``
for the Metropolis-Hastings acceptance. Both are zero if the proposal is balanced with respect to
the degeneracy, which is always the case for SingleSiteMove. PairTransferMove has one term that is
not always zero. It comes from the selection of the macrostate and appears if a proton count has
several distinct macrostates, as in histidine. There are two moves:

    * SingleSiteMove changes the protonation state of one site.
    * PairTransferMove moves a proton between two sites and conserves the total number of protons.

The move set generates the proposals of one NCMC stage. It divides the titratable sites into groups,
so that every site is covered exactly once. Single sites become SingleSiteMove proposals.
Neighboring sites are paired with the probability ``pairProbability`` and become PairTransferMove
proposals. The titration driver then runs the proposals in the list::

    proposals = moveSet.proposeSweep(titrationData, positions=positions)
    for proposal in proposals:
        run(proposal)

Two sites are neighbors if their titrating hydrogens come within ``cutoff`` (2 A). This test uses
only the geometry and never the protonation state. The probability of forming a pair is therefore
the same in the forward and in the reverse direction, and it cancels in the acceptance. No
correction for the formation of the graph is needed. The only ``log_q`` term of a transfer is the
asymmetry in the selection of the macrostates within the pair, which is nonzero only for histidine.

The probability cancels only if the graph is the same at both ends of the switch. This is the case
only if the titrating hydrogens are held fixed during the switch (``freeze`` of the engine). Nothing
else in Protonica depends on freezing. The default engine holds no atoms fixed. The default move set
therefore forms no pairs (``pairProbability=0.0``) and never reads the positions, and a move set
that forms pairs is refused with this engine. ``SingleSiteMove`` is not affected by this, because it
reads only the protonation states of its own site.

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

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._quantities import inUnit


def _macrostate_groups(site: Any) -> Dict[Any, List[int]]:
    """
    Group the microstates of a site by their macrostate.

    This is the grouping that :class:`SingleSiteMove` uses to treat the degeneracy. Microstates with
    the same key represent the same form, such as the four syn and anti placements of the proton on
    a carboxylate. They are combined into one macrostate, so that a uniform choice among the
    macrostates gives populations that do not depend on the degeneracy. Distinct tautomers, such as
    HID and HIE, have different keys and are sampled as separate macrostates.

    The key of a state is its :attr:`~protonica.titration_data.ProtonationState.macrostate`, which
    consists of the channels of its protons and is set by
    :func:`protonica.titration.assignMacrostates`. If it is ``None``, the proton count is used as
    the key instead, and the states are grouped only by their stoichiometry. This happens for sites
    that are built directly in a unit test, for example, and for residues without pKa data.

    Parameters
    ----------
    site : TitrationSite
        The site whose protonation states are grouped.

    Returns
    -------
    dict of {hashable: list of int}
        The list of the microstate indices in each macrostate, by the key of the macrostate.
    """
    groups: Dict[Any, List[int]] = {}
    for k, s in enumerate(site.protonationStates):
        key = getattr(s, "macrostate", None)
        if key is None:
            key = int(s.protonCount or 0)
        groups.setdefault(key, []).append(k)
    return groups


def _macrostates_by_proton_count(site: Any) -> Dict[int, List[List[int]]]:
    """
    Group the macrostates of a site by proton count, as ``{protonCount: [macrostate_group, ...]}``.

    Each ``macrostate_group`` is the list of the microstate indices of one macrostate (from
    :func:`_macrostate_groups`). All microstates of a macrostate have the same proton count, because
    the key of a macrostate has one entry for each bound proton. The grouping by proton count is
    therefore well defined.

    A proton transfer uses this function to choose a target macrostate uniformly among those with
    the wanted proton count. Distinct tautomers with the same proton count, such as HID and HIE of
    histidine, are therefore separate targets.

    Parameters
    ----------
    site : TitrationSite
        The site whose macrostates are grouped.

    Returns
    -------
    dict of {int: list of (list of int)}
        The list of the macrostate groups for each proton count.
    """
    by_pc: Dict[int, List[List[int]]] = {}
    for group in _macrostate_groups(site).values():
        pc = int(site.protonationStates[group[0]].protonCount or 0)
        by_pc.setdefault(pc, []).append(group)
    return by_pc


@dataclass
class Proposal:
    """
    The change of the protonation states that a move proposes for one group of sites.

    Attributes
    ----------
    sites : list of int
        Indices of the titration sites that this proposal changes. A single-site move has one entry
        and a pair transfer has two.
    oldStates : list of int
        Index of the current protonation state of each site, in the order of ``sites``.
    newStates : list of int
        Index of the proposed protonation state of each site, in the order of ``sites``.
    logQFwd, logQRev : float
        Logarithms of the forward and the reverse proposal density. Their difference enters the
        Metropolis-Hastings acceptance. The moves in this module draw a target macrostate and then a
        microstate within it. The two values account for the number of macrostates that can be
        drawn, and they are equal if this number is the same in both directions. The number of
        microstates within a macrostate is left out on purpose (see :class:`PairTransferMove`).
    """
    sites: List[int]
    oldStates: List[int]
    newStates: List[int]
    logQFwd: float = 0.0
    logQRev: float = 0.0

    @property
    def isNull(self) -> bool:
        """
        Whether every site keeps its state, which makes the proposal null.

        Returns
        -------
        bool
            ``True`` if ``newStates`` equals ``oldStates`` for every site.
        """
        return all(old == new for old, new in zip(self.oldStates, self.newStates))


class SingleSiteMove:
    """
    Propose a new microstate for one given site.

    The move set chooses the site, and this move only proposes the change. It first chooses one of
    the macrostates of the site uniformly, including the current one. It then chooses a microstate
    within this macrostate uniformly.

    Every macrostate has the same probability P(macro) = 1/K and is not weighted by its number of
    microstates. The populations of the macrostates are therefore free of the degeneracy. They
    follow the energetics and the pKa, and not the number of microstates that represent each
    macrostate. Because the current macrostate can also be chosen, a change between two microstates
    of the same macrostate can be proposed directly. The sampling therefore stays ergodic even if
    one of the macrostates is energetically inaccessible.

    The proposal is balanced with respect to the degeneracy, so logQFwd = logQRev = 0. If the
    current microstate is drawn, the proposal is null (see :attr:`Proposal.isNull`). This is a valid
    step of the chain, and the caller does not repeat the draw.
    """

    @staticmethod
    def propose(titrationData: Any, siteIndex: int, rng: Any = None) -> Proposal:
        """
        Propose a protonation-state change for the site at ``siteIndex``.

        Parameters
        ----------
        titrationData : TitrationData
            The titratable sites. Only ``titrationSites[siteIndex]`` is read.
        siteIndex : int
            Index of the site for which a change is proposed.
        rng : random.Random, optional
            The generator for the random choice. A simulation passes its own generator
            (:attr:`CpHSimulation.random <protonica.cphsimulation.CpHSimulation.random>`). ``None``
            uses Python's module-level ``random``.

        Returns
        -------
        Proposal
            A proposal for this site (``sites == [siteIndex]``). It is null if the current
            microstate was drawn again.
        """
        rng = random if rng is None else rng
        site = titrationData.titrationSites[siteIndex]
        macro_groups = _macrostate_groups(site)

        # Choose a macrostate uniformly, including the current one, and then a microstate within it.
        chosen_macro = rng.choice(list(macro_groups))
        new_state_idx = int(rng.choice(macro_groups[chosen_macro]))

        return Proposal(
            sites=[siteIndex],
            oldStates=[int(site.currentState)],
            newStates=[new_state_idx],
        )


class PairTransferMove:
    """
    Transfer a single proton between two given sites, so that the total number of protons is
    conserved.

    The move set chooses the pair, and this move draws the donor at random. Each site is the donor
    with probability 1/2. The donor goes to a macrostate with one bound proton fewer, and the
    acceptor goes to one with one proton more. Within each target macrostate, a microstate is chosen
    uniformly. The move samples the exchange in zwitterions and salt bridges without changing the
    net charge of the system.

    Detailed balance holds for two reasons:

    * The same move can propose the reverse transfer, from the acceptor back to the donor, because
      the donor is drawn at random. The factor 1/2 for the direction is the same both ways and
      cancels in the acceptance. If the transfer is not possible in the drawn direction, because the
      donor has no proton to give or the acceptor cannot take one, the move returns a null proposal.
      It does not try the other direction instead, because this would break the symmetry.
    * The degeneracy within a macrostate is left uncorrected, and the choice between distinct
      macrostates is corrected. The target macrostate is chosen uniformly among the macrostates of
      the site with the wanted proton count, and then a microstate is chosen uniformly within it.
      The asymmetric factor 1/g within the macrostate is not corrected, and this is what removes the
      degeneracy of the representation (the four syn and anti placements on a carboxylate). The
      macrostates are therefore weighted by their energy and their pKa, and not by their number of
      microstates.

      A proton count can have more than one distinct macrostate. In histidine these are HID and HIE,
      which have different pKa values. The choice between them is a real asymmetry of the selection,
      and it is reported in ``log_q``. ``logQFwd`` contains the numbers of macrostates of the donor
      and the acceptor at the target proton counts, and ``logQRev`` contains those at the source
      proton counts. Every bundled residue except histidine has one macrostate per proton count. All
      these numbers are then 1 and ``log_q = 0``, as for SingleSiteMove.
    """

    @staticmethod
    def propose(titrationData: Any, pair: Tuple[int, int], rng: Any = None) -> Proposal:
        """
        Propose the transfer of a single proton between the two sites of ``pair``.

        Parameters
        ----------
        titrationData : TitrationData
            The titratable sites.
        pair : tuple of (int, int)
            The indices of the two sites. Which of them is the donor is drawn at random.
        rng : random.Random, optional
            The generator for the random choices, as for :meth:`SingleSiteMove.propose`.

        Returns
        -------
        Proposal
            A proposal for both sites that conserves the total number of protons. The donor loses
            one and the acceptor gains one. The proposal is null if the transfer is not possible in
            the drawn direction.
        """
        rng = random if rng is None else rng
        site_a, site_b = pair

        # The donor is drawn at random, so that the same move can propose the reverse transfer. The
        # factor 1/2 cancels in log_q.
        if rng.random() < 0.5:
            donor_index, acceptor_index = site_a, site_b
        else:
            donor_index, acceptor_index = site_b, site_a

        donor = titrationData.titrationSites[donor_index]
        acceptor = titrationData.titrationSites[acceptor_index]
        donor_macros = _macrostates_by_proton_count(donor)
        acceptor_macros = _macrostates_by_proton_count(acceptor)

        c_donor = int(donor.protonationStates[donor.currentState].protonCount or 0)
        c_acceptor = int(acceptor.protonationStates[acceptor.currentState].protonCount or 0)
        want_donor, want_acceptor = c_donor - 1, c_acceptor + 1

        # If the transfer is not possible in the drawn direction, the proposal is null. Trying the
        # other direction instead would break the symmetry of the factor 1/2.
        if want_donor not in donor_macros or want_acceptor not in acceptor_macros:
            return Proposal(
                sites=[donor_index, acceptor_index],
                oldStates=[donor.currentState, acceptor.currentState],
                newStates=[donor.currentState, acceptor.currentState],
            )

        # Choose a target macrostate uniformly among those with the wanted proton count, and then a
        # microstate uniformly within it (as SingleSiteMove does). The factor 1/g within the
        # macrostate is left uncorrected, which removes the degeneracy of the representation. The
        # number of distinct macrostates can differ between the target and the source proton count.
        # This is a real asymmetry of the selection, and it is reported in log_q. If a residue has
        # one macrostate per proton count, every number is 1 and log_q = 0. This is the case for all
        # bundled residues except histidine, which has two tautomers with one proton.
        donor_targets = donor_macros[want_donor]
        acceptor_targets = acceptor_macros[want_acceptor]
        donor_group = rng.choice(donor_targets)
        acceptor_group = rng.choice(acceptor_targets)
        n_donor_src = len(donor_macros[c_donor])              # macrostates for the reverse move
        n_acceptor_src = len(acceptor_macros[c_acceptor])     # macrostates for the reverse move
        return Proposal(
            sites=[donor_index, acceptor_index],
            oldStates=[donor.currentState, acceptor.currentState],
            newStates=[
                int(rng.choice(donor_group)),
                int(rng.choice(acceptor_group)),
            ],
            logQFwd=-(math.log(len(donor_targets)) + math.log(len(acceptor_targets))),
            logQRev=-(math.log(n_donor_src) + math.log(n_acceptor_src)),
        )


# ---------------------------------------------------------------------------
# Geometry functions for the pairing of neighbors in the MoveSet
# ---------------------------------------------------------------------------

def _titrating_hydrogen_indices(site: Any) -> List[int]:
    """
    Return the topology indices of the titratable hydrogens of a site.

    These are the hydrogens that :meth:`TitrationSite.getTitratableHydrogens` returns. Their charge
    changes between zero (a dummy) and a nonzero value when the residue is protonated or
    deprotonated. In the dummy-proton model, each of them is present as a particle in every state.
    Its index, and therefore its position, is a fixed property of the structure and does not depend
    on the current protonation state. For this reason, the pairing of the MoveSet by distances is
    compatible with detailed balance.

    Parameters
    ----------
    site : TitrationSite
        The site.

    Returns
    -------
    list of int
        The topology indices of these hydrogens. The list is empty if the site has no states or if
        its atoms do not belong to a topology yet, so that their indices are still ``None``.
    """
    if not site.protonationStates:
        return []
    names = set(site.getTitratableHydrogens())
    return [
        atom.index
        for atom in site.protonationStates[0].atoms
        if atom.name in names and atom.index is not None
    ]


def _min_titrating_hydrogen_distance(
    indices_a: List[int], indices_b: List[int], positions: np.ndarray
) -> float:
    """
    Return the smallest distance between a titrating hydrogen of site A and one of site B.

    Parameters
    ----------
    indices_a, indices_b : list of int
        Topology indices of the titrating hydrogens of the two sites.
    positions : numpy.ndarray
        ``(n_atoms, 3)`` array of atom positions in nanometers.

    Returns
    -------
    float
        The smallest distance between two of these hydrogens in nanometers, or ``inf`` if one of the
        sites has no titrating hydrogens.
    """
    if not indices_a or not indices_b:
        return float("inf")
    pa = positions[indices_a]
    pb = positions[indices_b]
    diff = pa[:, None, :] - pb[None, :, :]
    return float(np.sqrt((diff * diff).sum(axis=-1)).min())


class MoveSet:
    """
    Generate the proposals of one NCMC stage, which is a sweep over all titratable sites.

    The sweep covers every site exactly once, in random order. Single sites are given to
    :class:`SingleSiteMove`. Neighboring sites can be paired, and a pair is given to
    :class:`PairTransferMove`.

    The setting ``pairProbability`` determines which moves the sweep contains. A move set is passed
    to ``CpHSimulation(..., moveSet=...)`` or to ``TitrationManager``.

    * With ``pairProbability = 0`` (the default), every site gets a SingleSiteMove, and no geometry
      is needed.
    * With ``pairProbability > 0``, a site that has a titrating neighbor is titrated together with
      one of its neighbors with this probability, as a PairTransferMove. The other sites get a
      SingleSiteMove. This needs the atom ``positions``, and an engine that holds the titrating
      residues fixed during a switch (``NCMCEngine(freeze="titratable")``).

    Two sites are neighbors if the smallest distance between their titrating hydrogens is within
    ``cutoff`` (default 0.2 nm = 2 A). This is close enough for a hydrogen bond, and only then can a
    transfer be accepted. To form the pairs, the sites are visited in random order. If a site is
    still unpaired and has available neighbors, it is paired with one of them with probability
    ``pairProbability``. The neighbor is chosen uniformly, and both sites are then no longer
    available. At the end, every site is in exactly one group.

    The pairing preserves detailed balance, because it uses only the frozen geometry and the fixed
    set of titrating hydrogens. It never uses the protonation state. The probability of forming a
    given pair is therefore the same in the forward and in the reverse direction, and it cancels in
    the acceptance. No correction for the formation of the graph (Swendsen-Wang) is needed in the
    log_q of PairTransferMove. This is valid only if a switch holds at least the residues of the
    sites fixed (``freeze`` of the engine is ``"titratable"`` or ``"solute"``). With
    ``freeze=None``, the default, these residues move, and a simulation refuses a move set that
    forms pairs.

    Parameters
    ----------
    pairProbability : float, default=0.0
        Probability, in ``[0, 1]``, that a site with an available titrating neighbor is titrated
        together with it as a pair. Amber attempts its moves of two sites with 0.25. With zero there
        are only single-site moves.
    cutoff : openmm.unit.Quantity or float, default=0.2 nm
        The largest distance between the closest titrating hydrogens of two neighbors (0.2 nm = 2
        Angstrom). It is used only if ``pairProbability`` is above zero. A number without a unit is
        in nm.

    Attributes
    ----------
    pairProbability : float
        The value that was given.
    cutoff : float
        The neighbor cutoff as a number in nm.
    """

    def __init__(self, pairProbability: float = 0.0, cutoff: Any = 0.2):
        if not 0.0 <= pairProbability <= 1.0:
            raise ValueError("pairProbability must be in [0, 1].")
        cutoff = inUnit(cutoff, "nanometer", "cutoff")
        if cutoff < 0.0:
            raise ValueError("cutoff must not be negative.")
        self.pairProbability = pairProbability
        self.cutoff = cutoff

    def proposeSweep(self, titrationData: Any, positions: Optional[np.ndarray] = None,
                     rng: Any = None) -> List[Proposal]:
        """
        Build the proposals of one NCMC stage, which cover every site exactly once in random order.

        Parameters
        ----------
        titrationData : TitrationData
            The titratable sites of the sweep.
        positions : numpy.ndarray, optional
            ``(n_atoms, 3)`` atom positions in nanometers. They are required if ``pairProbability >
            0``, to find the neighbors. With single-site moves only, they are ignored.
        rng : random.Random, optional
            The generator for every random choice of the sweep. These are the grouping, the order
            and the proposal of each group. A simulation passes its own generator
            (:attr:`CpHSimulation.random <protonica.cphsimulation.CpHSimulation.random>`), which is
            determined by its ``seed``. ``None`` uses Python's module-level ``random``.

        Returns
        -------
        list of Proposal
            One proposal per group, in random order. A single site has a SingleSiteMove proposal,
            and a pair has a PairTransferMove proposal.
        """
        rng = random if rng is None else rng
        partition = self._partition(titrationData, positions, rng)
        rng.shuffle(partition)

        proposals: List[Proposal] = []
        for group in partition:
            if len(group) == 1:
                proposals.append(SingleSiteMove.propose(titrationData, group[0], rng))
            else:
                proposals.append(PairTransferMove.propose(titrationData, (group[0], group[1]), rng))
        return proposals

    def _partition(self, titrationData: Any, positions: Optional[np.ndarray],
                   rng: Any = None) -> List[Tuple[int, ...]]:
        """
        Divide the sites into the groups of this stage.

        A group is a single site or, if ``pairProbability > 0``, a pair of neighbors. Every site is
        in exactly one group. The grouping uses only the geometry and never the protonation state.
        The pair probability therefore cancels in the acceptance, as described in the docstring of
        the class.

        Parameters
        ----------
        titrationData : TitrationData
            The titratable sites.
        positions : numpy.ndarray or None
            ``(n_atoms, 3)`` atom positions in nanometers. They are required if ``pairProbability >
            0`` and are not used otherwise.
        rng : random.Random, optional
            The generator for the pairing, as for :meth:`proposeSweep`.

        Returns
        -------
        list of tuple of int
            Groups of site indices of size 1 (a single site) or 2 (a pair), which cover every site
            once.

        Raises
        ------
        ValueError
            If ``pairProbability > 0`` but ``positions`` is ``None``.
        """
        rng = random if rng is None else rng
        n_sites = len(titrationData.titrationSites)

        # With single-site moves only, there is no pairing and no geometry is needed.
        if self.pairProbability == 0.0:
            return [(i,) for i in range(n_sites)]

        if positions is None:
            raise ValueError(
                "Pair transfers (pairProbability > 0) need the atom positions. Pass positions to proposeSweep, "
                "as TitrationManager does with those of the OpenMM context."
            )
        adjacency = self._neighbor_graph(titrationData, np.asarray(positions))

        order = list(range(n_sites))
        rng.shuffle(order)
        available = set(order)
        groups: List[Tuple[int, ...]] = []
        for site in order:
            if site not in available:
                continue  # already the partner of an earlier site
            available.discard(site)
            candidates = [nb for nb in adjacency[site] if nb in available]
            # The random number for the pairing is drawn only if a neighbor is available. For
            # example, a 25 % chance that a site titrates together with a neighbor applies to a site
            # that has one.
            if candidates and rng.random() < self.pairProbability:
                partner = rng.choice(candidates)
                available.discard(partner)
                groups.append((site, partner))
            else:
                groups.append((site,))
        return groups

    def _neighbor_graph(self, titrationData: Any, positions: np.ndarray) -> Dict[int, List[int]]:
        """
        Return the symmetric neighbor graph of the sites.

        Two sites are neighbors if the smallest distance between their titrating hydrogens is within
        ``cutoff``.

        Parameters
        ----------
        titrationData : TitrationData
            The titratable sites.
        positions : numpy.ndarray
            ``(n_atoms, 3)`` atom positions in nanometers.

        Returns
        -------
        dict of {int: list of int}
            For each site index, the list of the indices of its neighbors.
        """
        sites = titrationData.titrationSites
        h_indices = [_titrating_hydrogen_indices(s) for s in sites]
        adjacency: Dict[int, List[int]] = {i: [] for i in range(len(sites))}
        for i in range(len(sites)):
            if not h_indices[i]:
                continue
            for j in range(i + 1, len(sites)):
                if not h_indices[j]:
                    continue
                if _min_titrating_hydrogen_distance(h_indices[i], h_indices[j], positions) <= self.cutoff:
                    adjacency[i].append(j)
                    adjacency[j].append(i)
        return adjacency

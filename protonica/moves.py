"""
moves.py: Monte Carlo moves and the MoveSet that turns one NCMC stage into a sweep
over all titratable sites, for constant-pH molecular dynamics (CpHMD) simulations.

Each MOVE is a self-contained class that proposes a protonation-state change for the
site(s) it is handed and returns a :class:`Proposal`. A move owns its own detailed
balance: when its proposal is inherently asymmetric it reports ``logQFwd`` / ``logQRev``
for the Metropolis-Hastings acceptance (zero whenever the proposal is degeneracy-balanced --
always for SingleSiteMove, and for PairTransferMove except the macrostate-selection term that
appears when a proton count hosts several distinct macrostates, i.e. histidine). The move base
is two moves:

    * SingleSiteMove   -- change one site's protonation state.
    * PairTransferMove -- move a proton between two sites (conserves total protons).

The MOVE SET generates one NCMC stage's worth of proposals. It partitions the titratable
sites so every site is covered exactly once -- lone sites become SingleSiteMove proposals,
and spatially adjacent sites are paired (with probability ``pairProbability``) into
PairTransferMove proposals -- and returns the list the titration driver consumes::

    proposals = moveSet.proposeSweep(titrationData, positions=positions)
    for proposal in proposals:
        run(proposal)

Two sites are neighbors when their titrating hydrogens come within ``cutoff`` (2 A).
That neighbor test reads only the geometry, never the protonation state, so the probability of
forming a pair is identical forward and reverse and cancels in the acceptance, and pairing needs
no graph-formation correction (a transfer's only ``log_q`` term is the macrostate-selection
asymmetry within the chosen pair, nonzero only for histidine).

That cancellation assumes the graph is the same at both ends of the switch, which holds because
the titrating hydrogens are held fixed while it runs (``CpHSimulation``'s ``freeze``). It is the
one thing in Protonica that depends on freezing, and it is why ``freeze=None`` is accepted only
for a move set that cannot pair -- ``pairProbability=0.0``, whose partition never reads the
positions at all. ``SingleSiteMove`` is unaffected either way: it reads only the site's own
protonation states.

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


def _proton_count_groups(site: Any) -> Dict[int, List[int]]:
    """
    Group a site's microstate indices by proton count.

    This is the STOICHIOMETRY grouping: it answers "which microstates have N bound
    protons", used by :class:`PairTransferMove` to find the donor's ``c-1`` and the
    acceptor's ``c+1`` target macrostates. It is deliberately NOT the degeneracy key --
    a residue can have several distinct macrostates at one proton count (histidine's HID
    and HIE are both singly protonated); those are separated by :func:`_macrostate_groups`.

    Parameters
    ----------
    site : TitrationSite
        The site whose protonation states to group.

    Returns
    -------
    dict of {int: list of int}
        Maps each proton count to the list of microstate indices with that count.
    """
    groups: Dict[int, List[int]] = {}
    for k, s in enumerate(site.protonationStates):
        groups.setdefault(int(s.protonCount or 0), []).append(k)
    return groups


def _macrostate_groups(site: Any) -> Dict[Any, List[int]]:
    """
    Group a site's microstate indices by macrostate identity.

    This is the DEGENERACY grouping used by :class:`SingleSiteMove`: microstates that
    share a macrostate key are representationally degenerate (a carboxylate's four
    syn/anti placements) and collapse to one macrostate, so that a uniform choice over
    macrostates keeps their populations degeneracy-free; distinct tautomers (HID vs HIE)
    carry distinct keys and are sampled as separate macrostates.

    The key is each state's :attr:`~protonica.titration_data.ProtonationState.macrostate`
    (its channel signature, set by :func:`protonica.titration.assignMacrostates`). When that is
    ``None`` -- e.g. sites built directly in a unit test, or residues without pKa data --
    the state falls back to its proton count, recovering the plain stoichiometry grouping.

    Parameters
    ----------
    site : TitrationSite
        The site whose protonation states to group.

    Returns
    -------
    dict of {hashable: list of int}
        Maps each macrostate key to the list of microstate indices in that macrostate.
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
    Group a site's MACROSTATES by proton count: ``{protonCount: [macrostate_group, ...]}``.

    Each ``macrostate_group`` is the microstate-index list of one macrostate (from
    :func:`_macrostate_groups`); the microstates of a macrostate all share its proton count (its
    channel signature carries one entry per bound proton), so the bucketing is well defined. A
    proton transfer uses this to choose a target MACROSTATE uniformly among those at the wanted
    proton count, so distinct tautomers at one proton count (histidine HID vs HIE) are separate
    targets -- NOT lumped together the way :func:`_proton_count_groups` would lump them.

    Parameters
    ----------
    site : TitrationSite
        The site whose macrostates to bucket by proton count.

    Returns
    -------
    dict of {int: list of (list of int)}
        Each proton count mapped to the list of that count's macrostate groups.
    """
    by_pc: Dict[int, List[List[int]]] = {}
    for group in _macrostate_groups(site).values():
        pc = int(site.protonationStates[group[0]].protonCount or 0)
        by_pc.setdefault(pc, []).append(group)
    return by_pc


@dataclass
class Proposal:
    """
    One group's proposed protonation-state change, produced by a move.

    Attributes
    ----------
    sites : list of int
        Indices of the titration sites this proposal changes -- one entry for a
        single-site move, two for a pair transfer.
    oldStates : list of int
        Current protonation-state index of each site, in ``sites`` order.
    newStates : list of int
        Proposed protonation-state index of each site, in ``sites`` order.
    logQFwd, logQRev : float
        Log forward/reverse proposal densities; their difference enters the
        Metropolis-Hastings acceptance. Both zero for SingleSiteMove and
        PairTransferMove (their asymmetric proposals are degeneracy-balanced).
    """
    sites: List[int]
    oldStates: List[int]
    newStates: List[int]
    logQFwd: float = 0.0
    logQRev: float = 0.0

    @property
    def isNull(self) -> bool:
        """
        Whether every site stays in place (a no-op "stay").

        Returns
        -------
        bool
            ``True`` if ``newStates`` equals ``oldStates`` for every site.
        """
        return all(old == new for old, new in zip(self.oldStates, self.newStates))


class SingleSiteMove:
    """
    Propose a new microstate for a single, GIVEN site.

    The move set decides which site to act on; this move just proposes the change:
    choose a macrostate UNIFORMLY over the site's macrostates (including the current
    one), then a microstate within it uniformly.

    Uniform macrostate weighting -- P(macro) = 1/K, not weighted by microstate count --
    keeps the macrostate populations degeneracy-free (they follow the energetics/pKa,
    not the number of microstates used to represent each macrostate). Allowing the
    current macrostate makes same-macrostate (tautomer) changes proposable directly, so
    sampling stays ergodic even when one macrostate is energetically inaccessible. The
    proposal is degeneracy-balanced, so logQFwd = logQRev = 0. Landing on the
    current microstate is a valid null "stay" (see :attr:`Proposal.isNull`); the caller
    counts it as a step rather than retrying it.
    """

    @staticmethod
    def propose(titrationData: Any, siteIndex: int, rng: Any = None) -> Proposal:
        """
        Propose a protonation-state change for the site at ``siteIndex``.

        Parameters
        ----------
        titrationData : TitrationData
            The titratable sites; only ``titrationSites[siteIndex]`` is read.
        siteIndex : int
            Index of the site to propose a change for.
        rng : random.Random, optional
            The generator the choice is drawn from; a simulation passes its own
            (:attr:`CpHSimulation.random <protonica.cphsimulation.CpHSimulation.random>`).
            ``None`` draws from Python's module-level ``random``.

        Returns
        -------
        Proposal
            A single-site proposal (``sites == [siteIndex]``); a null "stay" when the
            uniform choice lands back on the current microstate.
        """
        rng = random if rng is None else rng
        site = titrationData.titrationSites[siteIndex]
        macro_groups = _macrostate_groups(site)

        # Choose a macrostate UNIFORMLY (incl. current), then a microstate within it.
        chosen_macro = rng.choice(list(macro_groups))
        new_state_idx = int(rng.choice(macro_groups[chosen_macro]))

        return Proposal(
            sites=[siteIndex],
            oldStates=[int(site.currentState)],
            newStates=[new_state_idx],
        )


class PairTransferMove:
    """
    Transfer a single proton between two given sites, conserving total protons.

    The move set hands this move a pair; the move picks a donor DIRECTION at random
    (each site donates with probability 1/2), moves the donor to a macrostate with one
    fewer bound proton and the acceptor to one with one more, and picks a microstate
    uniformly within each target macrostate. It explores zwitterion / salt-bridge
    exchange without changing the system's net charge.

    Detailed balance
    ----------------
    * **Self-reversibility.** Randomizing the donor direction makes the reverse transfer
      (acceptor -> donor) proposable by the same move; the 1/2 direction factor is
      symmetric and cancels in the acceptance. If the chosen direction cannot transfer
      (donor has no proton to give, or acceptor cannot take one) the move returns a null
      "stay" -- it does NOT flip to the other direction, which would break that symmetry.
    * **Degeneracy vs. distinct macrostates.** The target macrostate is chosen UNIFORMLY among
      the site's macrostates at the wanted proton count, then a microstate uniformly within it.
      Leaving the within-macrostate 1/g asymmetry UNCORRECTED is what divides out the
      representational degeneracy (a carboxylate's four syn/anti placements), so the exchanged
      macrostates come out weighted by energy/pKa, not by microstate count. When a proton count
      hosts more than one DISTINCT macrostate (histidine's HID and HIE, with different pKa),
      choosing among them is a genuine selection asymmetry that IS reported in ``log_q``:
      ``logQFwd`` / ``logQRev`` carry the number of donor / acceptor macrostates at the target
      vs source proton count. For a residue with one macrostate per proton count -- every shipped
      residue except histidine -- those counts are all 1 and ``log_q = 0``, as for SingleSiteMove.
    """

    @staticmethod
    def propose(titrationData: Any, pair: Tuple[int, int], rng: Any = None) -> Proposal:
        """
        Propose a single-proton transfer across ``pair``.

        Parameters
        ----------
        titrationData : TitrationData
            The titratable sites.
        pair : tuple of (int, int)
            The two site indices to attempt a transfer between; the donor direction is
            chosen randomly.
        rng : random.Random, optional
            The generator the choices are drawn from, as for :meth:`SingleSiteMove.propose`.

        Returns
        -------
        Proposal
            A two-site proposal conserving total protons (donor loses one, acceptor gains
            one); a null "stay" when the chosen donor direction cannot transfer.
        """
        rng = random if rng is None else rng
        site_a, site_b = pair

        # Randomize the donor direction (self-reversibility); the 1/2 cancels in log_q.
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

        # If the chosen direction cannot transfer, stay put (a null). Flipping to the
        # other direction here would break the 1/2 donor-direction symmetry.
        if want_donor not in donor_macros or want_acceptor not in acceptor_macros:
            return Proposal(
                sites=[donor_index, acceptor_index],
                oldStates=[donor.currentState, acceptor.currentState],
                newStates=[donor.currentState, acceptor.currentState],
            )

        # Choose a target MACROSTATE uniformly among those at the wanted proton count, then a
        # microstate uniformly within it (as SingleSiteMove does). Leaving the within-macrostate 1/g
        # uncorrected divides out the representational degeneracy; the number of DISTINCT macrostates
        # at the target vs source proton count is a genuine selection asymmetry reported in log_q. For
        # a residue with one macrostate per proton count (all shipped residues except histidine's two
        # pc-1 tautomers) every count is 1, so log_q = 0.
        donor_targets = donor_macros[want_donor]
        acceptor_targets = acceptor_macros[want_acceptor]
        donor_group = rng.choice(donor_targets)
        acceptor_group = rng.choice(acceptor_targets)
        n_donor_src = len(donor_macros[c_donor])              # macrostates the donor returns to (reverse)
        n_acceptor_src = len(acceptor_macros[c_acceptor])     # macrostates the acceptor returns to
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
# Geometry helpers for the MoveSet's neighbor-based pairing
# ---------------------------------------------------------------------------

def _titrating_hydrogen_indices(site: Any) -> List[int]:
    """
    Topology atom indices of a site's titratable (toggling) hydrogens.

    These are the atoms :meth:`TitrationSite.getTitratableHydrogens` flags -- protons
    whose charge switches between zero (dummy) and non-zero as the residue (de)protonates.
    In the dummy-proton model every such hydrogen is present as a particle in every state,
    so its index (and thus its position) is a fixed structural property, independent of the
    current protonation state. This is what keeps the MoveSet's distance-based pairing
    detailed-balance safe.

    Parameters
    ----------
    site : TitrationSite
        The site to inspect.

    Returns
    -------
    list of int
        Topology indices of the toggling hydrogens; empty if the site has no states or its
        atoms have not been bound to a topology yet (indices still ``None``).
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
    Minimum distance between any titrating hydrogen of site A and any of site B.

    Parameters
    ----------
    indices_a, indices_b : list of int
        Topology indices of the two sites' titrating hydrogens.
    positions : numpy.ndarray
        ``(n_atoms, 3)`` array of atom positions in nanometers.

    Returns
    -------
    float
        Smallest pairwise hydrogen--hydrogen distance in nanometers, or ``inf`` if either
        site has no titrating hydrogens.
    """
    if not indices_a or not indices_b:
        return float("inf")
    pa = positions[indices_a]
    pb = positions[indices_b]
    diff = pa[:, None, :] - pb[None, :, :]
    return float(np.sqrt((diff * diff).sum(axis=-1)).min())


class MoveSet:
    """
    Generate one NCMC stage's proposals: a sweep that covers every titratable site exactly
    once, in random order. Lone sites are handed to :class:`SingleSiteMove`; spatially
    adjacent sites are paired and handed to :class:`PairTransferMove`.

    The move base and its probability are the knobs, set here and reachable from
    ``CpHSimulation(..., moveSet=...)`` / ``TitrationManager``:

    * ``pairProbability = 0`` -- single-site base: every site gets a SingleSiteMove
      (no geometry needed).
    * ``pairProbability > 0`` -- two-move base: each site that has a titrating neighbor
      co-titrates with one, as a PairTransferMove, with this probability; the rest get a
      SingleSiteMove. Needs atom ``positions``.

    Neighbor pairing
    ----------------
    Two sites are neighbors when the minimum distance between any of their titrating
    hydrogens is within ``cutoff`` (default 0.2 nm = 2 A) -- close enough to hydrogen-
    bond, the only regime where a transfer can be accepted. Pairing is a shuffled greedy
    walk: each still-unpaired site with an available neighbor pairs with one (chosen
    uniformly) with probability ``pairProbability``; both then leave the pool. Every site
    ends up in exactly one group.

    Detailed balance
    ----------------
    The pairing reads only the (frozen) geometry and the fixed set of titrating hydrogens
    -- never the protonation state -- so the probability of forming any given pair is the
    same forward and reverse and cancels in the acceptance. No graph-formation
    (Swendsen-Wang) correction is needed, and PairTransferMove keeps log_q = 0. This holds
    because the solute is frozen during the NCMC stage (only solvent relaxes); letting it
    move mid-switch, or making the pairing state-dependent, would break the symmetry.

    Parameters
    ----------
    pairProbability : float, default=0.25
        Probability, in ``[0, 1]``, that a site with an available titrating neighbor
        co-titrates as a pair (the move-probability knob for the two-move base). Zero gives
        the single-site base.
    cutoff : openmm.unit.Quantity or float, default=0.2 nm
        Neighbor cutoff on the minimum titrating-hydrogen--hydrogen distance (0.2 nm =
        2 Angstrom). A bare number is in nm.

    Attributes
    ----------
    pairProbability : float
        As given.
    cutoff : float
        The neighbor cutoff as a plain number, in nm.
    """

    def __init__(self, pairProbability: float = 0.25, cutoff: Any = 0.2):
        if not 0.0 <= pairProbability <= 1.0:
            raise ValueError("pairProbability must be in [0, 1].")
        cutoff = inUnit(cutoff, "nanometer", "cutoff")
        if cutoff < 0.0:
            raise ValueError("cutoff must be non-negative.")
        self.pairProbability = pairProbability
        self.cutoff = cutoff

    def proposeSweep(self, titrationData: Any, positions: Optional[np.ndarray] = None,
                     rng: Any = None) -> List[Proposal]:
        """
        Build one NCMC stage's proposals, covering every site exactly once in random order.

        Parameters
        ----------
        titrationData : TitrationData
            The titratable sites to sweep.
        positions : numpy.ndarray, optional
            ``(n_atoms, 3)`` atom positions in nanometers. Required when
            ``pairProbability > 0`` (to find neighbors); ignored for the single-site base.
        rng : random.Random, optional
            The generator every choice of the sweep is drawn from: the grouping, the order and
            each group's proposal. A simulation passes its own
            (:attr:`CpHSimulation.random <protonica.cphsimulation.CpHSimulation.random>`), which
            is what its ``seed`` fixes. ``None`` draws from Python's module-level ``random``.

        Returns
        -------
        list of Proposal
            One proposal per group -- a SingleSiteMove proposal for each lone site, a
            PairTransferMove proposal for each pair -- in random order.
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
        Group the sites for this stage: singletons, plus neighbor pairs when
        ``pairProbability > 0``. Every site appears in exactly one group.

        The grouping reads only geometry (never the protonation state), which is what makes
        the pair probability cancel in the acceptance -- see the class docstring.

        Parameters
        ----------
        titrationData : TitrationData
            The titratable sites to partition.
        positions : numpy.ndarray or None
            ``(n_atoms, 3)`` atom positions in nanometers; required when
            ``pairProbability > 0`` and unused otherwise.
        rng : random.Random, optional
            The generator the pairing is drawn from, as for :meth:`proposeSweep`.

        Returns
        -------
        list of tuple of int
            Site-index groups of size 1 (single-site) or 2 (pair), covering every site once.

        Raises
        ------
        ValueError
            If ``pairProbability > 0`` but ``positions`` is ``None``.
        """
        rng = random if rng is None else rng
        n_sites = len(titrationData.titrationSites)

        # Single-site base: no pairing, no geometry needed.
        if self.pairProbability == 0.0:
            return [(i,) for i in range(n_sites)]

        if positions is None:
            raise ValueError(
                "Pair transfers need atom positions (pairProbability > 0); call "
                "proposeSweep with positions (TitrationManager supplies them from the "
                "OpenMM context)."
            )
        adjacency = self._neighbor_graph(titrationData, np.asarray(positions))

        order = list(range(n_sites))
        rng.shuffle(order)
        available = set(order)
        groups: List[Tuple[int, ...]] = []
        for site in order:
            if site not in available:
                continue  # already claimed as an earlier site's transfer partner
            available.discard(site)
            candidates = [nb for nb in adjacency[site] if nb in available]
            # Draw the pairing coin only when a neighbor is actually available: "a 25%
            # chance a multisite titration occurs WITH A NEIGHBOR" presupposes one exists.
            if candidates and rng.random() < self.pairProbability:
                partner = rng.choice(candidates)
                available.discard(partner)
                groups.append((site, partner))
            else:
                groups.append((site,))
        return groups

    def _neighbor_graph(self, titrationData: Any, positions: np.ndarray) -> Dict[int, List[int]]:
        """
        Symmetric neighbor graph: sites i and j are adjacent when the minimum distance
        between any of their titrating hydrogens is within ``cutoff``.

        Parameters
        ----------
        titrationData : TitrationData
            The titratable sites.
        positions : numpy.ndarray
            ``(n_atoms, 3)`` atom positions in nanometers.

        Returns
        -------
        dict of {int: list of int}
            Adjacency list: site index -> indices of sites within ``cutoff``.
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

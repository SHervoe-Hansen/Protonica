"""
moves.py: Provides Monte Carlo proposal moves and the Scheduler that turns one NCMC
stage into a sweep over all titratable sites, for constant-pH molecular dynamics
(CpHMD) simulations.

The current move base is deliberately minimal -- a single move type, SingleSiteMove --
and the Scheduler visits every site exactly once per stage (all-singletons random scan),
producing the full protonation-state vector the IO layer records. Grouping coupled sites
into joint (pair/cluster) moves is a planned generalization; the earlier graph/cluster
moves live in git history and will be reintroduced with the frozen-geometry detailed-
balance treatment when needed.

This software is part of the Protonica project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi

Institution: Osaka University
Funding: [Include funding source here]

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

import random
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class Proposal:
    """
    One group's proposed protonation-state change, produced by a move.

    Attributes
    ----------
    sites : list of int
        Indices of the titration sites this proposal changes -- one entry for a
        single-site move, several for a future joint/cluster move.
    old_states : list of int
        Current protonation-state index of each site, in ``sites`` order.
    new_states : list of int
        Proposed protonation-state index of each site, in ``sites`` order.
    log_q_fwd, log_q_rev : float
        Log forward/reverse proposal densities; their difference enters the
        Metropolis-Hastings acceptance. Both zero for the balanced SingleSiteMove.
    """
    sites: List[int]
    old_states: List[int]
    new_states: List[int]
    log_q_fwd: float = 0.0
    log_q_rev: float = 0.0

    @property
    def is_null(self) -> bool:
        """
        Whether every site stays in place (a no-op "stay").

        Returns
        -------
        bool
            ``True`` if ``new_states`` equals ``old_states`` for every site.
        """
        return all(old == new for old, new in zip(self.old_states, self.new_states))


class SingleSiteMove:
    """
    Propose a new microstate for a single, GIVEN site.

    The scheduler decides which site to act on; this move just proposes the change:
    choose a macrostate UNIFORMLY over the site's macrostates (including the current
    one), then a microstate within it uniformly.

    Uniform macrostate weighting -- P(macro) = 1/K, not weighted by microstate count --
    keeps the macrostate populations degeneracy-free (they follow the energetics/pKa,
    not the number of microstates used to represent each macrostate). Allowing the
    current macrostate makes same-macrostate (tautomer) changes proposable directly, so
    sampling stays ergodic even when one macrostate is energetically inaccessible. The
    proposal is degeneracy-balanced, so log_q_fwd = log_q_rev = 0. Landing on the
    current microstate is a valid null "stay" (see :attr:`Proposal.is_null`); the caller
    counts it as a step rather than retrying it.
    """

    @staticmethod
    def propose(titration_data: Any, site_index: int) -> Proposal:
        """
        Propose a protonation-state change for the site at ``site_index``.

        Parameters
        ----------
        titration_data : TitrationData
            The titratable sites; only ``titration_sites[site_index]`` is read.
        site_index : int
            Index of the site to propose a change for.

        Returns
        -------
        Proposal
            A single-site proposal (``sites == [site_index]``); a null "stay" when the
            uniform choice lands back on the current microstate.
        """
        site = titration_data.titration_sites[site_index]
        states = site.protonation_states

        # Group microstate indices by macrostate (number of bound protons).
        macro_groups: Dict[int, List[int]] = {}
        for i, s in enumerate(states):
            macro_groups.setdefault(int(s.proton_count or 0), []).append(i)

        # Choose a macrostate UNIFORMLY (incl. current), then a microstate within it.
        chosen_macro = random.choice(list(macro_groups))
        new_state_idx = int(random.choice(macro_groups[chosen_macro]))

        return Proposal(
            sites=[site_index],
            old_states=[int(site.current_state)],
            new_states=[new_state_idx],
        )


class Scheduler:
    """
    Build one NCMC stage's sweep: a partition of the titratable sites into groups, each
    turned into a :class:`Proposal`, covering every site exactly once in random order.
    Titration then runs ``for proposal in proposals: ...``.

    v1: every site is its own group (all-singletons), proposed by SingleSiteMove, and
    the sites are visited in a fresh random order each sweep -- so every site attempts a
    change once per stage, yielding the full protonation-state vector the IO layer
    records. Grouping coupled sites into joint (pair/cluster) moves is a later
    generalization; ``positions`` is accepted now so a geometry-based partition can slot
    in without changing callers.
    """

    @staticmethod
    def propose_sweep(titration_data: Any, positions: Any = None) -> List[Proposal]:
        """
        Return one proposal per titration site, covering every site exactly once, in a
        fresh random order.

        Parameters
        ----------
        titration_data : TitrationData
            The titratable sites to sweep.
        positions : optional
            Accepted for forward compatibility with geometry-based partitioning; unused
            by the v1 all-singletons strategy.

        Returns
        -------
        list of Proposal
            One single-site proposal per site, in random order.
        """
        order = list(range(len(titration_data.titration_sites)))
        random.shuffle(order)
        return [SingleSiteMove.propose(titration_data, i) for i in order]

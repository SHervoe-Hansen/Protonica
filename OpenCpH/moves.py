"""
moves.py

Proposal moves for CpHMD Monte Carlo sampling.
"""

import random
import numpy as np
import math


class MoveKernel:

    def __init__(self, moves, weights):
        self.moves = moves
        self.weights = np.array(weights) / sum(weights)

    def propose(self, titration_data):
        move = np.random.choice(self.moves, p=self.weights)

        proposal = move.propose(titration_data)

        # retry if move not applicable
        while proposal is None:
            move = np.random.choice(self.moves, p=self.weights)
            proposal = move.propose(titration_data)

        return proposal


class SingleSiteMove:

    def propose(self, titration_data):

        sites = titration_data.titration_sites

        site_index = random.randrange(len(sites))
        site = sites[site_index]

        states = site.protonation_states
        old_state_idx = site.current_state
        old_state = states[old_state_idx]

        # group by macrostate
        macro_groups = {}
        for i, s in enumerate(states):
            macro = s.proton_count or 0
            macro_groups.setdefault(macro, []).append(i)

        current_macro = old_state.proton_count or 0

        macro_options = [m for m in macro_groups if m != current_macro]

        if not macro_options:
            return None

        # --- weight by degeneracy ---
        weights = [len(macro_groups[m]) for m in macro_options]
        probs = np.array(weights) / sum(weights)

        new_macro = np.random.choice(macro_options, p=probs)

        # pick microstate uniformly
        new_state_idx = random.choice(macro_groups[new_macro])

        return {
            "site_index": site_index,
            "old_state": old_state_idx,
            "new_state": new_state_idx,
            "log_q_fwd": 0.0,
            "log_q_rev": 0.0,
        }


class TautomerMove:

    def propose(self, titration_data):

        sites = titration_data.titration_sites

        candidates = []
        for i, site in enumerate(sites):
            states = site.states
            current = states[site.current_state]

            # same proton count
            same_macro = [
                j for j, s in enumerate(states)
                if s.proton_count == current.proton_count
                   and j != site.current_state
            ]

            if same_macro:
                candidates.append((i, same_macro))

        if not candidates:
            return None

        site_index, options = random.choice(candidates)

        old_state = sites[site_index].current_state
        new_state = random.choice(options)

        return {
            "site_index": site_index,
            "old_state": old_state,
            "new_state": new_state,
            "log_q_fwd": 0.0,
            "log_q_rev": 0.0,
        }


class PairMove:
    """
    Distance-weighted pair proton transfer move.

    This move:
        1. Selects a pair of titration sites based on distance-dependent weights
        2. Applies a proton transfer mapping between macrostates
        3. Selects microstates within the new macrostates
        4. Computes forward and reverse proposal probabilities

    Ensures detailed balance via explicit log_q terms.
    """

    def __init__(self, simulation, weight_func, distance_func):
        """
        Parameters
        ----------
        simulation : CpHSimulation
        weight_func : callable
            w(r) -> weight
        distance_func : callable
            distance(site_i, site_j, simulation) -> float
        """
        self.simulation = simulation
        self.weight_func = weight_func
        self.distance_func = distance_func

    # -----------------------------------------------------
    # Helper: compute pair probabilities
    # -----------------------------------------------------

    def _compute_pair_probs(self, sites):
        pairs = []
        weights = []

        for i in range(len(sites)):
            for j in range(i + 1, len(sites)):

                r = self.distance_func(sites[i], sites[j], self.simulation)
                w = self.weight_func(r)

                if w > 0:
                    pairs.append((i, j))
                    weights.append(w)

        weights = np.array(weights)

        if weights.sum() == 0:
            raise RuntimeError("All pair weights are zero.")

        probs = weights / weights.sum()

        return pairs, probs

    # -----------------------------------------------------
    # Proposal
    # -----------------------------------------------------

    def propose(self, titration_data):

        sites = titration_data.titration_sites

        # ---------- forward selection ----------
        pairs, probs = self._compute_pair_probs(sites)

        idx = np.random.choice(len(pairs), p=probs)
        i, j = pairs[idx]

        log_p_fwd = math.log(probs[idx])

        site_i = sites[i]
        site_j = sites[j]

        state_i = site_i.states[site_i.current_state]
        state_j = site_j.states[site_j.current_state]

        # ---------- macrostate ----------
        Ci_old = state_i.proton_count or 0
        Cj_old = state_j.proton_count or 0

        # Example: simple proton transfer rule
        # (You will replace this with your proper chemistry mapping)
        Ci_new = Ci_old - 1
        Cj_new = Cj_old + 1

        # Validate allowed states
        macro_groups_i = {}
        for idx_s, s in enumerate(site_i.states):
            macro_groups_i.setdefault(s.proton_count or 0, []).append(idx_s)

        macro_groups_j = {}
        for idx_s, s in enumerate(site_j.states):
            macro_groups_j.setdefault(s.proton_count or 0, []).append(idx_s)

        if Ci_new not in macro_groups_i or Cj_new not in macro_groups_j:
            return None  # invalid move

        # ---------- choose microstates ----------
        new_i = random.choice(macro_groups_i[Ci_new])
        new_j = random.choice(macro_groups_j[Cj_new])

        # ---------- reverse probability ----------
        # recompute probabilities in proposed state
        # (IMPORTANT: must use new state configuration)

        # temporarily update states for reverse probability
        old_i_state = site_i.current_state
        old_j_state = site_j.current_state

        site_i.current_state = new_i
        site_j.current_state = new_j

        pairs_rev, probs_rev = self._compute_pair_probs(sites)

        # find same pair
        idx_rev = pairs_rev.index((i, j))
        log_p_rev = math.log(probs_rev[idx_rev])

        # restore original state
        site_i.current_state = old_i_state
        site_j.current_state = old_j_state

        # ---------- microstate probabilities ----------
        g_i_old = len(macro_groups_i[Ci_old])
        g_j_old = len(macro_groups_j[Cj_old])
        g_i_new = len(macro_groups_i[Ci_new])
        g_j_new = len(macro_groups_j[Cj_new])

        log_q_fwd = log_p_fwd - math.log(g_i_new) - math.log(g_j_new)
        log_q_rev = log_p_rev - math.log(g_i_old) - math.log(g_j_old)

        return {
            "site_index": (i, j),
            "old_state": (old_i_state, old_j_state),
            "new_state": (new_i, new_j),
            "log_q_fwd": log_q_fwd,
            "log_q_rev": log_q_rev,
        }

def exp_weight(r, lam=0.5):
    return np.exp(-r / lam)

def switching_weight(r, r0=0.3, r1=0.6):
    if r < r0:
        return 1.0
    elif r > r1:
        return 0.0
    else:
        x = (r - r0) / (r1 - r0)
        return 1 - 3*x**2 + 2*x**3
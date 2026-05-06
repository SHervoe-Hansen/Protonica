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

        # degeneracy-weighted macro selection
        weights = [len(macro_groups[m]) for m in macro_options]
        probs = np.array(weights) / sum(weights)

        new_macro = np.random.choice(macro_options, p=probs)

        # uniform microstate
        new_state_idx = random.choice(macro_groups[new_macro])

        return {
            "sites": [site_index],
            "old_states": [old_state_idx],
            "new_states": [new_state_idx],
            "log_q_fwd": 0.0,
            "log_q_rev": 0.0,
        }

class TautomerMove:

    def propose(self, titration_data):

        sites = titration_data.titration_sites

        candidates = []
        for i, site in enumerate(sites):
            states = site.protonation_states
            current = states[site.current_state]

            same_macro = [
                j for j, s in enumerate(states)
                if s.proton_count == current.proton_count and j != site.current_state
            ]

            if same_macro:
                candidates.append((i, same_macro))

        if not candidates:
            return None

        site_index, options = random.choice(candidates)

        old_state = sites[site_index].current_state
        new_state = random.choice(options)

        return {
            "sites": [site_index],
            "old_states": [old_state],
            "new_states": [new_state],
            "log_q_fwd": 0.0,
            "log_q_rev": 0.0,
        }


class TransferMove:
    """
    Distance-weighted proton transfer between two titration sites.

    This move:
        - selects a pair of sites based on distance
        - transfers one proton from donor to acceptor
        - samples microstates within resulting macrostates
    """
    def __init__(self, simulation, weight_func, distance_func):
        self.simulation = simulation
        self.weight_func = weight_func
        self.distance_func = distance_func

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

        if not weights:
            return None, None

        weights = np.array(weights)

        if weights.sum() == 0:
            return None, None

        probs = weights / weights.sum()

        return pairs, probs

    def propose(self, titration_data):

        sites = titration_data.titration_sites

        # ---------- forward ----------
        pairs, probs = self._compute_pair_probs(sites)
        if pairs is None:
            return None

        idx = np.random.choice(len(pairs), p=probs)
        i, j = pairs[idx]

        log_p_fwd = math.log(probs[idx])
        log_p_rev = log_p_fwd  # symmetric (important insight)

        site_i = sites[i]
        site_j = sites[j]

        old_i = site_i.current_state
        old_j = site_j.current_state

        state_i = site_i.protonation_states[old_i]
        state_j = site_j.protonation_states[old_j]

        Ci_old = state_i.proton_count or 0
        Cj_old = state_j.proton_count or 0

        # simple proton transfer
        Ci_new = Ci_old - 1
        Cj_new = Cj_old + 1

        def group(site):
            d = {}
            for k, s in enumerate(site.protonation_states):
                d.setdefault(s.proton_count or 0, []).append(k)
            return d

        g_i = group(site_i)
        g_j = group(site_j)

        if Ci_new not in g_i or Cj_new not in g_j:
            return None

        new_i = random.choice(g_i[Ci_new])
        new_j = random.choice(g_j[Cj_new])

        log_q_fwd = log_p_fwd - math.log(len(g_i[Ci_new])) - math.log(len(g_j[Cj_new]))
        log_q_rev = log_p_rev - math.log(len(g_i[Ci_old])) - math.log(len(g_j[Cj_old]))

        return {
            "sites": [i, j],
            "old_states": [old_i, old_j],
            "new_states": [new_i, new_j],
            "log_q_fwd": log_q_fwd,
            "log_q_rev": log_q_rev,
        }
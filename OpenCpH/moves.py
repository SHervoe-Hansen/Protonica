"""
moves.py

Proposal moves for CpHMD Monte Carlo sampling.
"""

import random
import numpy as np


class Move:
    """
    Base class for proposal moves.
    """

    def propose(self, titration_data):
        raise NotImplementedError


class SingleSiteMove:

    def propose(self, titration_data):

        sites = titration_data.titration_sites

        site_index = random.randrange(len(sites))
        site = sites[site_index]

        states = site.states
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



class TautomerMove(Move):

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

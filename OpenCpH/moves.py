"""
moves.py

Proposal moves for Constant-pH Molecular Dynamics (CpHMD) Monte Carlo sampling.
Supports explicit solvent Nonequilibrium Candidate Monte Carlo (NCMC) by returning
rigorous transition probabilities (log_q) based on exact graph formation probabilities.

Current move base:
SingleSiteMove: Explores bulk solvent titration (uncoupled).
TransferMove: Explores zwitterion / salt-bridge formation without changing net charge.
SwendsenWangFlipMove: Cures critical slowing down for strongly coupled surface clusters.
ClusterWireMove: Translates defects along extended proton wires and fibrils.
"""

import math
import random
import numpy as np
from openmm import unit as u
from typing import List, Dict, Tuple, Optional, Any, Callable, TypedDict, Set


# =============================================================================
# Type Definitions
# =============================================================================


class ProposalDict(TypedDict):
    """Structure of the dictionary returned by a move proposal."""
    sites: List[int]
    old_states: List[int]
    new_states: List[int]
    log_q_fwd: float
    log_q_rev: float


# Callable signatures for user-defined distance and coupling logic
DistanceFunc = Callable[[Any, Any, np.ndarray], float]
WeightFunc = Callable[[float], float]
CouplingFunc = Callable[[Any, Any, int, int, np.ndarray], float]


# =============================================================================
# Graph & Cluster Utilities
# =============================================================================

def get_site_center(site: Any, positions: np.ndarray) -> np.ndarray:
    """Calculates the geometric center of a TitrationSite."""
    indices = site.getAtomIndices()
    return np.mean(positions[indices], axis=0)


def compute_graph_probability(
    sites: List[Any],
    adj_matrix: np.ndarray,
    positions: np.ndarray,
    coupling_func: CouplingFunc,
    states_override: Optional[Dict[int, int]] = None
) -> float:
    """
    Computes the log probability of forming the exact adjacency matrix G.
    This is required to maintain rigorous detailed balance in Swendsen-Wang
    variants by accounting for the asymmetric probability of graph formation
    before and after the state change.
    """
    n = len(sites)
    log_p = 0.0

    for i in range(n):
        for j in range(i + 1, n):
            # Extract states (allowing overrides for reverse-move calculations)
            state_i = states_override[i] if states_override and i in states_override else sites[i].current_state
            state_j = states_override[j] if states_override and j in states_override else sites[j].current_state

            # Calculate bond probability and clamp to prevent domain errors
            p_bond = coupling_func(sites[i], sites[j], state_i, state_j, positions)
            p_bond = max(1e-10, min(1.0 - 1e-10, p_bond))

            if adj_matrix[i, j]:
                log_p += math.log(p_bond)
            else:
                log_p += math.log(1.0 - p_bond)

    return log_p


def find_connected_components(adj_matrix: np.ndarray) -> List[List[int]]:
    """Identifies connected components in an adjacency matrix using Breadth-First Search."""
    n = len(adj_matrix)
    visited: Set[int] = set()
    clusters: List[List[int]] = []

    for i in range(n):
        if i not in visited:
            cluster: List[int] = []
            queue: List[int] = [i]
            while queue:
                node = queue.pop(0)
                if node not in visited:
                    visited.add(node)
                    cluster.append(node)
                    neighbors = np.where(adj_matrix[node])[0]
                    # Ensure indices are cast back to standard integers
                    queue.extend([int(nx) for nx in neighbors if nx not in visited])
            clusters.append(cluster)

    return clusters


# =============================================================================
# Core Move Infrastructure
# =============================================================================

class MoveKernel:
    """
    Selects and executes a specific Monte Carlo move from a weighted pool.
    Acts as the main driver for the proposal generation step in the CpHMD loop.
    """

    def __init__(self, moves: List[Any], weights: List[float], max_retries: int = 100):
        self.moves = moves
        self.weights = np.array(weights) / sum(weights)
        self.max_retries = max_retries

    def propose(self, titration_data: Any, simulation: Any) -> Optional[ProposalDict]:
        """
        Continuously proposes moves based on defined weights until a valid
        proposal is generated. Pulls coordinates exactly once per attempt
        to minimize CPU/GPU communication overhead.

        Returns None if max_retries is hit without a valid proposal.
        """
        state = simulation.context.getState(getPositions=True)
        # Safely extract the raw NumPy array in nanometers
        positions = state.getPositions(asNumpy=True).value_in_unit(u.nanometers)

        for _ in range(self.max_retries):
            # Pick index to avoid NumPy returning an incompatible object type
            move_idx = int(np.random.choice(len(self.moves), p=self.weights))
            move = self.moves[move_idx]

            if getattr(move, "requires_positions", False):
                proposal = move.propose(titration_data, positions)
            else:
                proposal = move.propose(titration_data)

            if proposal is not None:
                return proposal

        return None


# =============================================================================
# Standard Moves
# =============================================================================

class SingleSiteMove:
    """
    Selects a single random site and attempts to change its macrostate,
    selecting uniformly among the available microstates in the new macrostate.
    """
    requires_positions = False

    @staticmethod
    def propose(titration_data: Any) -> Optional[ProposalDict]:
        sites = titration_data.titration_sites
        if not sites:
            return None

        site_index = random.randrange(len(sites))
        site = sites[site_index]
        states = site.protonation_states
        old_state_idx = int(site.current_state)
        old_state = states[old_state_idx]

        macro_groups: Dict[int, List[int]] = {}
        for i, s in enumerate(states):
            macro = int(s.proton_count or 0)
            macro_groups.setdefault(macro, []).append(i)

        current_macro = int(old_state.proton_count or 0)
        macro_options = [m for m in macro_groups if m != current_macro]

        if not macro_options:
            return None

        weights = [len(macro_groups[m]) for m in macro_options]
        probs = np.array(weights) / sum(weights)

        # Cast back to standard int for strict typing
        new_macro = int(np.random.choice(macro_options, p=probs))
        new_state_idx = int(random.choice(macro_groups[new_macro]))

        return ProposalDict(
            sites=[site_index],
            old_states=[old_state_idx],
            new_states=[new_state_idx],
            log_q_fwd=0.0,
            log_q_rev=0.0
        )


class TautomerMove:
    """
    Shifts a site to a different microstate within its current macrostate.
    Does not alter the net charge of the system.
    """
    requires_positions = False

    @staticmethod
    def propose(titration_data: Any) -> Optional[ProposalDict]:
        sites = titration_data.titration_sites
        candidates: List[Tuple[int, List[int]]] = []

        for i, site in enumerate(sites):
            states = site.protonation_states
            current = states[site.current_state]

            same_macro = [
                j for j, s in enumerate(states)
                if (s.proton_count or 0) == (current.proton_count or 0) and j != site.current_state
            ]
            if same_macro:
                candidates.append((i, same_macro))

        if not candidates:
            return None

        site_index, options = random.choice(candidates)
        old_state = int(sites[site_index].current_state)
        new_state = int(random.choice(options))

        return ProposalDict(
            sites=[site_index],
            old_states=[old_state],
            new_states=[new_state],
            log_q_fwd=0.0,
            log_q_rev=0.0
        )


class TransferMove:
    """
    Distance-weighted proton transfer between two titration sites.
    Biases proposals toward physically proximal donor-acceptor pairs.
    """
    requires_positions = True

    def __init__(self, weight_func: WeightFunc, distance_func: DistanceFunc):
        self.weight_func = weight_func
        self.distance_func = distance_func

    def propose(self, titration_data: Any, positions: np.ndarray) -> Optional[ProposalDict]:
        sites = titration_data.titration_sites
        pairs: List[Tuple[int, int]] = []
        weights: List[float] = []

        # 1. Compute Pair Probabilities
        for i in range(len(sites)):
            for j in range(i + 1, len(sites)):
                r = self.distance_func(sites[i], sites[j], positions)
                w = self.weight_func(r)
                if w > 0:
                    pairs.append((i, j))
                    weights.append(w)

        if not weights:
            return None

        weights_arr = np.array(weights)
        if weights_arr.sum() == 0:
            return None

        probs = weights_arr / weights_arr.sum()

        # 2. Select Pair
        idx = int(np.random.choice(len(pairs), p=probs))
        i, j = pairs[idx]

        log_p_fwd = float(math.log(probs[idx]))
        log_p_rev = log_p_fwd  # Distance matrix is symmetric

        site_i, site_j = sites[i], sites[j]
        old_i, old_j = int(site_i.current_state), int(site_j.current_state)
        state_i = site_i.protonation_states[old_i]
        state_j = site_j.protonation_states[old_j]

        # Converted to snake_case for linters
        c_i_old = int(state_i.proton_count or 0)
        c_j_old = int(state_j.proton_count or 0)

        # Attempt to transfer 1 proton from i to j
        c_i_new = c_i_old - 1
        c_j_new = c_j_old + 1

        def group(site: Any) -> Dict[int, List[int]]:
            d: Dict[int, List[int]] = {}
            for k, s in enumerate(site.protonation_states):
                d.setdefault(int(s.proton_count or 0), []).append(k)
            return d

        g_i = group(site_i)
        g_j = group(site_j)

        if c_i_new not in g_i or c_j_new not in g_j:
            return None

        new_i = int(random.choice(g_i[c_i_new]))
        new_j = int(random.choice(g_j[c_j_new]))

        log_q_fwd = log_p_fwd - math.log(len(g_i[c_i_new])) - math.log(len(g_j[c_j_new]))
        log_q_rev = log_p_rev - math.log(len(g_i[c_i_old])) - math.log(len(g_j[c_j_old]))

        return ProposalDict(
            sites=[i, j],
            old_states=[old_i, old_j],
            new_states=[new_i, new_j],
            log_q_fwd=log_q_fwd,
            log_q_rev=log_q_rev
        )


# =============================================================================
# Graph / Cluster Moves (Swendsen-Wang)
# =============================================================================

class SwendsenWangFlipMove:
    """
    Identifies a graph of strongly coupled sites based on the coupling_func,
    and attempts to simultaneously invert the macrostate of the entire cluster.
    Highly effective for highly correlated networks of titratable groups.
    """
    requires_positions = True

    def __init__(self, coupling_func: CouplingFunc):
        self.coupling_func = coupling_func

    def propose(self, titration_data: Any, positions: np.ndarray) -> Optional[ProposalDict]:
        sites = titration_data.titration_sites
        n = len(sites)

        # 1. Form Graph G
        adj_matrix = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(i + 1, n):
                p_bond = self.coupling_func(
                    sites[i], sites[j], int(sites[i].current_state), int(sites[j].current_state), positions
                )
                if random.random() < p_bond:
                    adj_matrix[i, j] = True
                    adj_matrix[j, i] = True

        # 2. Extract multi-site clusters
        clusters = find_connected_components(adj_matrix)
        multi_site_clusters = [c for c in clusters if len(c) > 1]

        if not multi_site_clusters:
            return None

        target_cluster = random.choice(multi_site_clusters)

        # 3. Formulate the concerted proposal
        proposed_sites: List[int] = []
        old_states: List[int] = []
        new_states: List[int] = []
        states_override: Dict[int, int] = {i: int(sites[i].current_state) for i in range(n)}

        for site_idx in target_cluster:
            site = sites[site_idx]
            old_idx = int(site.current_state)
            old_macro = int(site.protonation_states[old_idx].proton_count or 0)

            valid_new = [
                idx for idx, s in enumerate(site.protonation_states)
                if int(s.proton_count or 0) != old_macro
            ]
            if not valid_new:
                return None

            new_idx = int(random.choice(valid_new))

            proposed_sites.append(site_idx)
            old_states.append(old_idx)
            new_states.append(new_idx)
            states_override[site_idx] = new_idx

        # 4. Rigorous detailed balance
        log_q_fwd = compute_graph_probability(sites, adj_matrix, positions, self.coupling_func)
        log_q_rev = compute_graph_probability(sites, adj_matrix, positions, self.coupling_func, states_override)

        return ProposalDict(
            sites=proposed_sites,
            old_states=old_states,
            new_states=new_states,
            log_q_fwd=log_q_fwd,
            log_q_rev=log_q_rev
        )


class ClusterWireMove:
    """
    Identifies a graph of strongly coupled sites, and randomly permutes the
    macrostates *within* the cluster. Ideal for translating proton wires along
    a protein fibril axis without altering the total cluster charge.
    """
    requires_positions = True

    def __init__(self, coupling_func: CouplingFunc):
        self.coupling_func = coupling_func

    def propose(self, titration_data: Any, positions: np.ndarray) -> Optional[ProposalDict]:
        sites = titration_data.titration_sites
        n = len(sites)

        # 1. Form Graph G
        adj_matrix = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(i + 1, n):
                p_bond = self.coupling_func(
                    sites[i], sites[j], int(sites[i].current_state), int(sites[j].current_state), positions
                )
                if random.random() < p_bond:
                    adj_matrix[i, j] = True
                    adj_matrix[j, i] = True

        clusters = find_connected_components(adj_matrix)
        multi_site_clusters = [c for c in clusters if len(c) > 1]

        if not multi_site_clusters:
            return None

        target_cluster = random.choice(multi_site_clusters)

        # 2. Extract current macrostates
        current_macros: List[int] = []
        for idx in target_cluster:
            st = sites[idx].protonation_states[sites[idx].current_state]
            current_macros.append(int(st.proton_count or 0))

        # 3. Permute macrostates within the cluster
        new_macros = current_macros.copy()
        max_attempts = 10
        for _ in range(max_attempts):
            random.shuffle(new_macros)
            if new_macros != current_macros:
                break
        else:
            return None

        # 4. Map permuted macrostates to valid microstates
        proposed_sites: List[int] = []
        old_states: List[int] = []
        new_states: List[int] = []
        states_override: Dict[int, int] = {i: int(sites[i].current_state) for i in range(n)}

        for i, site_idx in enumerate(target_cluster):
            site = sites[site_idx]
            old_idx = int(site.current_state)
            target_macro = new_macros[i]

            valid_micro = [
                idx for idx, s in enumerate(site.protonation_states)
                if int(s.proton_count or 0) == target_macro
            ]

            if not valid_micro:
                return None

            new_idx = int(random.choice(valid_micro))

            proposed_sites.append(site_idx)
            old_states.append(old_idx)
            new_states.append(new_idx)
            states_override[site_idx] = new_idx

        # 5. Rigorous detailed balance
        log_q_fwd = compute_graph_probability(sites, adj_matrix, positions, self.coupling_func)
        log_q_rev = compute_graph_probability(sites, adj_matrix, positions, self.coupling_func, states_override)

        return ProposalDict(
            sites=proposed_sites,
            old_states=old_states,
            new_states=new_states,
            log_q_fwd=log_q_fwd,
            log_q_rev=log_q_rev
        )


# =============================================================================
# Helper Implementations for Coupling
# =============================================================================

class CouplingFunctions:
    """
    Provided implementations for commonly used coupling functions.
    """
    @staticmethod
    def simple_distance_coupling(cutoff_nm: float = 0.5) -> CouplingFunc:
        """Forms a bond 100% of the time if geometric centers are within a cutoff."""
        # Prefix unused variables with an underscore to satisfy linters
        def coupling(site_i: Any, site_j: Any, _state_i: int, _state_j: int, positions: np.ndarray) -> float:
            center_i = get_site_center(site_i, positions)
            center_j = get_site_center(site_j, positions)
            dist = float(np.linalg.norm(center_i - center_j))
            return 1.0 if dist < cutoff_nm else 0.0
        return coupling
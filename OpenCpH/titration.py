"""
titration.py

Monte Carlo driver for constant-pH molecular dynamics.
"""

import random
import numpy as np

from .ncmc import NCMCMove
from .moves import MoveKernel, SingleSiteMove, TautomerMove


class TitrationManager:
    """
    Constant-pH Monte Carlo driver.

    Coordinates protonation-state sampling during CpHMD simulations.
    """

    def __init__(self, simulation):
        """
        Parameters
        ----------
        simulation : CpHSimulation
        """

        self.simulation = simulation
        self.move = MoveKernel(
            moves=[SingleSiteMove(), TautomerMove()],
            weights=[1.0, 0.0]
        )
        self.protonation = simulation.protonation
        self.titration_data = simulation._titration_data

        # NCMC engine
        self.ncmc_move = NCMCMove(
            context=simulation.context,
            compound_integrator=simulation.compoundIntegrator,
            nonbonded_force=simulation.nonbonded_force,
        )

    # ------------------------------------------------------------------
    # Site / state selection
    # ------------------------------------------------------------------

    def _chooseRandomSite(self):

        n_sites = self.protonation.getNumSites()

        return random.randrange(n_sites)

    def _proposeState(self, site_index):
        site = self.titration_data.titration_sites[site_index]

        current_state = site.current_state
        all_states = list(range(len(site.states)))

        proposal_states = [s for s in all_states if s != current_state]

        new_state = random.choice(proposal_states)

        # forward probability
        q_fwd = 1.0 / len(proposal_states)

        # reverse probability
        reverse_states = [s for s in all_states if s != new_state]
        q_rev = 1.0 / len(reverse_states)

        return new_state, np.log(q_fwd), np.log(q_rev)

    # ------------------------------------------------------------------
    # Main MC move
    # ------------------------------------------------------------------

    def attemptMove(self):

        proposal = self.move_kernel.propose(self.titration_data)

        # snapshot
        state_vector_snapshot = self.protonation.getStateVector()

        # run NCMC
        work, cached = self.ncmc_move.run(
            proposal,
            self.titration_data
        )

        accepted = self._acceptMove(
            proposal,
            work
        )

        if accepted:
            self._applyProposal(proposal)
            return True

        # reject
        self.protonation.setStateVector(state_vector_snapshot)
        self.ncmc_move.reject(cached)

        return False

    def _applyProposal(self, proposal):

        sites = proposal.get("sites", [proposal["site_index"]])
        new_states = proposal.get("new_states", [proposal["new_state"]])

        for site_idx, state_idx in zip(sites, new_states):
            self.protonation.setState(site_idx, state_idx)

    # ------------------------------------------------------------------
    # Acceptance rule
    # ------------------------------------------------------------------

    def _acceptMove(self, proposal, work):

        RT = self.simulation._RT()
        pH = self.simulation.getpH()

        site_indices = proposal["site_indices"]
        old_states = proposal["old_states"]
        new_states = proposal["new_states"]
        log_q_fwd = proposal["log_q_fwd"]
        log_q_rev = proposal["log_q_rev"]

        deltaG_pH = 0.0 * RT

        for site_idx, old, new in zip(site_indices, old_states, new_states):
            site = self.titration_data.titration_sites[site_idx]

            state_old = site.states[old]
            state_new = site.states[new]

            delta_n = (state_new.proton_count or 0) - (state_old.proton_count or 0)

            pKa = getattr(site, "pKa", 0.0)

            deltaG_pH += np.log(10.0) * RT * (pH - pKa) * delta_n

        # dimensionless
        work_dimless = work / RT
        deltaG_dimless = deltaG_pH / RT

        log_accept = -work_dimless - deltaG_dimless + (log_q_rev - log_q_fwd)

        if log_accept >= 0:
            return True

        return np.log(random.random()) < log_accept



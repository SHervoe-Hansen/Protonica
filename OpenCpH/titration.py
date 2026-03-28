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
        """
        Attempt a protonation-state Monte Carlo move.
        """

        proposal = self.move.propose(self.titration_data)

        site_index = proposal["site_index"]
        old_state_index = proposal["old_state"]
        new_state_index = proposal["new_state"]
        log_q_fwd = proposal["log_q_fwd"]
        log_q_rev = proposal["log_q_rev"]

        site = self.titration_data.titration_sites[site_index]

        state_old = site.states[old_state_index]
        state_new = site.states[new_state_index]

        # snapshot protonation states
        state_vector_snapshot = self.protonation.getStateVector()

        # run NCMC
        work, cached_context = self.ncmc_move.run(
            site,
            state_old,
            state_new
        )

        # acceptance
        accepted = self._acceptMove(
            site_index,
            old_state_index,
            new_state_index,
            work,
            log_q_fwd,
            log_q_rev
        )

        if accepted:
            self.protonation.setState(site_index, new_state_index)
            return True

        # reject
        self.protonation.setStateVector(state_vector_snapshot)
        self.ncmc_move.reject(cached_context)

        return False

    # ------------------------------------------------------------------
    # Acceptance rule
    # ------------------------------------------------------------------

    def _acceptMove(self, site_index, old_state, new_state, work, log_q_fwd, log_q_rev):

        RT = self.simulation._RT()
        pH = self.simulation.getpH()

        site_data = self.titration_data.titration_sites[site_index]

        state_old = site_data.states[old_state]
        state_new = site_data.states[new_state]

        # proton count difference
        delta_n = (state_new.proton_count or 0) - (state_old.proton_count or 0)

        pKa = getattr(site_data, "pKa", 0.0)

        # pH contribution (energy units)
        deltaG_pH = np.log(10.0) * RT * (pH - pKa) * delta_n

        # dimensionless terms
        work_dimless = work / RT
        deltaG_dimless = deltaG_pH / RT

        log_accept = -work_dimless - deltaG_dimless + (log_q_rev - log_q_fwd)

        #log_accept += np.log(g_old) - np.log(g_new)

        if log_accept >= 0:
            return True

        return np.log(random.random()) < log_accept


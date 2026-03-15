"""
titration.py

Monte Carlo driver for constant-pH molecular dynamics.
"""

import random
import numpy as np

from .ncmc import NCMCMove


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

    def _chooseRandomState(self, site_index):

        site = self.titration_data.titration_sites[site_index]

        current_state = site.current_state

        states = list(range(len(site.states)))

        states.remove(current_state)

        return random.choice(states)

    # ------------------------------------------------------------------
    # Main MC move
    # ------------------------------------------------------------------

    def attemptMove(self):
        """
        Attempt a protonation-state Monte Carlo move.
        """

        site_index = self._chooseRandomSite()
        new_state_index = self._chooseRandomState(site_index)

        site = self.titration_data.titration_sites[site_index]

        old_state_index = site.current_state

        state_old = site.states[old_state_index]
        state_new = site.states[new_state_index]

        # snapshot current protonation state vector
        state_vector_snapshot = self.protonation.getStateVector()

        # run NCMC switching
        work, cached_context = self.ncmc_move.run(
            site,
            state_old,
            state_new
        )

        # evaluate acceptance
        accepted = self._acceptMove(
            site_index,
            old_state_index,
            new_state_index,
            work
        )

        if accepted:

            # commit new protonation state
            self.protonation.setState(site_index, new_state_index)

            return True

        # rejection → restore protonation state
        self.protonation.setStateVector(state_vector_snapshot)

        # restore cached OpenMM context
        self.ncmc_move.reject(cached_context)

        return False

    # ------------------------------------------------------------------
    # Acceptance rule
    # ------------------------------------------------------------------

    def _acceptMove(self, site_index, old_state, new_state, work):

        site_data = self.titration_data.titration_sites[site_index]

        state_old = site_data.states[old_state]
        state_new = site_data.states[new_state]

        try:
            delta_n = state_new.n_protons - state_old.n_protons
        except AttributeError:
            delta_n = 0

        pH = self.simulation.getpH()

        kT = self.simulation._kT()

        try:
            pKa = site_data.pKa
        except AttributeError:
            pKa = 0.0

        deltaG_pH = np.log(10.0) * kT * (pH - pKa) * delta_n

        total_work = work + deltaG_pH

        if total_work <= 0:
            return True

        prob = np.exp(-total_work / kT)

        return random.random() < prob

"""
protonation.py

Controls protonation states for titratable residues during constant-pH MD.
Applies charge changes to the OpenMM system when protonation states change.
"""

__author__ = "Stefan Hervø-Hansen"

from openmm import NonbondedForce
import warnings


class ProtonationController:
    """
    Controls protonation states for titratable residues.

    Responsible for updating OpenMM particle parameters when protonation
    states change.
    """

    def __init__(self, simulation, titration_sites):

        self.simulation = simulation
        self.context = simulation.context
        self.system = simulation.system

        self.titration_sites = titration_sites

        # locate NonbondedForce
        self.nonbonded_force = None

        for force in self.system.getForces():
            if isinstance(force, NonbondedForce):
                self.nonbonded_force = force
                break

        if self.nonbonded_force is None:
            raise RuntimeError("No NonbondedForce found in system.")

    # ------------------------------------------------------------------
    # Basic information
    # ------------------------------------------------------------------

    def getNumSites(self):
        return len(self.titration_sites)

    def getState(self, site_index):

        site = self.titration_sites[site_index]

        return site.current_state

    def getStateVector(self):

        return [site.current_state for site in self.titration_sites]

    # ------------------------------------------------------------------
    # State modification
    # ------------------------------------------------------------------

    def setState(self, site_index, new_state_index, strict=True):

        site = self.titration_sites[site_index]

        old_state_index = site.current_state

        if old_state_index == new_state_index:
            if strict:
                warnings.warn("Current state and new state are the same.", UserWarning)
            return

        old_state = site.states[old_state_index]
        new_state = site.states[new_state_index]

        atom_names = site.atom_names
        atom_indices = site.atom_indices

        for atom_name, atom_index in zip(atom_names, atom_indices):

            q_old = old_state.charges[atom_name]
            q_new = new_state.charges[atom_name]

            if q_old != q_new:

                charge, sigma, epsilon = self.nonbonded_force.getParticleParameters(atom_index)

                self.nonbonded_force.setParticleParameters(
                    atom_index,
                    q_new,
                    sigma,
                    epsilon
                )

        self.nonbonded_force.updateParametersInContext(self.context)

        site.current_state = new_state_index

    # ------------------------------------------------------------------
    # State vector utilities
    # ------------------------------------------------------------------

    def setStateVector(self, state_vector):

        if len(state_vector) != len(self.titration_sites):
            raise ValueError(
                "Length of state_vector must match number of titration sites."
            )

        for i, state in enumerate(state_vector):
            self.setState(i, state, strict=False)

    # ------------------------------------------------------------------
    # Convenience utilities
    # ------------------------------------------------------------------

    def getCharges(self, site_index):

        site = self.titration_sites[site_index]

        state = site.states[site.current_state]

        return [state.charges[name] for name in site.atom_names]

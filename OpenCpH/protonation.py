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
    states change. Parameter writes are batched: changing one or many sites
    triggers a single ``updateParametersInContext`` call, and a site's
    ``current_state`` is only advanced once that Context sync succeeds.
    """

    def __init__(self, simulation, titration_sites):

        self.simulation = simulation
        self.context = simulation.context
        self.system = simulation.system

        self.titration_sites = titration_sites

        # Reuse the NonbondedForce the simulation already located (single source
        # of truth); fall back to a scan so the controller stays usable standalone.
        self.nonbonded_force = getattr(simulation, "nonbonded_force", None)
        if not isinstance(self.nonbonded_force, NonbondedForce):
            self.nonbonded_force = None
            for force in self.system.getForces():
                if isinstance(force, NonbondedForce):
                    self.nonbonded_force = force
                    break

        if self.nonbonded_force is None:
            raise RuntimeError("No NonbondedForce found in system.")

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def _site(self, site_index):
        """Return the titration site at ``site_index``, validating the range."""
        n = len(self.titration_sites)
        if not (0 <= site_index < n):
            raise ValueError(
                f"site_index {site_index!r} is out of range for {n} titration site(s)."
            )
        return self.titration_sites[site_index]

    @staticmethod
    def _checkStateIndex(site, state_index):
        """Validate that ``state_index`` addresses a protonation state of ``site``."""
        n = site.getNumStates()
        if not (0 <= state_index < n):
            raise ValueError(
                f"state_index {state_index!r} is out of range for residue "
                f"{site.residue_name} with {n} protonation state(s)."
            )

    # ------------------------------------------------------------------
    # Basic information
    # ------------------------------------------------------------------

    def getNumSites(self):
        return len(self.titration_sites)

    def getState(self, site_index):
        """Return the current protonation-state index of a site."""
        return self._site(site_index).current_state

    def getStateVector(self):
        """Return the current-state index of every site, in site order."""
        return [site.current_state for site in self.titration_sites]

    def getResidueName(self, site_index):
        """Return the residue name (e.g. ``"AS4"``) of a site."""
        return self._site(site_index).residue_name

    def getResidueIndex(self, site_index):
        """Return the topology residue index of a site."""
        return self._site(site_index).residue_index

    # ------------------------------------------------------------------
    # Parameter writing (internal)
    # ------------------------------------------------------------------

    def _writeStateParams(self, site, state_index):
        """
        Write a state's per-atom nonbonded parameters into the NonbondedForce
        *without* syncing to the Context.

        The caller is responsible for the (batched) ``updateParametersInContext``
        and for advancing ``site.current_state`` once the sync succeeds.

        Notes
        -----
        Only the target state's atoms are written. This is correct because the
        constant-pH model keeps a *fixed* atom set across all of a residue's
        states (dummy protons toggle charge, not topology); every state
        therefore fully specifies the parameters of every titratable atom.
        """
        state = site.protonation_states[state_index]
        for atom in state.atoms:
            if atom.index is None:
                raise RuntimeError(
                    f"Atom {atom.name!r} of residue {site.residue_name} has no "
                    f"topology index; this titration site was never bound to a "
                    f"system. Build sites with the ProtonationBuilder first."
                )
            nb = atom.nonbonded_params
            self.nonbonded_force.setParticleParameters(
                atom.index, nb.charge, nb.sigma, nb.epsilon
            )

    def _commitPending(self, pending):
        """
        Sync the Context once for a batch of already-written sites, then advance
        their bookkeeping.

        Parameters
        ----------
        pending : list of (TitrationSite, int)
            Sites whose parameters were written via ``_writeStateParams`` and the
            new state index each should adopt. ``current_state`` is only updated
            after the Context sync so it always reflects what the Context holds.
        """
        if not pending:
            return
        self.nonbonded_force.updateParametersInContext(self.context)
        for site, new_state_index in pending:
            site.current_state = new_state_index

    # ------------------------------------------------------------------
    # State modification
    # ------------------------------------------------------------------

    def setState(self, site_index, new_state_index, strict=True):
        """
        Switch a single site to ``new_state_index`` and sync the Context.

        Parameters
        ----------
        site_index : int
            Index of the titration site to change.
        new_state_index : int
            Target protonation-state index.
        strict : bool, default=True
            If ``True``, warn when the target equals the current state. The no-op
            is silent when ``False`` (used on hot paths such as move reversion).
        """
        site = self._site(site_index)
        self._checkStateIndex(site, new_state_index)

        if site.current_state == new_state_index:
            if strict:
                warnings.warn("Current state and new state are the same.", UserWarning)
            return

        self._writeStateParams(site, new_state_index)
        self._commitPending([(site, new_state_index)])

    def setStates(self, mapping):
        """
        Switch a subset of sites in a single Context update.

        Parameters
        ----------
        mapping : dict of {int: int}
            ``{site_index: new_state_index}`` for the sites to change. Sites
            already in their requested state are skipped.
        """
        pending = []
        for site_index, new_state_index in mapping.items():
            site = self._site(site_index)
            self._checkStateIndex(site, new_state_index)
            if site.current_state != new_state_index:
                self._writeStateParams(site, new_state_index)
                pending.append((site, new_state_index))
        self._commitPending(pending)

    def setStateVector(self, state_vector):
        """
        Switch every site to the state given by ``state_vector`` in a single
        Context update.

        Parameters
        ----------
        state_vector : sequence of int
            One state index per site, in site order. Must match the number of
            titration sites. Sites already in their requested state are skipped.
        """
        if len(state_vector) != len(self.titration_sites):
            raise ValueError(
                "Length of state_vector must match number of titration sites."
            )

        pending = []
        for site_index, new_state_index in enumerate(state_vector):
            site = self.titration_sites[site_index]
            self._checkStateIndex(site, new_state_index)
            if site.current_state != new_state_index:
                self._writeStateParams(site, new_state_index)
                pending.append((site, new_state_index))
        self._commitPending(pending)

    # ------------------------------------------------------------------
    # Observables
    # ------------------------------------------------------------------

    def getCharges(self, site_index):
        """Return the per-atom charges of a site in its current state."""
        site = self._site(site_index)
        state = site.protonation_states[site.current_state]
        return [atom.nonbonded_params.charge for atom in state.atoms]

    def getProtonCount(self, site_index):
        """Return the titratable-proton count of a site in its current state."""
        site = self._site(site_index)
        return site.protonation_states[site.current_state].proton_count

    def getTotalProtons(self):
        """Return the summed titratable-proton count over all sites."""
        return sum(
            site.protonation_states[site.current_state].proton_count
            for site in self.titration_sites
        )

    def getTitratableCharge(self):
        """
        Return the summed partial charge over all titratable atoms in their
        current states.

        This is the titratable contribution only -- not the whole-system net
        charge -- but for a well-formed model it tracks the total charge change
        as sites (de)protonate, which makes it a convenient sanity observable.
        """
        total = 0.0
        for site in self.titration_sites:
            state = site.protonation_states[site.current_state]
            total += sum(atom.nonbonded_params.charge for atom in state.atoms)
        return total

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.titration_sites)

    def __repr__(self):
        return (
            f"{type(self).__name__}("
            f"num_sites={len(self.titration_sites)}, "
            f"states={self.getStateVector()})"
        )

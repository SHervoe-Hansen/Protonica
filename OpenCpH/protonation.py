"""
protonation.py

Controls protonation states for titratable residues during constant-pH MD.
Applies charge changes to the OpenMM system when protonation states change.
"""

__author__ = "Stefan Hervø-Hansen"

from openmm import NonbondedForce
import numbers
import warnings


def _validate_int(value, label):
    """Raise ``TypeError`` unless ``value`` is an integer (Python or NumPy)."""
    if not isinstance(value, numbers.Integral):
        raise TypeError(
            f"{label} must be an integer, got {type(value).__name__}: {value!r}"
        )


class ProtonationController:
    """
    Controls protonation states for titratable residues.

    Responsible for updating OpenMM particle parameters when protonation states
    change. Parameter writes are batched: changing one or many sites triggers a
    single ``updateParametersInContext`` call, and a site's ``current_state`` is
    only advanced once that Context sync succeeds.

    Two families of state-setting methods, distinguished by how they treat a site
    already in its target state:

    * *Incremental* -- :meth:`setState`, :meth:`setStates` -- skip such sites.
      Use when this controller's bookkeeping is the source of truth.
    * *Authoritative* -- :meth:`setStateVector`, :meth:`pushCurrentState` -- write
      every site unconditionally. Use to (re)assert control over the Context when
      an external writer (the builder, or the NCMC switching protocol) may have
      changed parameters without going through this controller. The controller is
      **not** the only writer of the ``NonbondedForce``, so restores must force.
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

        # Fail loudly at construction if a site's initial current_state does not
        # index a real protonation state, rather than with an opaque IndexError
        # later during a parameter write.
        for i, site in enumerate(self.titration_sites):
            n_states = site.getNumStates()
            if n_states == 0:
                raise ValueError(
                    f"Titration site {i} (residue {site.residue_name}) has no "
                    f"protonation states."
                )
            if not (0 <= site.current_state < n_states):
                raise ValueError(
                    f"Titration site {i} (residue {site.residue_name}) has "
                    f"current_state {site.current_state!r} out of range for "
                    f"{n_states} state(s)."
                )

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def _site(self, site_index):
        """Return the titration site at ``site_index``, validating type and range."""
        _validate_int(site_index, "site_index")
        n = len(self.titration_sites)
        if not (0 <= site_index < n):
            raise ValueError(
                f"site_index {site_index!r} is out of range for {n} titration site(s)."
            )
        return self.titration_sites[site_index]

    @staticmethod
    def _checkStateIndex(site, state_index):
        """Validate type and range of ``state_index`` against ``site``'s states."""
        _validate_int(state_index, "state_index")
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
            site.current_state = int(new_state_index)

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
            is silent when ``False``.

        Notes
        -----
        Incremental: a no-op when the site is already in ``new_state_index``. To
        force the Context to match this controller's bookkeeping regardless (e.g.
        to restore after an external writer), use :meth:`setStateVector` or
        :meth:`pushCurrentState`.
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

        Incremental: sites already in their requested state are skipped.

        Parameters
        ----------
        mapping : dict of {int: int}
            ``{site_index: new_state_index}`` for the sites to change.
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
        Set every site to the state given by ``state_vector`` in a single Context
        update.

        Authoritative restore primitive: unlike the incremental
        :meth:`setState`/:meth:`setStates` (which skip a site already in its
        target state), this *always* writes every site and syncs the Context. It
        therefore reliably restores the Context even when this controller's
        bookkeeping has drifted from the actual Context parameters -- as on the
        NCMC reject path, where the switching protocol changes charges without
        advancing ``current_state``, so a skip-if-unchanged revert would silently
        leave the perturbed charges in place.

        Parameters
        ----------
        state_vector : sequence of int
            One state index per site, in site order. Must match the number of
            titration sites.
        """
        if len(state_vector) != len(self.titration_sites):
            raise ValueError(
                "Length of state_vector must match number of titration sites."
            )

        pending = []
        for site_index, new_state_index in enumerate(state_vector):
            site = self.titration_sites[site_index]
            self._checkStateIndex(site, new_state_index)
            self._writeStateParams(site, new_state_index)
            pending.append((site, new_state_index))
        self._commitPending(pending)

    def pushCurrentState(self):
        """
        Write every site's *current* protonation state into the Context.

        Unconditional and idempotent. Construction does not push the sites'
        initial states into the Context (it retains whatever charges the force
        was built with), so call this once after building to establish a
        consistent starting point. It is also the correct way to re-assert
        control after an external writer (e.g. the NCMC switching protocol) has
        changed Context parameters without going through this controller.
        """
        for site in self.titration_sites:
            self._writeStateParams(site, site.current_state)
        if self.titration_sites:
            self.nonbonded_force.updateParametersInContext(self.context)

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

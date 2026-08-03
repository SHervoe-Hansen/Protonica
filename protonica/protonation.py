"""
protonation.py: Provides the ProtonationController class to apply protonation-state
changes to an OpenMM system during constant-pH molecular dynamics (CpHMD) simulations.

This software is part of the Protonica project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi

Institution: The University of Osaka

Copyright (c) 2025 Stefan Hervø-Hansen, Nobuyuki Matubayasi.
All rights reserved.

License: MIT License
See the LICENSE file for details.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

For citation details, see the `CITATION` file in the root directory.
"""
__author__ = "Stefan Hervø-Hansen"

from openmm import NonbondedForce
import numbers
import warnings
from typing import Any, Dict, List, Sequence


def _validate_int(value: Any, label: str) -> None:
    """
    Validate that ``value`` is an integer.

    Parameters
    ----------
    value : Any
        The value to check.
    label : str
        Human-readable name of the argument, used in the error message.

    Raises
    ------
    TypeError
        If ``value`` is not an integer (a Python ``int`` or any
        ``numbers.Integral`` such as a NumPy integer). ``bool`` is rejected even
        though it subclasses ``int``, so ``True``/``False`` cannot slip through as
        a site or state index.
    """
    # bool subclasses int (and numbers.Integral), so reject it explicitly: setState(True, 0)
    # would otherwise resolve to site index 1 and silently mask a caller bug.
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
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

    When the parent simulation was built with ``use_parameter_offsets=True``, the writes are
    instead applied through its :class:`~protonica.offsets.ProtonationLambdas`
    (``Context.setParameter`` on the sites' global parameters), so no
    ``updateParametersInContext`` is issued and the ``NonbondedForce`` base parameters are never
    touched. The bookkeeping (advancing ``current_state``) is identical on both paths.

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
        """
        Bind the controller to a simulation and its titratable sites.

        Parameters
        ----------
        simulation : CpHSimulation
            The parent simulation. Its ``context``, ``system``, and (when present)
            ``nonbonded_force`` are used; the controller writes protonation-state
            parameter changes into this simulation's Context.
        titration_sites : list of TitrationSite
            The titratable residues to control. These objects are shared with the
            rest of the simulation, so ``current_state`` updates made here are
            visible everywhere.

        Raises
        ------
        RuntimeError
            If no ``NonbondedForce`` can be found in the system.
        ValueError
            If any site has no protonation states, or an initial ``current_state``
            that does not index one of its states.
        """
        self.context = simulation.context
        self.system = simulation.system

        self.titration_sites = titration_sites

        # Reuse the NonbondedForce the simulation already located (single source
        # of truth); fall back to a scan so the controller stays usable standalone.
        nonbonded_force = getattr(simulation, "nonbonded_force", None)
        if not isinstance(nonbonded_force, NonbondedForce):
            nonbonded_force = None
            for force in self.system.getForces():
                if isinstance(force, NonbondedForce):
                    nonbonded_force = force
                    break

        if nonbonded_force is None:
            raise RuntimeError("No NonbondedForce found in system.")

        self.nonbonded_force: NonbondedForce = nonbonded_force

        # When the parent simulation built with parameter offsets, drive protonation changes
        # through its ProtonationLambdas (Context.setParameter on global parameters) rather than
        # setParticleParameters + updateParametersInContext. ``None`` selects the direct-write path.
        self._lambdas = getattr(simulation, "_lambdas", None)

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
        """
        Return a titration site, validating the index type and range.

        Parameters
        ----------
        site_index : int
            Index of the titration site.

        Returns
        -------
        TitrationSite
            The site at ``site_index``.

        Raises
        ------
        TypeError
            If ``site_index`` is not an integer.
        ValueError
            If ``site_index`` is out of range.
        """
        _validate_int(site_index, "site_index")
        n = len(self.titration_sites)
        if not (0 <= site_index < n):
            raise ValueError(
                f"site_index {site_index!r} is out of range for {n} titration site(s)."
            )
        return self.titration_sites[site_index]

    @staticmethod
    def _checkStateIndex(site, state_index):
        """
        Validate a protonation-state index against a site.

        Parameters
        ----------
        site : TitrationSite
            The site whose states bound the valid range.
        state_index : int
            Candidate protonation-state index.

        Raises
        ------
        TypeError
            If ``state_index`` is not an integer.
        ValueError
            If ``state_index`` is out of range for ``site``.
        """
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
        """
        Return the number of titration sites.

        Returns
        -------
        int
            ``len(self.titration_sites)``.
        """
        return len(self.titration_sites)

    def getState(self, site_index: int) -> int:
        """
        Return the current protonation-state index of a site.

        Parameters
        ----------
        site_index : int
            Index of the titration site.

        Returns
        -------
        int
            The site's current protonation-state index.
        """
        return self._site(site_index).current_state

    def getStateVector(self) -> List[int]:
        """
        Return the current protonation-state index of every site.

        Returns
        -------
        list of int
            Current-state index per site, in site order.
        """
        return [site.current_state for site in self.titration_sites]

    def getResidueName(self, site_index):
        """
        Return the residue name of a site.

        Parameters
        ----------
        site_index : int
            Index of the titration site.

        Returns
        -------
        str
            The residue name (e.g. ``"AS4"``).
        """
        return self._site(site_index).residue_name

    def getResidueIndex(self, site_index):
        """
        Return the topology residue index of a site.

        Parameters
        ----------
        site_index : int
            Index of the titration site.

        Returns
        -------
        int
            The residue's index in the OpenMM topology.
        """
        return self._site(site_index).residue_index

    # ------------------------------------------------------------------
    # Parameter writing (internal)
    # ------------------------------------------------------------------

    def _writeStateParams(self, site_index, state_index):
        """
        Apply a state's nonbonded parameters for one site, without syncing the Context.

        On the direct-write path this writes the state's per-atom parameters (and its scaled 1-4
        exceptions) into the ``NonbondedForce``; the caller then batches
        ``updateParametersInContext`` and advances ``current_state``. On the parameter-offset path
        it sets the site's global parameters (:meth:`ProtonationLambdas.set_state`), which needs no
        Context sync and does not touch the force's base parameters.

        Parameters
        ----------
        site_index : int
            Index of the site to write.
        state_index : int
            Index of the protonation state whose parameters to apply.

        Raises
        ------
        RuntimeError
            (Direct-write path only) if any atom of the state has no topology index, i.e. the site
            was never bound to a system by the builder.

        Notes
        -----
        Only the target state's atoms are written. This is correct because the constant-pH model
        keeps a fixed atom set across all of a residue's states (dummy protons toggle charge, not
        topology); every state therefore fully specifies the parameters of every titratable atom.

        The state's scaled 1-4 exceptions are written alongside the particle parameters so the 1-4
        electrostatics/LJ track the charge change (see
        :func:`protonica.protonationbuilder.bindNonbondedExceptions`). ``exceptions`` is empty -- and
        this is a no-op -- when the site was never bound to a force or the system defines no such
        exceptions.
        """
        if self._lambdas is not None:
            self._lambdas.set_state(self.context, site_index, state_index)
            return

        site = self.titration_sites[site_index]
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
        for exc in state.exceptions:
            self.nonbonded_force.setExceptionParameters(
                exc.exception_index, exc.particle1, exc.particle2,
                exc.charge_product, exc.sigma, exc.epsilon
            )

    def _commitPending(self, pending):
        """
        Finalize a batch of already-written sites, then advance their bookkeeping.

        On the direct-write path this issues the single ``updateParametersInContext`` that flushes
        the batch's parameter writes into the Context. On the parameter-offset path the writes
        (:meth:`_writeStateParams` via ``set_state``) already took effect, so only the bookkeeping is
        advanced. ``current_state`` is updated last, so it always reflects what the Context holds.

        Parameters
        ----------
        pending : list of tuple of (int, int)
            ``(site_index, new_state_index)`` for each site written via
            :meth:`_writeStateParams` in this batch.
        """
        if not pending:
            return
        if self._lambdas is None:
            self.nonbonded_force.updateParametersInContext(self.context)
        for site_index, new_state_index in pending:
            self.titration_sites[site_index].current_state = int(new_state_index)

    # ------------------------------------------------------------------
    # State modification
    # ------------------------------------------------------------------

    def setState(self, site_index: int, new_state_index: int, strict: bool = True) -> None:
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
        force the Context to match this controller's bookkeeping regardless, use
        :meth:`setStateVector` or :meth:`pushCurrentState`.
        """
        site = self._site(site_index)
        self._checkStateIndex(site, new_state_index)

        if site.current_state == new_state_index:
            if strict:
                warnings.warn("Current state and new state are the same.", UserWarning)
            return

        self._writeStateParams(site_index, new_state_index)
        self._commitPending([(site_index, new_state_index)])

    def setStates(self, mapping: Dict[int, int]) -> None:
        """
        Switch a subset of sites in a single Context update.

        Incremental: sites already in their requested state are skipped.

        Parameters
        ----------
        mapping : dict of {int: int}
            ``{site_index: new_state_index}`` for the sites to change.
        """
        # Validate every (site, state) pair before writing any, so a bad index raises without having
        # mutated the NonbondedForce. Otherwise earlier sites' parameters would be written but never
        # committed, and the next successful write on any site would flush those stale charges.
        targets = []
        for site_index, new_state_index in mapping.items():
            site = self._site(site_index)
            self._checkStateIndex(site, new_state_index)
            targets.append((site_index, new_state_index))

        pending = []
        for site_index, new_state_index in targets:
            if self.titration_sites[site_index].current_state != new_state_index:
                self._writeStateParams(site_index, new_state_index)
                pending.append((site_index, new_state_index))
        self._commitPending(pending)

    def setStateVector(self, state_vector: Sequence[int]) -> None:
        """
        Set every site to the state given by ``state_vector`` in a single Context
        update.

        Authoritative restore. Always writes and syncs every site -- it does not
        skip sites already in their target state, the way the incremental
        :meth:`setState`/:meth:`setStates` do.

        This makes it the correct way to restore a snapshot (e.g. to revert a
        rejected move): it reverts the Context even when an external writer such as
        the NCMC protocol changed the charges without updating ``current_state``.

        Parameters
        ----------
        state_vector : sequence of int
            One state index per site, in site order. Must have exactly one entry
            per titration site.

        Raises
        ------
        ValueError
            If ``state_vector`` has a different length than the number of sites.
        """
        if len(state_vector) != len(self.titration_sites):
            raise ValueError(
                "Length of state_vector must match number of titration sites."
            )

        # Validate every state index before writing any (atomic restore): a bad index must not leave
        # earlier sites' parameters written into the force but uncommitted.
        targets = []
        for site_index, new_state_index in enumerate(state_vector):
            site = self.titration_sites[site_index]
            self._checkStateIndex(site, new_state_index)
            targets.append((site_index, new_state_index))

        pending = []
        for site_index, new_state_index in targets:
            self._writeStateParams(site_index, new_state_index)
            pending.append((site_index, new_state_index))
        self._commitPending(pending)

    def pushCurrentState(self) -> None:
        """
        Write every site's current protonation state into the Context.

        Unconditional and idempotent. Construction does not push the sites'
        initial states into the Context (it retains whatever charges the force was
        built with), so call this once after building to establish a consistent
        starting point. It is also the correct way to re-assert control after an
        external writer (e.g. the NCMC switching protocol) has changed Context
        parameters without going through this controller.
        """
        if self._lambdas is not None:
            self._lambdas.set_state_vector(
                self.context, [site.current_state for site in self.titration_sites])
            return
        for site_index, site in enumerate(self.titration_sites):
            self._writeStateParams(site_index, site.current_state)
        if self.titration_sites:
            self.nonbonded_force.updateParametersInContext(self.context)

    # ------------------------------------------------------------------
    # Observables
    # ------------------------------------------------------------------

    def getCharges(self, site_index):
        """
        Return the per-atom charges of a site in its current state.

        Parameters
        ----------
        site_index : int
            Index of the titration site.

        Returns
        -------
        list of float
            Partial charges, in the site's atom order.
        """
        site = self._site(site_index)
        state = site.protonation_states[site.current_state]
        return [atom.nonbonded_params.charge for atom in state.atoms]

    def getProtonCount(self, site_index):
        """
        Return the titratable-proton count of a site in its current state.

        Parameters
        ----------
        site_index : int
            Index of the titration site.

        Returns
        -------
        int
            Number of titratable protons in the site's current state.
        """
        site = self._site(site_index)
        return site.protonation_states[site.current_state].proton_count

    def getTotalProtons(self):
        """
        Return the summed titratable-proton count over all sites.

        Returns
        -------
        int
            Sum of every site's current-state proton count.
        """
        return sum(
            site.protonation_states[site.current_state].proton_count
            for site in self.titration_sites
        )

    def getTitratableCharge(self):
        """
        Return the summed partial charge over all titratable atoms in their
        current states.

        Returns
        -------
        float
            The summed titratable charge.

        Notes
        -----
        This is the titratable contribution only -- not the whole-system net
        charge -- but for a well-formed model it tracks the total charge change as
        sites (de)protonate, which makes it a convenient sanity observable.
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
        """
        Return the number of titration sites.

        Returns
        -------
        int
            ``len(self.titration_sites)``.
        """
        return len(self.titration_sites)

    def __repr__(self):
        """
        Return a concise summary of the controller and its current state vector.

        Returns
        -------
        str
            A string of the form
            ``ProtonationController(num_sites=..., states=[...])``.
        """
        return (
            f"{type(self).__name__}("
            f"num_sites={len(self.titration_sites)}, "
            f"states={self.getStateVector()})"
        )

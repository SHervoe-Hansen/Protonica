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
from typing import Any, Dict, List, Optional, Sequence

from .offsets import SITES_PARAMETER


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

    Responsible for putting a chosen protonation state into the Context. The change is applied
    through the simulation's :class:`~protonica.offsets.ProtonationLambdas` -- ``Context.setParameter``
    on the sites' global parameters -- so no ``updateParametersInContext`` is issued and the
    ``NonbondedForce`` base parameters are never touched. A site's ``current_state`` is advanced only
    after the write.

    Two families of state-setting methods, distinguished by how they treat a site
    already in its target state:

    * *Incremental* -- :meth:`setState`, :meth:`setStates` -- skip such sites.
      Use when this controller's bookkeeping is the source of truth.
    * *Authoritative* -- :meth:`setStateVector`, :meth:`pushCurrentState` -- write
      every site unconditionally. Use to (re)assert control over the Context when
      an external writer (the NCMC switching protocol) may have moved the globals
      without going through this controller. The controller is **not** the only writer
      of those globals, so restores must force.
    """

    def __init__(self, simulation, titration_sites):
        """
        Bind the controller to a simulation and its titratable sites.

        Parameters
        ----------
        simulation : CpHSimulation
            The parent simulation, supplying the ``context`` written to, the ``system``, and the
            ``_lambdas`` map (:class:`~protonica.offsets.ProtonationLambdas`) through which every
            protonation-state change is applied. Its ``nonbonded_force``, if present, is reused as
            this controller's handle rather than re-scanning for one; the controller never writes
            through it (state lives in the map's global parameters, not the force's base
            parameters), so it serves only as a public handle and a build-time sanity check.
        titration_sites : list of TitrationSite
            The titratable residues to control. These objects are shared with the
            rest of the simulation, so ``current_state`` updates made here are
            visible everywhere.

        Raises
        ------
        RuntimeError
            If no ``NonbondedForce`` can be found in the system.
        AttributeError
            If ``simulation`` carries no ``_lambdas`` map, which every ``CpHSimulation`` builds.
        ValueError
            If any site has no protonation states, or an initial ``current_state``
            that does not index one of its states.
        """
        self.context = simulation.context
        self.system = simulation.system

        self.titration_sites = titration_sites

        # Reuse the NonbondedForce the simulation already located (single source of truth); fall
        # back to a scan so the controller stays usable standalone. Nothing here writes through it
        # any more (see the class docstring: state changes go through the lambda map below), but a
        # system without one is malformed for constant-pH, so locating it stays a useful guard and
        # the handle itself is worth exposing.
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
        # Whether the force carries the number that says whose protonation states the Context holds
        # (CpHSimulation adds it; a force prepared by hand may not have it).
        self._identified = any(nonbonded_force.getGlobalParameterName(i) == SITES_PARAMETER
                               for i in range(nonbonded_force.getNumGlobalParameters()))

        # Protonation changes are applied through the simulation's ProtonationLambdas
        # (Context.setParameter on the sites' global parameters); CpHSimulation registers it on the
        # NonbondedForce before the Context is built. Report a missing map plainly: a stand-in
        # simulation object without one would otherwise fail later, at the first state write.
        try:
            self._lambdas = simulation._lambdas
        except AttributeError:
            raise AttributeError(
                f"{type(simulation).__name__} has no '_lambdas'; ProtonationController applies "
                f"every state change through a ProtonationLambdas map, which CpHSimulation builds "
                f"and registers before creating the Context."
            ) from None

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

        # The state vector this controller last put into the Context. A CpHSimulation builds its
        # Context on the sites' current states and then builds this controller, so the two agree
        # from the start. It tells a state changed here (a site's current_state edited by hand,
        # which the next push applies) from a Context changed from outside (a state or checkpoint
        # loaded straight into it), which the next push would silently undo: see
        # :meth:`getStatesSetOutside`.
        self._written: List[int] = [int(site.current_state) for site in self.titration_sites]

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
        Put one site into ``state_index`` by setting its global parameters, without advancing
        bookkeeping.

        Sets the site's parameter-offset globals (:meth:`ProtonationLambdas.set_state`), which needs
        no ``updateParametersInContext`` and does not touch the force's base parameters. The caller
        advances ``current_state`` afterwards (see :meth:`_commitPending`).

        Parameters
        ----------
        site_index : int
            Index of the site to write.
        state_index : int
            Index of the protonation state to apply.
        """
        self._lambdas.set_state(self.context, site_index, state_index)
        self._written[site_index] = int(state_index)

    def _commitPending(self, pending):
        """
        Advance the bookkeeping for a batch of already-written sites.

        The writes (:meth:`_writeStateParams` via ``set_state``) already took effect on the Context,
        so this only advances each site's ``current_state`` (done last, so it always reflects what
        the Context holds).

        Parameters
        ----------
        pending : list of tuple of (int, int)
            ``(site_index, new_state_index)`` for each site written via
            :meth:`_writeStateParams` in this batch.
        """
        for site_index, new_state_index in pending:
            self.titration_sites[site_index].current_state = int(new_state_index)
        if pending:
            self._ownStates()

    def _ownStates(self) -> None:
        """
        Say in the Context that the protonation states it holds are this simulation's.

        Whoever writes states through this controller makes them so. The number may be another
        simulation's: a file written for other sites of the same shape, loaded as it is with the
        base class's method. Left there, it would go into the next file this simulation saves,
        which this simulation would then refuse.
        """
        if self._identified:
            self.context.setParameter(SITES_PARAMETER, self._lambdas.identity())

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
        the NCMC protocol moved the globals without updating ``current_state``.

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
        Assert every site's current protonation state into the Context.

        Unconditional and idempotent: sets every site's global parameters to its ``current_state``
        vertex. Useful once after building to establish a consistent starting point, and to
        re-assert control after the NCMC switching protocol left the globals mid-switch.
        """
        states = [int(site.current_state) for site in self.titration_sites]
        self._lambdas.set_state_vector(self.context, states)
        self._ownStates()
        self._written = states

    # ------------------------------------------------------------------
    # Reading the Context back
    # ------------------------------------------------------------------

    def getContextStateVector(self) -> List[Optional[int]]:
        """
        Return the protonation state the Context holds for every site.

        Read from the sites' global parameters, not from the bookkeeping: the state whose vertex a
        site's globals sit on, or ``None`` for a site whose globals sit on none (part way through a
        switch, or in a lambda window of a calibration). It equals :meth:`getStateVector` except
        between a write to one side and the next synchronization: after ``current_state`` is edited
        by hand and before it is pushed, or after something is loaded straight into the Context.

        Returns
        -------
        list of (int or None)
            One entry per site, in site order.
        """
        parameters = self.context.getParameters()
        return self._lambdas.decode({name: parameters[name] for name in self._lambdas.names()})

    def getStatesSetOutside(self) -> Optional[List[int]]:
        """
        Return the states the Context holds if something other than this controller put them there.

        ``None`` in ordinary operation, when the Context holds what this controller last wrote, and
        also when the Context sits on no state at all (a lambda window, which whoever set it
        restores). Otherwise the Context's state vector: a state file or a checkpoint was loaded
        straight into the Context, or the Context was reinitialized, and the bookkeeping does not
        know. :meth:`pushCurrentState` would overwrite those states with the bookkeeping's and
        :meth:`pullCurrentState` adopts them; :meth:`~protonica.cphsimulation.CpHSimulation.runCpHMD`
        warns before it pushes.
        """
        held = self.getContextStateVector()
        if any(state is None for state in held) or held == self._written:
            return None
        return held

    def pullCurrentState(self) -> List[int]:
        """
        Make the bookkeeping what the Context holds: the inverse of :meth:`pushCurrentState`.

        For a Context whose protonation states were set without this controller, which is what
        loading a saved state or a checkpoint does. :meth:`CpHSimulation.loadState
        <protonica.cphsimulation.CpHSimulation.loadState>` and :meth:`CpHSimulation.loadCheckpoint
        <protonica.cphsimulation.CpHSimulation.loadCheckpoint>` call it; call it yourself after
        ``Context.setState()`` or ``Context.loadCheckpoint()``, which bypass them.

        Returns
        -------
        list of int
            The state of every site, now also each site's ``current_state``.

        Raises
        ------
        ValueError
            If a site's globals sit on none of its states, as they do part way through a switch or
            in a lambda window, or if what the Context holds was saved for other sites. Nothing is
            changed then.

        Notes
        -----
        Only the protonation states are taken over. A state or a checkpoint also carries the
        switching propagator's freeze mask and program variables, and loaded straight into the
        Context they replace this simulation's; ``CpHSimulation.loadState`` and ``loadCheckpoint``
        keep them.
        """
        held = self.getContextStateVector()
        parameters = self.context.getParameters()
        if (SITES_PARAMETER in parameters.keys()
                and parameters[SITES_PARAMETER] != self._lambdas.identity()):
            raise ValueError(
                "The Context holds the protonation states of other titration sites than this "
                "simulation's (what was loaded into it was saved for other residues, or for the same "
                "ones in another order), so its states would land on the wrong sites.")
        off = [index for index, state in enumerate(held) if state is None]
        if off:
            raise ValueError(
                "The Context holds no protonation state for "
                + "; ".join(
                    f"site {index} ({self.titration_sites[index].residue_name}, residue "
                    f"{self.titration_sites[index].residue_index}: "
                    + ", ".join(f"{name} = {parameters[name]:g}"
                                for name in self._lambdas.site_names(index)) + ")"
                    for index in off)
                + ". Its parameters sit between two states, as inside a switch or in a lambda window "
                  "of a calibration, so there is nothing to read back.")
        for site, state in zip(self.titration_sites, held):
            site.current_state = int(state)
        self._written = [int(state) for state in held]
        return list(self._written)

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

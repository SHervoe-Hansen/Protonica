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
from typing import Any, List, Optional, Sequence, Tuple

from .offsets import SITES_PARAMETER


def _validate_int(value: Any, label: str) -> None:
    """
    Check that ``value`` is an integer.

    Parameters
    ----------
    value : Any
        The value to check.
    label : str
        The name of the argument, for the error message.

    Raises
    ------
    TypeError
        If ``value`` is not an integer. A Python ``int`` and any other ``numbers.Integral``, such as
        a NumPy integer, is accepted. A ``bool`` is refused although it is a subclass of ``int``, so
        that ``True`` and ``False`` cannot be used as the index of a site or a state.
    """
    # bool is a subclass of int and is therefore refused explicitly. Otherwise setState(True, 0)
    # would change site 1, and the mistake of the caller would go unnoticed.
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(
            f"{label} must be an integer, got {type(value).__name__}: {value!r}"
        )


class ProtonationController:
    """
    Controls the protonation states of the titratable sites of a simulation.

    The controller writes protonation states into the Context. It uses the
    :class:`~protonica.offsets.ProtonationLambdas` of the simulation, which sets the global
    parameters of the sites with ``Context.setParameter``. There is no call of
    ``updateParametersInContext``, and the base parameters of the ``NonbondedForce`` never change.
    The ``currentState`` of a site is updated only after the write.

    The controller is not the only code that writes these global parameters. The NCMC switching
    protocol changes them as well, and a state can be loaded directly into the Context. Every method
    that sets states (:meth:`setState`, :meth:`setStateVector`, :meth:`pushCurrentState`) therefore
    writes all sites that it is given, even if the bookkeeping already has them in that state. It
    writes no other sites.
    """

    def __init__(self, simulation, titrationSites):
        """
        Connect the controller to a simulation and its titratable sites.

        Parameters
        ----------
        simulation : CpHSimulation
            The simulation to which the controller belongs. It provides the ``context``, the
            ``system`` and the ``_lambdas`` map (:class:`~protonica.offsets.ProtonationLambdas`),
            which applies every change of a protonation state. If the simulation has a
            ``nonbondedForce``, this force is used, and the System is not searched for one. The
            controller never writes to the force, because the states are in the global parameters of
            the map and not in the base parameters of the force. The force only serves as a public
            attribute and as a check of the System at construction.
        titrationSites : list of TitrationSite
            The titratable sites to control. These objects are shared with the rest of the
            simulation, so a change of their ``currentState`` is visible everywhere.

        Raises
        ------
        RuntimeError
            If the System has no ``NonbondedForce``.
        AttributeError
            If ``simulation`` has no ``_lambdas`` map. Every ``CpHSimulation`` creates one.
        ValueError
            If a site has no protonation states, or if its initial ``currentState`` is not the index
            of one of its states.
        """
        self.context = simulation.context
        self.system = simulation.system

        self.titrationSites = titrationSites

        # Use the NonbondedForce that the simulation has already found. Without one, search the
        # System for it, so that the controller can also be used on its own. Nothing is written to
        # this force, because all changes go through the lambda map below. A System without this
        # force cannot be used for constant pH, so finding it is still a useful check. The force is
        # also made available as a public attribute.
        nonbondedForce = getattr(simulation, "nonbondedForce", None)
        if not isinstance(nonbondedForce, NonbondedForce):
            nonbondedForce = None
            for force in self.system.getForces():
                if isinstance(force, NonbondedForce):
                    nonbondedForce = force
                    break

        if nonbondedForce is None:
            raise RuntimeError("No NonbondedForce found in system.")

        self.nonbondedForce: NonbondedForce = nonbondedForce
        # Whether the force has the parameter that identifies the sites whose states are in the
        # Context. CpHSimulation adds this parameter, but a force from another source may not have
        # it.
        self._identified = any(nonbondedForce.getGlobalParameterName(i) == SITES_PARAMETER
                               for i in range(nonbondedForce.getNumGlobalParameters()))

        # All changes go through the ProtonationLambdas of the simulation, which sets the global
        # parameters of the sites with Context.setParameter. CpHSimulation registers it on the
        # NonbondedForce before the Context is created. A missing map is reported here. Otherwise an
        # object that stands in for the simulation would fail only later, at the first write of a
        # state.
        try:
            self._lambdas = simulation._lambdas
        except AttributeError:
            raise AttributeError(
                f"{type(simulation).__name__} has no '_lambdas'. ProtonationController changes the states through "
                "a ProtonationLambdas map, which CpHSimulation creates and registers before it creates the "
                "Context."
            ) from None

        # Raise a clear error here if the initial currentState of a site is not the index of one of
        # its states. Otherwise the first write of the parameters would fail with an IndexError that
        # explains nothing.
        for i, site in enumerate(self.titrationSites):
            n_states = site.getNumStates()
            if n_states == 0:
                raise ValueError(
                    f"Titration site {i} (residue {site.residueName}) has no "
                    f"protonation states."
                )
            if not (0 <= site.currentState < n_states):
                raise ValueError(
                    f"Titration site {i} (residue {site.residueName}) has "
                    f"currentState {site.currentState!r} out of range for "
                    f"{n_states} state(s)."
                )

        # The states that this controller wrote last into the Context. A CpHSimulation creates its
        # Context with the current states of the sites and then creates this controller, so the two
        # agree from the start. With this list, two kinds of changes can be distinguished. If a
        # script has changed the currentState of a site, the next push applies the change. If a
        # state or checkpoint was loaded directly into the Context, the next push would undo this
        # without a message (see :meth:`getStatesSetOutside`).
        self._written: List[int] = [int(site.currentState) for site in self.titrationSites]

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def _site(self, siteIndex):
        """
        Return a titration site, after a check of the type and range of its index.

        Parameters
        ----------
        siteIndex : int
            Index of the titration site.

        Returns
        -------
        TitrationSite
            The site at ``siteIndex``.

        Raises
        ------
        TypeError
            If ``siteIndex`` is not an integer.
        ValueError
            If ``siteIndex`` is out of range.
        """
        _validate_int(siteIndex, "siteIndex")
        n = len(self.titrationSites)
        if not (0 <= siteIndex < n):
            raise ValueError(
                f"siteIndex {siteIndex!r} is out of range for {n} titration site(s)."
            )
        return self.titrationSites[siteIndex]

    @staticmethod
    def _checkStateIndex(site, stateIndex):
        """
        Check the index of a protonation state of a site.

        Parameters
        ----------
        site : TitrationSite
            The site. Its number of states gives the valid range.
        stateIndex : int
            The index to check.

        Raises
        ------
        TypeError
            If ``stateIndex`` is not an integer.
        ValueError
            If ``stateIndex`` is out of range for ``site``.
        """
        _validate_int(stateIndex, "stateIndex")
        n = site.getNumStates()
        if not (0 <= stateIndex < n):
            raise ValueError(
                f"stateIndex {stateIndex!r} is out of range for residue "
                f"{site.residueName} with {n} protonation state(s)."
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
            ``len(self.titrationSites)``.
        """
        return len(self.titrationSites)

    def getState(self, siteIndex: int) -> int:
        """
        Return the index of the current protonation state of a site.

        Parameters
        ----------
        siteIndex : int
            Index of the titration site.

        Returns
        -------
        int
            The index of the current state.
        """
        return self._site(siteIndex).currentState

    def getStateVector(self) -> List[int]:
        """
        Return the index of the current protonation state of every site.

        Returns
        -------
        list of int
            One index for each site, in the order of the sites.
        """
        return [site.currentState for site in self.titrationSites]

    def getResidueName(self, siteIndex):
        """
        Return the residue name of a site.

        Parameters
        ----------
        siteIndex : int
            Index of the titration site.

        Returns
        -------
        str
            The residue name, such as ``"AS4"``.
        """
        return self._site(siteIndex).residueName

    def getResidueIndex(self, siteIndex):
        """
        Return the index of the residue of a site in the topology.

        Parameters
        ----------
        siteIndex : int
            Index of the titration site.

        Returns
        -------
        int
            The index of the residue in the OpenMM topology.
        """
        return self._site(siteIndex).residueIndex

    # ------------------------------------------------------------------
    # Writing parameters (internal)
    # ------------------------------------------------------------------

    def _writeStateParams(self, siteIndex, stateIndex):
        """
        Write the state ``stateIndex`` of one site into the Context, without updating the
        bookkeeping.

        This sets the global parameters that control the parameter offsets of the site
        (:meth:`ProtonationLambdas.setState`). It does not need ``updateParametersInContext`` and
        does not change the base parameters of the force. The caller updates ``currentState``
        afterwards (see :meth:`_setStates`).

        Parameters
        ----------
        siteIndex : int
            Index of the site to write.
        stateIndex : int
            Index of the protonation state to write.
        """
        self._lambdas.setState(self.context, siteIndex, stateIndex)
        self._written[siteIndex] = int(stateIndex)

    def _setStates(self, targets: Sequence[Tuple[int, int]]) -> None:
        """
        Set the states of several sites, given as pairs ``(siteIndex, newStateIndex)``.

        All pairs are checked before the first one is written. A wrong index therefore leaves the
        Context and the bookkeeping unchanged. The ``currentState`` of the sites is updated after
        the writes.
        """
        for siteIndex, newStateIndex in targets:
            self._checkStateIndex(self._site(siteIndex), newStateIndex)
        for siteIndex, newStateIndex in targets:
            self._writeStateParams(siteIndex, newStateIndex)
        for siteIndex, newStateIndex in targets:
            self.titrationSites[siteIndex].currentState = int(newStateIndex)
        self._ownStates()

    def _ownStates(self) -> None:
        """
        Mark the states in the Context as those of this simulation, once every site is in one of
        them.

        A global parameter of the Context contains a number that identifies the sites. This can be
        the number of another simulation, if its file was loaded with the method of the base class
        and its sites have the same numbers of states. The number must be replaced after the states
        have been written. Otherwise it would go into the next file that this simulation saves, and
        this simulation would then refuse that file. It must not be replaced while a site still has
        a state from the other file, because that state would then pass as one of this simulation.
        """
        if not self._identified:
            return
        own = self._lambdas.identity()
        if self.context.getParameter(SITES_PARAMETER) != own and self.getContextStateVector() == self._written:
            self.context.setParameter(SITES_PARAMETER, own)

    # ------------------------------------------------------------------
    # Changing the states
    # ------------------------------------------------------------------

    def setState(self, siteIndex: int, newStateIndex: int) -> None:
        """
        Set the protonation state of one site, in the bookkeeping and in the Context.

        Parameters
        ----------
        siteIndex : int
            Index of the titration site to change.
        newStateIndex : int
            Index of its new protonation state.
        """
        self._setStates([(siteIndex, newStateIndex)])

    def setStateVector(self, stateVector: Sequence[int]) -> None:
        """
        Set the protonation state of every site.

        This method can restore earlier states, for example after a rejected move. It also resets
        the Context if other code, such as the NCMC protocol, has changed the global parameters
        without updating ``currentState``.

        Parameters
        ----------
        stateVector : sequence of int
            The index of a state for every titration site, in the order of the sites.

        Raises
        ------
        ValueError
            If the length of ``stateVector`` is not the number of sites.
        """
        if len(stateVector) != len(self.titrationSites):
            raise ValueError(
                "The length of stateVector must be the number of titration sites."
            )

        self._setStates(list(enumerate(stateVector)))

    def pushCurrentState(self) -> None:
        """
        Write the current protonation state of every site into the Context.

        The global parameters of every site are always set to the values for its ``currentState``,
        even if they already have these values. The method is useful after the construction, to
        start from a consistent state. It is also useful after the NCMC switching protocol has left
        the parameters in the middle of a switch.
        """
        states = [int(site.currentState) for site in self.titrationSites]
        self._lambdas.setStateVector(self.context, states)
        self._written = states
        self._ownStates()

    # ------------------------------------------------------------------
    # Reading the states from the Context
    # ------------------------------------------------------------------

    def getContextStateVector(self) -> List[Optional[int]]:
        """
        Return the protonation state of every site as it is in the Context.

        The states are read from the global parameters of the sites and not from the bookkeeping. A
        site gets ``None`` if its parameters do not belong to any of its states. This is the case
        during a switch and in a lambda window of a calibration. The result is normally the same as
        that of :meth:`getStateVector`. It differs if a script has changed the ``currentState`` of a
        site and the change was not pushed yet, or if something was loaded directly into the
        Context.

        Returns
        -------
        list of (int or None)
            One entry for each site, in the order of the sites.
        """
        parameters = self.context.getParameters()
        return self._lambdas.decode({name: parameters[name] for name in self._lambdas.names()})

    def getStatesSetOutside(self) -> Optional[List[int]]:
        """
        Return the states in the Context if something other than this controller has written them.

        The result is normally ``None``, because the Context contains the states that this
        controller wrote last. It is also ``None`` if a site is in none of its states. This happens
        in a lambda window, and the code that has set the window also restores the states.

        In all other cases the result is the list of the states in the Context. A state file or a
        checkpoint was then loaded directly into the Context, or the Context was reinitialized, and
        the bookkeeping does not know this. :meth:`pushCurrentState` would overwrite these states
        with those of the bookkeeping, and :meth:`pullCurrentState` takes them over. The methods
        :meth:`~protonica.cphsimulation.CpHSimulation.run` and
        :meth:`~protonica.cphsimulation.CpHSimulation.titrate` give a warning before they push.
        """
        held = self.getContextStateVector()
        if any(state is None for state in held) or held == self._written:
            return None
        return held

    def pullCurrentState(self) -> List[int]:
        """
        Take over the protonation states from the Context into the bookkeeping.

        This is the inverse of :meth:`pushCurrentState`. It is needed if the protonation states of
        the Context were set without this controller, as happens when a saved state or a checkpoint
        is loaded. The methods :meth:`CpHSimulation.loadState
        <protonica.cphsimulation.CpHSimulation.loadState>` and :meth:`CpHSimulation.loadCheckpoint
        <protonica.cphsimulation.CpHSimulation.loadCheckpoint>` call it. ``Context.setState()`` and
        ``Context.loadCheckpoint()`` do not, so the user has to call it after them.

        Returns
        -------
        list of int
            The state of every site, which is now also its ``currentState``.

        Raises
        ------
        ValueError
            If the global parameters of a site do not belong to any of its states, as during a
            switch or in a lambda window. The error is also raised if the states in the Context were
            saved for other sites. Nothing is changed in these cases.

        Notes
        -----
        Only the protonation states are taken over. A state or a checkpoint also contains the freeze
        mask and the program variables of the switching propagator. If it is loaded directly into
        the Context, these replace the values of this simulation. ``CpHSimulation.loadState`` and
        ``loadCheckpoint`` keep the values of the simulation.
        """
        held = self.getContextStateVector()
        parameters = self.context.getParameters()
        if (SITES_PARAMETER in parameters.keys()
                and parameters[SITES_PARAMETER] != self._lambdas.identity()):
            raise ValueError(
                "The Context has the protonation states of other titration sites than those of this simulation. "
                "The data that was loaded into it was saved for other residues, or for the same residues in "
                "another order, so the states would be assigned to the wrong sites.")
        off = [index for index, state in enumerate(held) if state is None]
        if off:
            raise ValueError(
                "The Context has no protonation state for " + " and ".join(
                    f"site {index}, {self.titrationSites[index].label} ("
                    + ", ".join(f"{name} = {parameters[name]:g}" for name in self._lambdas.siteNames(index))
                    + ")" for index in off)
                + ". Its parameters are between two states, as during a switch or in a lambda window of a "
                "calibration, so no state can be read.")
        for site, state in zip(self.titrationSites, held):
            site.currentState = int(state)
        self._written = [int(state) for state in held]
        return list(self._written)

    # ------------------------------------------------------------------
    # Observables
    # ------------------------------------------------------------------

    def getCharges(self, siteIndex):
        """
        Return the charges of the atoms of a site in its current state.

        Parameters
        ----------
        siteIndex : int
            Index of the titration site.

        Returns
        -------
        list of float
            The partial charges, in the order of the atoms of the site.
        """
        site = self._site(siteIndex)
        state = site.protonationStates[site.currentState]
        return [atom.nonbondedParams.charge for atom in state.atoms]

    def getProtonCount(self, siteIndex):
        """
        Return the number of titratable protons of a site in its current state.

        Parameters
        ----------
        siteIndex : int
            Index of the titration site.

        Returns
        -------
        int
            The number of titratable protons.
        """
        site = self._site(siteIndex)
        return site.protonationStates[site.currentState].protonCount

    def getTotalProtons(self):
        """
        Return the number of titratable protons of all sites together.

        Returns
        -------
        int
            The sum over all sites in their current states.
        """
        return sum(
            site.protonationStates[site.currentState].protonCount
            for site in self.titrationSites
        )

    def getTitratableCharge(self):
        """
        Return the sum of the partial charges of all titratable atoms in their current states.

        Returns
        -------
        float
            The sum of the charges.

        Notes
        -----
        This is only the contribution of the titratable sites and not the net charge of the whole
        system. In a correct model it changes by the same amount as the total charge when sites are
        protonated or deprotonated. It is therefore a convenient check.
        """
        total = 0.0
        for site in self.titrationSites:
            state = site.protonationStates[site.currentState]
            total += sum(atom.nonbondedParams.charge for atom in state.atoms)
        return total

    # ------------------------------------------------------------------
    # Special methods
    # ------------------------------------------------------------------

    def __len__(self):
        """
        Return the number of titration sites.

        Returns
        -------
        int
            ``len(self.titrationSites)``.
        """
        return len(self.titrationSites)

    def __repr__(self):
        """
        Return a short summary of the controller and the current states of its sites.

        Returns
        -------
        str
            A string of the form ``ProtonationController(num_sites=..., states=[...])``.
        """
        return (
            f"{type(self).__name__}("
            f"num_sites={len(self.titrationSites)}, "
            f"states={self.getStateVector()})"
        )

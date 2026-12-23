"""
offsets.py: Drive protonation-state switches through OpenMM ``NonbondedForce`` parameter
offsets and global parameters, instead of per-step ``setParticleParameters`` +
``updateParametersInContext``.

Each titratable site is given one global parameter per *extra* protonation state (a site with
``M`` states gets ``M - 1`` globals). With the site's base parameters set to a chosen reference
state ``r``, and each global ``lambda_s`` carrying the offset ``state_s - state_r`` on every
changing particle and 1-4 exception, the site's states become the vertices of a simplex in that
global space: the reference is all globals zero, and state ``s`` is ``lambda_s = 1`` with the
rest zero. Because a particle's effective parameters are an affine function of the globals, a
straight line in global space is exact linear interpolation of the parameters with the endpoints
reproduced exactly, so an NCMC switch between any two states is a walk along the edge joining
their vertices. All offsets are fixed at build time; switching only calls
``Context.setParameter``. The full rationale, including why the delivery is exact and what the
scheme does and does not carry, is in the "Delivering the switch: parameter offsets" page of the
theory documentation (``docs/theory/parameter-offsets.md``).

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

import hashlib
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import openmm as mm

from .titration_data import NonBondedParams, TitrationSite

# An offset whose every component is below this magnitude is not registered: a particle or
# exception that does not change between the reference state and state ``s`` needs no coupling to
# state ``s``'s global parameter. Purely an optimization; correctness does not depend on it.
_MIN_OFFSET_SCALE = 1e-12

#: What every global parameter of a :class:`ProtonationLambdas` map is named after: the prefix,
#: then the site index and the state index. A saved state or checkpoint carries the globals under
#: these names, which is how one written for other titration sites is told apart.
GLOBAL_PREFIX = "protonica_lambda_"

#: The global parameter under which a simulation stores :meth:`ProtonationLambdas.identity`, the
#: number that says which sites its protonation globals belong to.
SITES_PARAMETER = "protonica_sites"


class ProtonationLambdas:
    """
    Map each titratable site's protonation states onto ``NonbondedForce`` global parameters.

    One instance owns every global parameter and parameter offset used to switch protonation
    states, and is the only object that touches the offset API. It is used in two phases:

    * **Build time** -- :meth:`register` is called once on the system's ``NonbondedForce``
      *before* the ``Context`` is created. It sets each site's base parameters to its reference
      state and adds the globals and offsets.
    * **Run time** -- :meth:`setState`, :meth:`setStateVector`, and :meth:`interpolated`
      select or interpolate states purely by returning/setting global-parameter values, which
      the caller pushes with ``Context.setParameter`` (cheap; no ``updateParametersInContext``).

    Parameters
    ----------
    titrationSites : sequence of TitrationSite
        The titratable residues, with their protonation states already bound to topology atom
        indices (``Atom.index`` set) and, if the system defines scaled 1-4 exceptions, their
        per-state :class:`~protonica.titration_data.ExceptionParams` populated (by
        :func:`~protonica.nonbondedexceptions.bindNonbondedExceptions`).
    referenceStateIndex : int, default=0
        Index of the state used as the affine base for every site. The choice is arbitrary for
        correctness (every state is reproduced exactly regardless); state 0 is the natural
        default and, for the carboxylates, is the fully deprotonated form.
    """

    def __init__(self, titrationSites: Sequence[TitrationSite],
                 referenceStateIndex: int = 0) -> None:
        self.titrationSites = list(titrationSites)
        self.referenceStateIndex = int(referenceStateIndex)
        self._registered = False
        # Per site: {stateIndex: global_parameter_name} for every NON-reference state.
        self._names: List[Dict[int, str]] = []
        for siteIndex, site in enumerate(self.titrationSites):
            ref = self._reference_index(site)
            self._names.append({
                stateIndex: self._global_name(siteIndex, stateIndex)
                for stateIndex in range(len(site.protonationStates))
                if stateIndex != ref
            })

    # ------------------------------------------------------------------ naming / reference

    def _reference_index(self, site: TitrationSite) -> int:
        """Reference-state index for a site, clamped to a valid state (0 if out of range)."""
        n = len(site.protonationStates)
        if 0 <= self.referenceStateIndex < n:
            return self.referenceStateIndex
        return 0

    @staticmethod
    def _global_name(siteIndex: int, stateIndex: int) -> str:
        return f"{GLOBAL_PREFIX}{siteIndex}_{stateIndex}"

    def globalName(self, siteIndex: int, stateIndex: int) -> str:
        """
        Return the global-parameter name that selects a (non-reference) state of a site.

        Raises
        ------
        KeyError
            If ``stateIndex`` is the site's reference state, which has no global parameter
            (it is selected by setting all of the site's globals to zero).
        """
        try:
            return self._names[siteIndex][stateIndex]
        except KeyError:
            raise KeyError(
                f"State {stateIndex} of site {siteIndex} is the reference state and has no "
                f"global parameter (it is selected by setting the site's globals to zero).")

    def names(self) -> List[str]:
        """Return every global-parameter name owned by this map, across all sites."""
        return [name for siteNames in self._names for name in siteNames.values()]

    def siteNames(self, siteIndex: int) -> List[str]:
        """
        Return the global-parameter names owned by one site.

        Empty for a single-state site (which needs no global). Setting all of them to zero selects
        that site's reference state, which is also the setting under which the force's *base*
        parameters are the ones the ``Context`` evaluates; a fresh Context built from the System
        starts there unless the defaults say otherwise.
        """
        return list(self._names[siteIndex].values())

    # ------------------------------------------------------------------ build-time registration

    def register(self, nonbondedForce: mm.NonbondedForce) -> None:
        """
        Set base parameters to the reference state and add the globals and offsets.

        Must be called exactly once, on the system's ``NonbondedForce``, *before* the
        ``Context`` is created (adding globals or offsets to a live ``Context`` is not
        supported by OpenMM). For each site this (1) writes the reference state's parameters as
        the force's base per-particle and per-exception parameters, (2) adds one global
        parameter per non-reference state, defaulting to the value that selects the site's
        current state, and (3) adds the ``state_s - state_r`` offsets on every changing
        particle and switchable 1-4 exception. Because every switchable exception ends up
        carrying an offset, it stays in the non-excluded partition even when its reference-state
        value is zero, so no separate partition seeding is required.

        Parameters
        ----------
        nonbondedForce : openmm.NonbondedForce
            The force to register globals and offsets on (the same instance that will be in the
            ``System`` when the ``Context`` is built).

        Raises
        ------
        RuntimeError
            If called more than once.
        ValueError
            If ``nonbondedForce`` already carries this map's global parameters (see below), or a
            site's atom has no topology index, or a state omits an atom present in the reference
            state, or the exception ordering differs between a site's states.

        Notes
        -----
        The names are checked against the force up front because OpenMM accepts duplicate global
        parameter names silently. Registering twice on one force (which happens when the same
        ``System`` is handed to two ``CpHSimulation`` builds) would therefore leave it quietly
        carrying two copies of every global and offset. Build each simulation from its own
        ``System``, deep-copying or re-deserializing it if necessary.
        """
        if self._registered:
            raise RuntimeError("ProtonationLambdas.register has already been called.")

        # Checked before anything is added, so a rejected call leaves the force untouched.
        existing = {nonbondedForce.getGlobalParameterName(i)
                    for i in range(nonbondedForce.getNumGlobalParameters())}
        clashes = sorted(set(self.names()) & existing)
        if clashes:
            raise ValueError(
                f"The NonbondedForce already defines {len(clashes)} of this map's global "
                f"parameters (e.g. {clashes[0]!r}), so parameter offsets have already been "
                f"registered on it. Each CpHSimulation needs its own System; deep-copy or "
                f"re-deserialize it rather than sharing one across builds."
            )

        for siteIndex, site in enumerate(self.titrationSites):
            states = site.protonationStates
            if not states:
                continue
            ref_index = self._reference_index(site)
            ref_state = states[ref_index]
            ref_atoms = self._atoms_by_index(ref_state, siteIndex)

            # 1. Base per-particle parameters := reference state, so that "all globals zero"
            #    reproduces the reference exactly.
            for index, ref_nb in ref_atoms.items():
                nonbondedForce.setParticleParameters(
                    index, ref_nb.charge, ref_nb.sigma, ref_nb.epsilon)

            # 2. Base 1-4 exception parameters := reference state. The offsets added in (3) keep
            #    each switchable exception non-excluded even when this base is zero.
            for exc in ref_state.exceptions:
                nonbondedForce.setExceptionParameters(
                    exc.exceptionIndex, exc.particle1, exc.particle2,
                    exc.chargeProduct, exc.sigma, exc.epsilon)

            # 3. One global per non-reference state, carrying the state - reference offsets.
            for stateIndex, state in enumerate(states):
                if stateIndex == ref_index:
                    continue
                name = self._names[siteIndex][stateIndex]
                default = 1.0 if site.currentState == stateIndex else 0.0
                nonbondedForce.addGlobalParameter(name, default)

                state_atoms = self._atoms_by_index(state, siteIndex)
                for index, ref_nb in ref_atoms.items():
                    if index not in state_atoms:
                        raise ValueError(
                            f"Atom index {index} is present in the reference state of site "
                            f"{siteIndex} but missing from state {stateIndex}; every state of "
                            f"a site must describe the same atoms.")
                    tgt_nb = state_atoms[index]
                    d_charge = tgt_nb.charge - ref_nb.charge
                    d_sigma = tgt_nb.sigma - ref_nb.sigma
                    d_epsilon = tgt_nb.epsilon - ref_nb.epsilon
                    if (abs(d_charge) > _MIN_OFFSET_SCALE or abs(d_sigma) > _MIN_OFFSET_SCALE
                            or abs(d_epsilon) > _MIN_OFFSET_SCALE):
                        nonbondedForce.addParticleParameterOffset(
                            name, index, d_charge, d_sigma, d_epsilon)

                for position, exc in enumerate(state.exceptions):
                    ref_exc = ref_state.exceptions[position]
                    if exc.exceptionIndex != ref_exc.exceptionIndex:
                        raise ValueError(
                            f"Exception ordering differs between states of site {siteIndex}; "
                            f"bindNonbondedExceptions keeps a site's states aligned.")
                    d_charge = exc.chargeProduct - ref_exc.chargeProduct
                    d_sigma = exc.sigma - ref_exc.sigma
                    d_epsilon = exc.epsilon - ref_exc.epsilon
                    if (abs(d_charge) > _MIN_OFFSET_SCALE or abs(d_sigma) > _MIN_OFFSET_SCALE
                            or abs(d_epsilon) > _MIN_OFFSET_SCALE):
                        nonbondedForce.addExceptionParameterOffset(
                            name, exc.exceptionIndex, d_charge, d_sigma, d_epsilon)

        self._registered = True

    # ------------------------------------------------------------------ run-time driving

    def vertex(self, siteIndex: int, stateIndex: int) -> Dict[str, float]:
        """
        Return the global-parameter values that select one state of a site (a simplex vertex).

        The reference state maps to every one of the site's globals at ``0.0``; a non-reference
        state ``s`` maps to ``lambda_s = 1.0`` with the site's other globals at ``0.0``.

        Raises
        ------
        IndexError
            If ``stateIndex`` is not a valid state of the site.
        """
        n_states = len(self.titrationSites[siteIndex].protonationStates)
        if not 0 <= stateIndex < n_states:
            raise IndexError(
                f"stateIndex {stateIndex} out of range for site {siteIndex} "
                f"(has {n_states} states).")
        siteNames = self._names[siteIndex]
        values = {name: 0.0 for name in siteNames.values()}
        if stateIndex in siteNames:            # non-reference: raise its own lambda to 1
            values[siteNames[stateIndex]] = 1.0
        return values

    def setState(self, context: mm.Context, siteIndex: int, stateIndex: int) -> None:
        """Select a discrete state of one site by setting its global parameters on ``context``."""
        for name, value in self.vertex(siteIndex, stateIndex).items():
            context.setParameter(name, value)

    def setStateVector(self, context: mm.Context, stateVector: Sequence[int]) -> None:
        """
        Select a discrete state for every site (authoritative; used to assert or revert states).

        Raises
        ------
        ValueError
            If ``stateVector`` does not have one entry per site.
        """
        if len(stateVector) != len(self.titrationSites):
            raise ValueError(
                f"stateVector has {len(stateVector)} entries but there are "
                f"{len(self.titrationSites)} sites.")
        for siteIndex, stateIndex in enumerate(stateVector):
            self.setState(context, siteIndex, int(stateIndex))

    def identity(self) -> float:
        """
        Return a number that identifies the sites of this map: which residues they are, in which
        order, on which atoms, and which state of each is which.

        The globals are named by position (``protonica_lambda_<site>_<state>``), so two sets of
        sites of the same shape have the same names: two acids, listed in either order, or a
        histidine whose two tautomers were listed the other way round. Stored in the Context
        beside the globals (under :data:`SITES_PARAMETER`), this number travels with every saved
        state and checkpoint and tells such a file apart. It is an integer below 2**48, exact as a
        parameter value.

        A state is described by its proton count and by which of its atoms carry no charge, the
        protons that are not there, and not by the charges themselves: sites built from a force
        field whose charges were refitted are the same sites. The order in which a site lists its
        atoms does not enter either.
        """
        def number(value):                  # one spelling for an int, whatever type it came as
            return None if value is None else int(value)

        described = []
        for site in self.titrationSites:
            indices = [number(index) for index in site.getAtomIndices()]
            states = [(number(state.protonCount),
                       tuple(sorted(str(atom.name) for atom in state.atoms
                                    if atom.nonbondedParams.charge == 0.0)))
                      for state in site.protonationStates]
            described.append((number(site.residueIndex), str(site.residueName),
                              tuple(sorted(indices, key=lambda index: (index is None, index or 0))),
                              tuple(states)))
        return float(int(hashlib.sha256(repr(described).encode("utf-8")).hexdigest()[:12], 16))

    def decode(self, values: Mapping[str, float]) -> List[Optional[int]]:
        """
        Return the state of every site that a set of global-parameter values selects.

        The inverse of :meth:`vertex`, site by site. ``values`` maps this map's global names to
        their values: a Context's parameters, or those stored in a saved state. A site whose globals
        sit on the vertex of one of its states decodes to that state's index, and a site whose
        globals sit anywhere else (part way along an edge, as inside a switch or a lambda window)
        decodes to ``None``. The comparison is exact: every write that selects a state stores 0.0 or
        1.0, and a state file or a checkpoint returns them bit for bit. A site with one state owns no
        global and decodes to that state.

        Raises
        ------
        KeyError
            If ``values`` lacks one of this map's globals.
        """
        states: List[Optional[int]] = []
        for siteIndex, site in enumerate(self.titrationSites):
            held = {name: float(values[name]) for name in self._names[siteIndex].values()}
            states.append(next(
                (stateIndex for stateIndex in range(len(site.protonationStates))
                 if self.vertex(siteIndex, stateIndex) == held), None))
        return states

    def edge(self, siteIndex: int, fromState: int,
             toState: int) -> Dict[str, Tuple[float, float]]:
        """
        Return the ``fromState -> toState`` edge as ``{globalName: (start, delta)}``.

        The walk along the edge is affine in the protocol coordinate,
        ``value(lam) = start + lam * delta``, with ``start`` the ``fromState`` vertex and
        ``delta`` the step to the ``toState`` vertex. Because the vertices are the simplex
        corners, ``start`` is 0 or 1 and ``delta`` is -1, 0, or +1, so ``lam = 1`` reproduces the
        target vertex *exactly* in floating point.

        This is the form the NCMC switch needs when it is driven inside the propagator
        (:func:`protonica.integrator.createCpHMDIntegrator` with ``titrationSites``): the two
        coefficients are written to the integrator once per move, and its ``addComputeGlobal`` step
        rebuilds ``value(lam)`` on every segment without crossing back into Python.
        :meth:`interpolated` is the same expression evaluated on the host.

        Raises
        ------
        IndexError
            If either state index is not a valid state of the site.
        """
        start = self.vertex(siteIndex, fromState)
        end = self.vertex(siteIndex, toState)
        return {name: (start[name], end[name] - start[name]) for name in start}

    def interpolated(self, siteIndex: int, fromState: int, toState: int,
                     lam: float) -> Dict[str, float]:
        """
        Return the site's global values a fraction ``lam`` along the ``fromState -> toState`` edge.

        ``lam = 0`` gives the ``fromState`` vertex and ``lam = 1`` the ``toState`` vertex; in
        between, each global is the linear blend of the two vertices. Feeding these to
        ``Context.setParameter`` interpolates the site's parameters exactly linearly.

        Evaluated as ``start + lam * delta`` from :meth:`edge`, which is the expression the
        on-device switch computes, so the two delivery paths agree to the last bit rather than
        merely to round-off. (With vertices at 0 and 1 this is exact either way, so the choice of
        form costs nothing here and removes a way for the two paths to drift apart.)
        """
        return {name: start + lam * delta
                for name, (start, delta) in self.edge(siteIndex, fromState, toState).items()}

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _atoms_by_index(state, siteIndex: int) -> Dict[int, NonBondedParams]:
        """Map ``atom.index -> nonbondedParams`` for a state, rejecting unbound atoms."""
        mapping: Dict[int, NonBondedParams] = {}
        for atom in state.atoms:
            if atom.index is None:
                raise ValueError(
                    f"Atom {atom.name!r} of site {siteIndex} has no topology index; bind the "
                    f"site to a topology before registering parameter offsets.")
            mapping[atom.index] = atom.nonbondedParams
        return mapping

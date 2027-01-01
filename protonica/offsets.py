"""
offsets.py: Switches protonation states with the parameter offsets and global parameters of the
OpenMM ``NonbondedForce``. They replace ``setParticleParameters`` and ``updateParametersInContext``,
which would otherwise be called in every step of a switch.

Each titratable site has one global parameter for every *extra* protonation state, so a site with
``M`` states has ``M - 1`` of them. The base parameters of the site are those of a reference state
``r``. The global parameter ``lambda_s`` has the offset ``state_s - state_r`` on every particle and
every 1-4 exception that changes. The states of the site are then the vertices of a simplex in the
space of these global parameters. In the reference state, all of them are zero. In state ``s``,
``lambda_s = 1`` and the others are zero.

The effective parameters of a particle are an affine function of the global parameters. A straight
line in the space of the global parameters is therefore an exact linear interpolation of the
particle parameters, and it reproduces both end points exactly. An NCMC switch between any two
states is a walk along the edge that joins their vertices.

All offsets are fixed at build time, and a switch only calls ``Context.setParameter``. The complete
explanation is in the theory documentation, on the page "Delivering the switch: parameter offsets"
(``docs/theory/parameter-offsets.md``). It shows why the interpolation is exact, and what the
offsets include and do not include.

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

# An offset is not registered if all of its components are smaller than this value. A particle or
# exception that is the same in the reference state and in state ``s`` does not have to depend on
# the global parameter of state ``s``. This is only an optimization, and the result is correct
# without it.
_MIN_OFFSET_SCALE = 1e-12

#: Prefix of the name of every global parameter of a :class:`ProtonationLambdas` map. It is followed
#: by the index of the site and the index of the state. A saved state or checkpoint contains the
#: global parameters under these names. A file that was written for other titration sites can
#: therefore be recognized.
GLOBAL_PREFIX = "protonica_lambda_"

#: Name of the global parameter in which a simulation stores :meth:`ProtonationLambdas.identity`.
#: This number identifies the sites to which the global parameters of the protonation states belong.
SITES_PARAMETER = "protonica_sites"


class ProtonationLambdas:
    """
    Maps the protonation states of all sites to global parameters of the ``NonbondedForce``.

    One instance owns all global parameters and parameter offsets that switch protonation states. It
    is the only object that uses OpenMM's offset API. It is used in two phases:

    * When the simulation is built, :meth:`register` is called once for the ``NonbondedForce`` of
      the system, *before* the ``Context`` is created. It sets the base parameters of each site to
      its reference state and adds the global parameters and the offsets.
    * During a run, :meth:`setState`, :meth:`setStateVector` and :meth:`interpolated` select a state
      or interpolate between two states. They do this only with values of global parameters. The
      first two write the values into the ``Context``. The last one returns them, and the caller
      passes them to ``Context.setParameter``. This is cheap, because ``updateParametersInContext``
      is not needed.

    Parameters
    ----------
    titrationSites : sequence of TitrationSite
        The titratable residues. Every atom of their protonation states must already have its index
        in the topology (``Atom.index``). If the system has scaled 1-4 exceptions, each state must
        also contain its :class:`~protonica.titration_data.ExceptionParams`. They are added by
        :func:`~protonica.nonbondedexceptions.bindNonbondedExceptions`.
    referenceStateIndex : int, default=0
        The index of the state that is the affine base of every site. The results do not depend on
        this choice, because every state is reproduced exactly. State 0 is the natural default. For
        the carboxylates, it is the fully deprotonated form.
    """

    def __init__(self, titrationSites: Sequence[TitrationSite],
                 referenceStateIndex: int = 0) -> None:
        self.titrationSites = list(titrationSites)
        self.referenceStateIndex = int(referenceStateIndex)
        self._registered = False
        # For each site, {stateIndex: global_parameter_name} for every state except the reference
        # state.
        self._names: List[Dict[int, str]] = []
        for siteIndex, site in enumerate(self.titrationSites):
            ref = self._reference_index(site)
            self._names.append({
                stateIndex: self._global_name(siteIndex, stateIndex)
                for stateIndex in range(len(site.protonationStates))
                if stateIndex != ref
            })

    # ------------------------------------------------------------------ names and reference states

    def _reference_index(self, site: TitrationSite) -> int:
        """Return the index of the reference state of a site, or 0 if the site has no state with
        this index."""
        n = len(site.protonationStates)
        if 0 <= self.referenceStateIndex < n:
            return self.referenceStateIndex
        return 0

    @staticmethod
    def _global_name(siteIndex: int, stateIndex: int) -> str:
        return f"{GLOBAL_PREFIX}{siteIndex}_{stateIndex}"

    def globalName(self, siteIndex: int, stateIndex: int) -> str:
        """
        Return the name of the global parameter that selects one state of a site.

        Raises
        ------
        KeyError
            If ``stateIndex`` is the reference state of the site. This state has no global
            parameter. It is selected by setting all global parameters of the site to zero.
        """
        try:
            return self._names[siteIndex][stateIndex]
        except KeyError:
            raise KeyError(
                f"State {stateIndex} of site {siteIndex} is the reference state and has no global parameter. It "
                "is selected by setting all global parameters of the site to zero.")

    def names(self) -> List[str]:
        """Return the names of all global parameters of this map, for all sites."""
        return [name for siteNames in self._names for name in siteNames.values()]

    def siteNames(self, siteIndex: int) -> List[str]:
        """
        Return the names of the global parameters of one site.

        The list is empty for a site with a single state, which needs no global parameter. If all of
        them are set to zero, the site is in its reference state, and the ``Context`` evaluates the
        *base* parameters of the force. A new Context from the System starts in this state, unless
        the defaults of the global parameters are different.
        """
        return list(self._names[siteIndex].values())

    # ------------------------------------------------------------------ registration at build time

    def register(self, nonbondedForce: mm.NonbondedForce) -> None:
        """
        Set the base parameters to the reference state and add the global parameters and offsets.

        This method must be called exactly once, for the ``NonbondedForce`` of the system and
        *before* the ``Context`` is created. OpenMM does not support adding global parameters or
        offsets to an existing ``Context``. The method does the following for each site:

        1. It writes the parameters of the reference state as the base parameters of the particles
           and exceptions of the force.
        2. It adds one global parameter for each state except the reference state. The defaults of
           these parameters select the current state of the site.
        3. It adds the offsets ``state_s - state_r`` for every particle and every switchable 1-4
           exception that changes.

        OpenMM treats an exception as a pure exclusion if its parameters are zero and it has no
        offset. Every switchable exception has an offset, so this does not happen to it, even if its
        value in the reference state is zero. No other preparation is needed.

        Parameters
        ----------
        nonbondedForce : openmm.NonbondedForce
            The force to which the global parameters and offsets are added. It must be the same
            instance that is in the ``System`` when the ``Context`` is created.

        Raises
        ------
        RuntimeError
            If the method is called more than once.
        ValueError
            In the following cases:

            - ``nonbondedForce`` already has a global parameter with a name from this map (see
              below).
            - An atom of a site has no index in the topology.
            - An atom of the reference state is missing in another state.
            - The order of the exceptions differs between the states of a site.

        Notes
        -----
        The names are compared with those in the force first, because OpenMM accepts two global
        parameters with the same name without an error. This would happen if the same ``System``
        were used for two ``CpHSimulation`` objects. The force would then have every global
        parameter and every offset twice, without any message. Use a separate ``System`` for each
        simulation.
        """
        if self._registered:
            raise RuntimeError("ProtonationLambdas.register has already been called.")

        # This is checked before anything is added, so that a refused call does not change the
        # force.
        existing = {nonbondedForce.getGlobalParameterName(i)
                    for i in range(nonbondedForce.getNumGlobalParameters())}
        clashes = sorted(set(self.names()) & existing)
        if clashes:
            raise ValueError(
                f"The NonbondedForce already has {len(clashes)} of the global parameters of this map (e.g. "
                f"{clashes[0]!r}), so parameter offsets were already registered on it. A System can only be used "
                "for one simulation. Create another one with createSystem()."
            )

        for siteIndex, site in enumerate(self.titrationSites):
            states = site.protonationStates
            if not states:
                continue
            ref_index = self._reference_index(site)
            ref_state = states[ref_index]
            ref_atoms = self._atoms_by_index(ref_state, siteIndex)

            # 1. Set the base parameters of the particles to the reference state. If all global
            #    parameters are zero, the reference state is then reproduced exactly.
            for index, ref_nb in ref_atoms.items():
                nonbondedForce.setParticleParameters(
                    index, ref_nb.charge, ref_nb.sigma, ref_nb.epsilon)

            # 2. Set the base parameters of the 1-4 exceptions to the reference state. The offsets
            #    from step 3 keep every switchable exception from being an exclusion, even if these
            #    base parameters are zero.
            for exc in ref_state.exceptions:
                nonbondedForce.setExceptionParameters(
                    exc.exceptionIndex, exc.particle1, exc.particle2,
                    exc.chargeProduct, exc.sigma, exc.epsilon)

            # 3. Add one global parameter for each state except the reference state. Its offsets are
            #    the differences between this state and the reference state.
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
                            f"Atom index {index} is in the reference state of site {siteIndex} but not in state "
                            f"{stateIndex}. Every state of a site must contain the same atoms.")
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
                            f"The order of the exceptions differs between the states of site {siteIndex}. "
                            "bindNonbondedExceptions keeps the states of a site in the same order.")
                    d_charge = exc.chargeProduct - ref_exc.chargeProduct
                    d_sigma = exc.sigma - ref_exc.sigma
                    d_epsilon = exc.epsilon - ref_exc.epsilon
                    if (abs(d_charge) > _MIN_OFFSET_SCALE or abs(d_sigma) > _MIN_OFFSET_SCALE
                            or abs(d_epsilon) > _MIN_OFFSET_SCALE):
                        nonbondedForce.addExceptionParameterOffset(
                            name, exc.exceptionIndex, d_charge, d_sigma, d_epsilon)

        self._registered = True

    # ------------------------------------------------------------------ states during a run

    def vertex(self, siteIndex: int, stateIndex: int) -> Dict[str, float]:
        """
        Return the parameter values that select one state of a site (a vertex of the simplex).

        For the reference state, all global parameters of the site are ``0.0``. For another state
        ``s``, ``lambda_s = 1.0`` and the other global parameters of the site are ``0.0``.

        Raises
        ------
        IndexError
            If the site has no state with the index ``stateIndex``.
        """
        n_states = len(self.titrationSites[siteIndex].protonationStates)
        if not 0 <= stateIndex < n_states:
            raise IndexError(
                f"stateIndex {stateIndex} out of range for site {siteIndex} "
                f"(has {n_states} states).")
        siteNames = self._names[siteIndex]
        values = {name: 0.0 for name in siteNames.values()}
        if stateIndex in siteNames:            # not the reference state, so its own lambda is 1
            values[siteNames[stateIndex]] = 1.0
        return values

    def setState(self, context: mm.Context, siteIndex: int, stateIndex: int) -> None:
        """Select a state of one site by setting its global parameters in ``context``."""
        for name, value in self.vertex(siteIndex, stateIndex).items():
            context.setParameter(name, value)

    def setStateVector(self, context: mm.Context, stateVector: Sequence[int]) -> None:
        """
        Select a state for every site.

        All global parameters are set, whatever their values were before. This is used to make sure
        that the context has the given states, or to go back to earlier states.

        Raises
        ------
        ValueError
            If ``stateVector`` does not have one entry for each site.
        """
        if len(stateVector) != len(self.titrationSites):
            raise ValueError(
                f"stateVector has {len(stateVector)} entries but there are "
                f"{len(self.titrationSites)} sites.")
        for siteIndex, stateIndex in enumerate(stateVector):
            self.setState(context, siteIndex, int(stateIndex))

    def identity(self) -> float:
        """
        Return a number that identifies the sites of this map.

        It depends on the residues of the sites, on their order, on their atoms, and on the order of
        the states of each site. The number is needed because the global parameters are named by
        position (``protonica_lambda_<site>_<state>``). Two sets of sites with the same numbers of
        states therefore have the same names. This is the case if two acids are listed in a
        different order, or if the two tautomers of a histidine are.

        The number is stored in the Context next to the global parameters (as
        :data:`SITES_PARAMETER`). It is therefore contained in every saved state and checkpoint, and
        a file that was written for other sites can be recognized. The number is an integer below
        2**48, so it is exact as the value of a parameter.

        A state is described by its number of protons and by the names of its atoms without a
        charge. These are the protons that are missing in the state. The charges themselves are not
        used, so sites from a force field with refitted charges count as the same sites. The order
        in which a site lists its atoms is not used either.
        """
        def number(value):                  # gives the same text for every integer type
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
        Return the state of every site that is selected by a set of global parameter values.

        This is the inverse of :meth:`vertex` for each site. ``values`` contains the values of the
        global parameters by name. They can be the parameters of a Context or those in a saved
        state. If the values of a site are the vertex of one of its states, the index of this state
        is returned for the site. Otherwise, ``None`` is returned for it. The site is then partway
        along an edge, as during a switch or in a lambda window.

        The comparison is exact. Everything that selects a state writes 0.0 or 1.0, and a state file
        or a checkpoint returns these values bit for bit. A site with a single state has no global
        parameter, and this state is returned for it.

        Raises
        ------
        KeyError
            If one of the global parameters of this map is missing in ``values``.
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
        Return the edge ``fromState -> toState`` as ``{globalName: (start, delta)}``.

        The path is affine in the protocol coordinate, ``value(lam) = start + lam * delta``. In this
        formula, ``start`` is the vertex of ``fromState`` and ``delta`` is the step to the vertex of
        ``toState``. The vertices are the corners of the simplex, so ``start`` is 0 or 1 and
        ``delta`` is -1, 0 or +1. With ``lam = 1``, the target vertex is therefore reproduced
        *exactly* in floating point.

        The NCMC switch needs this form when it runs inside the propagator
        (:func:`protonica.integrator.createCpHMDIntegrator` with ``titrationSites``). The two
        coefficients are written to the integrator once per move. In every segment, the
        ``addComputeGlobal`` step of the integrator then calculates ``value(lam)`` without going
        back to Python. The method :meth:`interpolated` evaluates the same expression on the host.

        Raises
        ------
        IndexError
            If the site has no state with one of the two indices.
        """
        start = self.vertex(siteIndex, fromState)
        end = self.vertex(siteIndex, toState)
        return {name: (start[name], end[name] - start[name]) for name in start}

    def interpolated(self, siteIndex: int, fromState: int, toState: int,
                     lam: float) -> Dict[str, float]:
        """
        Return the parameter values of a site at the fraction ``lam`` of an edge.

        ``lam = 0`` gives the vertex of ``fromState`` and ``lam = 1`` the vertex of ``toState``. In
        between, each global parameter is interpolated linearly between the two vertices. If the
        values are passed to ``Context.setParameter``, the parameters of the site are interpolated
        exactly linearly.

        The values are calculated as ``start + lam * delta`` from :meth:`edge`. The on-device switch
        uses the same expression, so the two agree to the last bit and not only to round-off.
        Because the vertices are at 0 and 1, another form would be exact as well. This form
        therefore costs nothing here, and it rules out one way in which the two could differ.
        """
        return {name: start + lam * delta
                for name, (start, delta) in self.edge(siteIndex, fromState, toState).items()}

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _atoms_by_index(state, siteIndex: int) -> Dict[int, NonBondedParams]:
        """Return the mapping ``atom.index -> nonbondedParams`` of a state.

        An error is raised if an atom has no index in the topology."""
        mapping: Dict[int, NonBondedParams] = {}
        for atom in state.atoms:
            if atom.index is None:
                raise ValueError(
                    f"Atom {atom.name!r} of site {siteIndex} has no topology index. Bind the site to a topology "
                    "before you register the parameter offsets.")
            mapping[atom.index] = atom.nonbondedParams
        return mapping

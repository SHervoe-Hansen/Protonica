"""
nonbondedexceptions.py: Binds the scaled 1-4 exceptions of a System to the protonation states
of its titratable residues (:func:`bindNonbondedExceptions`).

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

from math import sqrt
from typing import Dict, List, Tuple
# openmm.unit defines its units dynamically, so static analysis cannot see these names
# noinspection PyUnresolvedReferences
from openmm.unit import nanometer, elementary_charge, kilojoule_per_mole
from .titration_data import ExceptionParams


# ===========================================================================
# Non-bonded 1-4 exception binding
# ===========================================================================
#
# A titratable atom's particle parameters (charge, sigma, epsilon) change as it
# (de)protonates, and the switches deliver the change through parameter offsets on the
# site's globals (protonica.offsets). The *scaled 1-4 exceptions* that involve those
# atoms carry a charge product ``coulomb14scale * q_i * q_j`` (and a scaled Lennard-Jones
# term) that must change in lock-step -- otherwise the 1-4 electrostatics stay frozen at
# whatever state the system was built in, giving a Hamiltonian inconsistent with the
# particle parameters around it.
#
# OpenMM only instantiates the exceptions for the *build* state, so the per-state values
# are reconstructed here from each state's particle parameters using the force field's own
# global 1-4 scale factors and the Lorentz-Berthelot combining rules (sigma = arithmetic
# mean, epsilon = scaled geometric mean). Both conventions are extracted empirically from
# the force and then verified against every reconstructed exception in the build state, so a
# force field that does not follow them (e.g. CHARMM's explicit 1-4 parameters) is rejected
# loudly rather than silently corrupted.
# ---------------------------------------------------------------------------

# Only well-conditioned exceptions (both partners carrying appreciable charge / LJ) are
# used to estimate the global 1-4 scale factors, so a handful of near-zero-product pairs
# cannot inject numerical noise into the estimate or falsely trip the uniformity check.
_CLEAN_CHARGE_PRODUCT = 1e-2
_CLEAN_EPSILON_PRODUCT = 1e-3


def _bond_adjacency(topology) -> Dict[int, set]:
    """
    Build an atom-index adjacency map from a topology's bonds.

    Parameters
    ----------
    topology : openmm.app.Topology
        Topology whose ``bonds()`` define the connectivity.

    Returns
    -------
    dict of int to set of int
        Maps each atom index to the set of atom indices bonded to it.
    """
    adjacency: Dict[int, set] = {atom.index: set() for atom in topology.atoms()}
    for atom1, atom2 in topology.bonds():
        adjacency.setdefault(atom1.index, set()).add(atom2.index)
        adjacency.setdefault(atom2.index, set()).add(atom1.index)
    return adjacency


def _distances_within(adjacency: Dict[int, set], source: int, max_depth: int = 3) -> Dict[int, int]:
    """
    Shortest bond-graph distance from ``source`` to every atom within ``max_depth`` bonds.

    A breadth-first sweep, so each atom is labeled with its *shortest* distance. This
    matches OpenMM's exception precedence: a pair that is simultaneously 1-3 and 1-4 through
    a ring is treated as the closer 1-3 exclusion, never as a scaled 1-4.

    Parameters
    ----------
    adjacency : dict of int to set of int
        Bond adjacency map from :func:`_bond_adjacency`.
    source : int
        Atom index to measure distances from.
    max_depth : int, default=3
        Maximum number of bonds to traverse (3 reaches every 1-4 partner).

    Returns
    -------
    dict of int to int
        Maps each reachable atom index (including ``source`` at 0) to its bond distance.
    """
    distance = {source: 0}
    frontier = [source]
    for depth in range(1, max_depth + 1):
        nxt: List[int] = []
        for node in frontier:
            for neighbor in adjacency.get(node, ()):
                if neighbor not in distance:
                    distance[neighbor] = depth
                    nxt.append(neighbor)
        frontier = nxt
    return distance


def _extract_nonbonded_14_scales(nonbondedForce, particle_params, tolerance):
    """
    Recover the global 1-4 scale factors from a force's existing exceptions.

    The Coulomb factor is ``chargeProd / (q_i q_j)`` and the Lennard-Jones factor is
    ``epsilon / sqrt(epsilon_i epsilon_j)``, averaged over well-conditioned exceptions.

    Parameters
    ----------
    nonbondedForce : openmm.NonbondedForce
        Force whose exceptions supply the scale factors.
    particle_params : list of tuple of float
        Per-particle ``(charge, sigma, epsilon)`` in OpenMM MD units, indexed by particle.
    tolerance : float
        Relative spread allowed before the factors are judged non-uniform.

    Returns
    -------
    tuple of (float or None, float or None)
        ``(coulomb14scale, lj14scale)``; an entry is ``None`` if no exception constrains it.

    Raises
    ------
    ValueError
        If either factor is not uniform across the force -- a signal the force field does
        not use a single global 1-4 scale, so the per-state reconstruction would be invalid.
    """
    coulomb_scales: List[float] = []
    lj_scales: List[float] = []
    for k in range(nonbondedForce.getNumExceptions()):
        p1, p2, charge_prod, _sigma, epsilon = nonbondedForce.getExceptionParameters(k)
        charge_prod = charge_prod.value_in_unit(elementary_charge ** 2)
        epsilon = epsilon.value_in_unit(kilojoule_per_mole)
        q_product = particle_params[p1][0] * particle_params[p2][0]
        if abs(charge_prod) > tolerance and abs(q_product) > _CLEAN_CHARGE_PRODUCT:
            coulomb_scales.append(charge_prod / q_product)
        eps_product = particle_params[p1][2] * particle_params[p2][2]
        if abs(epsilon) > tolerance and eps_product > _CLEAN_EPSILON_PRODUCT:
            lj_scales.append(epsilon / sqrt(eps_product))

    def _uniform(values, name):
        """Return the mean scale, or None if empty; raise if the values are not uniform."""
        if not values:
            return None
        lo, hi = min(values), max(values)
        if hi - lo > tolerance * max(1.0, abs(hi)):
            raise ValueError(
                f"The NonbondedForce does not use a single global {name} 1-4 scale factor "
                f"(found values spanning {lo:.6g}..{hi:.6g}). Per-state exception "
                f"reconstruction assumes a uniform scale with Lorentz-Berthelot combining, "
                f"which this force field violates; exception interpolation is unsupported."
            )
        return sum(values) / len(values)

    return _uniform(coulomb_scales, "Coulomb"), _uniform(lj_scales, "Lennard-Jones")


def _lj_is_state_independent(site, atom_index: int) -> bool:
    """Whether ``atom_index`` has the same sigma and epsilon in every state of ``site``."""
    values = set()
    for state in site.protonationStates:
        for atom in state.atoms:
            if atom.index == atom_index:
                values.add((atom.nonbondedParams.sigma, atom.nonbondedParams.epsilon))
    return len(values) <= 1


def _changing_atom_indices(site) -> set:
    """
    Return the indices of a site's atoms whose non-bonded parameters vary across its states.

    Only exceptions that touch such an atom are state-dependent, so these indices drive which
    exceptions :func:`bindNonbondedExceptions` reconstructs. Atoms that keep identical
    ``(charge, sigma, epsilon)`` in every state are excluded.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue, with atom indices already bound to a topology.

    Returns
    -------
    set of int
        Topology indices of the atoms whose parameters change between states.

    Raises
    ------
    RuntimeError
        If any atom has no bound topology index (the site was never bound to a system).
    """
    params_by_index: Dict[int, set] = {}
    for state in site.protonationStates:
        for atom in state.atoms:
            index = atom.index
            if index is None:
                raise RuntimeError(
                    f"Atom {atom.name!r} of residue {site.residueName} has no topology "
                    f"index: the site was never bound to a topology. Take the sites from "
                    f"CpHModeller.getTitrationSites()."
                )
            params_by_index.setdefault(index, set()).add((
                atom.nonbondedParams.charge,
                atom.nonbondedParams.sigma,
                atom.nonbondedParams.epsilon,
            ))
    return {idx for idx, values in params_by_index.items() if len(values) > 1}


def _shared_atom_parameters(site) -> Dict[int, Tuple[float, float, float]]:
    """A site's atoms whose ``(charge, sigma, epsilon)`` every state shares, with that value."""
    values: Dict[int, set] = {}
    for state in site.protonationStates:
        for atom in state.atoms:
            nb = atom.nonbondedParams
            values.setdefault(atom.index, set()).add((nb.charge, nb.sigma, nb.epsilon))
    return {index: next(iter(v)) for index, v in values.items() if len(v) == 1 and index is not None}


def _rebaseSharedParameters(nonbondedForce, titrationSites, particle_params, exception_by_pair,
                            adjacency, coulomb14scale, lj14scale,
                            tolerance: float = 1e-5) -> Dict[int, Tuple[float, float, float]]:
    """
    Set the atoms that every state of their site gives the same parameters, where the force differs,
    to those parameters, and recompute every scaled 1-4 exception they take part in.

    Updates ``particle_params`` and ``exception_by_pair`` in place, so that the caller's per-state
    binding reads the rebased build state. A pair whose other atom changes with its own site's state
    is recomputed here from that atom's build value and bound per state afterwards; a pair of two
    rebased atoms of two sites depends on neither state. Returns the rebased atoms and their
    parameters (empty when every state agrees with the force, as for a force field whose templates
    carry a state's parameters).

    Raises
    ------
    ValueError
        If an exception to be recomputed does not follow the uniform 1-4 scale with Lorentz-Berthelot
        combining from the force's own particle parameters -- the model every recomputation assumes,
        which the per-state binding checks for the atoms that change -- so that such a force field is
        refused rather than silently rewritten.
    """
    rebased: Dict[int, Tuple[float, float, float]] = {}
    build = list(particle_params)
    for site in titrationSites:
        for index, params in _shared_atom_parameters(site).items():
            if any(abs(a - b) > 1e-12 * max(1.0, abs(b)) for a, b in zip(params, particle_params[index])):
                rebased[index] = params
    for index, (charge, sigma, epsilon) in rebased.items():
        nonbondedForce.setParticleParameters(index, charge, sigma, epsilon)
        particle_params[index] = (charge, sigma, epsilon)
    done = set()
    for index in rebased:
        for other, distance in _distances_within(adjacency, index).items():
            pair = frozenset((index, other))
            if distance != 3 or pair in done or pair not in exception_by_pair:
                continue
            done.add(pair)
            exc_index, cp_force, sigma_force, eps_force = exception_by_pair[pair]
            p1, p2, _, _, _ = nonbondedForce.getExceptionParameters(exc_index)
            # the force's exception must follow the 1-4 model from its own build parameters, or the
            # recomputation below would silently replace a force field's own choice
            cp_build, sigma_build, eps_build = _reconstruct_14_exception(
                p1, p2, build, coulomb14scale, lj14scale)
            no_well = eps_build == 0.0 and eps_force <= _EXCEPTION_EPSILON_FLOOR
            if (abs(cp_build - cp_force) > tolerance * max(1.0, abs(cp_force))
                    or (not no_well and abs(sigma_build - sigma_force) > tolerance * max(1.0, abs(sigma_force)))
                    or abs(eps_build - eps_force) > tolerance * max(1.0, abs(eps_force))):
                raise ValueError(
                    f"The 1-4 exception {exc_index} (atoms {p1}, {p2}) of an atom whose parameters every "
                    f"state shares does not follow the uniform 1-4 scale with Lorentz-Berthelot combining: "
                    f"(chargeProd, sigma, epsilon) = ({cp_force:.6g}, {sigma_force:.6g}, {eps_force:.6g}) in "
                    f"the force, ({cp_build:.6g}, {sigma_build:.6g}, {eps_build:.6g}) from its particle "
                    f"parameters, so it cannot be rebased onto the states' parameters.")
            charge_prod, sigma, epsilon = _reconstruct_14_exception(
                p1, p2, particle_params, coulomb14scale, lj14scale)
            nonbondedForce.setExceptionParameters(exc_index, p1, p2, charge_prod, sigma, epsilon)
            exception_by_pair[pair] = (exc_index, charge_prod, sigma, epsilon)
    return rebased


def _reconstruct_14_exception(idx1, idx2, particle_params, coulomb14scale, lj14scale,
                              state_params=None):
    """
    Reconstruct a scaled 1-4 exception's parameters for one protonation state.

    The charge product is ``coulomb14scale * q_i * q_j`` and the Lennard-Jones term uses
    Lorentz-Berthelot combining (arithmetic-mean sigma, ``lj14scale``-scaled geometric-mean
    epsilon). A state overrides its own atoms via ``state_params``; every other particle
    keeps its (state-independent) build-state value. With ``state_params=None`` the build
    state itself is reconstructed, for verification against the force.

    Parameters
    ----------
    idx1, idx2 : int
        Particle indices of the exception's two atoms.
    particle_params : list of tuple of float
        Per-particle ``(charge, sigma, epsilon)`` in OpenMM MD units, indexed by particle.
    coulomb14scale : float or None
        Global Coulomb 1-4 scale factor; ``None`` only if no exception constrained it.
    lj14scale : float or None
        Global Lennard-Jones 1-4 scale factor; ``None`` only if no exception constrained it.
    state_params : dict of int to tuple of float, optional
        Per-atom ``(charge, sigma, epsilon)`` overrides for the state being reconstructed.
        Default ``None`` uses the build-state ``particle_params`` for both atoms.

    Returns
    -------
    tuple of float
        The exception's ``(chargeProduct, sigma, epsilon)`` for this state.

    Raises
    ------
    ValueError
        If a scale factor needed for a non-zero term could not be determined from the force.
    """
    def _params(idx):
        """Return atom ``idx``'s (charge, sigma, epsilon): state override, else build value."""
        if state_params is not None and idx in state_params:
            return state_params[idx]
        return particle_params[idx]

    q1, s1, e1 = _params(idx1)
    q2, s2, e2 = _params(idx2)
    q_product = q1 * q2
    eps_product = e1 * e2
    if abs(q_product) > 0.0 and coulomb14scale is None:
        raise ValueError("Could not determine the Coulomb 1-4 scale factor needed to "
                         "reconstruct a titratable exception from the force.")
    if eps_product > 0.0 and lj14scale is None:
        raise ValueError("Could not determine the Lennard-Jones 1-4 scale factor needed "
                         "to reconstruct a titratable exception from the force.")
    chargeProduct = (coulomb14scale or 0.0) * q_product
    sigma = 0.5 * (s1 + s2)
    epsilon = (lj14scale or 0.0) * sqrt(eps_product) if eps_product > 0.0 else 0.0
    return chargeProduct, sigma, epsilon


# Floor for stored 1-4 exception epsilon (kJ/mol). A dummy proton's 1-4 exception is
# (chargeProd == 0, epsilon == 0) whenever the proton is uncharged, which OpenMM treats as a
# pure EXCLUSION. OpenMM freezes the excluded/non-excluded partition at Context creation, and
# 8.2.x forbids updateParametersInContext from moving an exception across it ("The number of
# non-excluded exceptions has changed"); 8.5.x is lenient and allowed a non-excluded exception
# to take all-zero values. Flooring epsilon to this tiny value keeps every captured switchable
# exception non-excluded in EVERY state, so the partition never changes and both versions
# behave identically. A floored exception is stored with sigma 0, so that the floor contributes
# exactly nothing to the energy in that state: a pair without a Lennard-Jones well has no length
# scale, and the sigma the atoms carry is arbitrary there (OpenMM gives a proton without a well
# sigma = 1 nm, which would turn the floor into some 5e-5 kJ/mol per pair through (sigma/r)^12,
# a constant for states that keep their Lennard-Jones parameters but a state-dependent one for a
# residue whose heavy atoms change theirs). The floor is therefore thermodynamically inert in
# every force field: it cancels exactly in every NCMC / charging free-energy difference.
_EXCEPTION_EPSILON_FLOOR = 1e-10
_E2 = elementary_charge ** 2


def bindNonbondedExceptions(nonbondedForce, topology, titrationSites,
                            tolerance: float = 1e-5) -> None:
    """
    Attach per-state scaled 1-4 exception parameters to every protonation state.

    For each titration site this finds the ``NonbondedForce`` exceptions that (a) are scaled
    1-4 interactions (bond distance exactly three) and (b) involve an atom whose parameters
    change across the site's states, then reconstructs each such exception's
    ``(chargeProd, sigma, epsilon)`` for every state and stores it on
    :attr:`~protonica.titration_data.ProtonationState.exceptions`.
    :meth:`~protonica.offsets.ProtonationLambdas.register` turns them into exception parameter
    offsets, so the discrete and NCMC switches, which drive the site's globals, keep the 1-4
    terms in sync with the particle parameters as a residue (de)protonates.

    Exclusions (1-2 and 1-3 pairs) are skipped: their ``chargeProd`` and ``epsilon`` are
    zero in every state, so they never need updating. The function is idempotent -- each
    call rebuilds the ``exceptions`` lists from scratch -- and a no-op for forces that define
    no exceptions or sites whose atoms never change parameters.

    An atom that every state of its site gives the same parameters, but that the force was built
    with others (a residue template whose charges are no state's, as ff19SB-constph.xml's
    titratable templates keep ff19SB's own charges for residues that are not titrated), is first
    rebased onto the states' parameters: its particle parameters and every scaled 1-4 exception
    it takes part in are set in the force, once, since no state changes them. This is the one
    change the function makes to the force itself.

    Parameters
    ----------
    nonbondedForce : openmm.NonbondedForce
        The force whose exceptions are read and whose per-state values are reconstructed.
        Its current particle parameters are taken to define the "build" state used to
        recover and verify the 1-4 scale factors.
    topology : openmm.app.Topology
        Topology supplying the bond graph used to classify 1-2 / 1-3 / 1-4 pairs. Must index
        atoms consistently with ``nonbondedForce``.
    titrationSites : list of TitrationSite
        Sites whose protonation states receive the reconstructed exceptions. Their atoms must
        hold their indices in ``topology``, as the sites of
        :meth:`protonica.modeller.CpHModeller.getTitrationSites` do.
    tolerance : float, default=1e-5
        Relative tolerance for the 1-4 scale uniformity check and for verifying that the
        reconstruction reproduces the force's own build-state exceptions.

    Raises
    ------
    ValueError
        If the force's 1-4 scale factors are not uniform, or if the reconstruction does not
        reproduce the force's build-state exceptions (the force field violates the uniform
        scale + Lorentz-Berthelot model this function assumes).
    NotImplementedError
        If a scaled 1-4 exception couples titratable atoms of two different sites, so its
        parameters would depend on the joint state of both sites.
    """
    # Idempotent: discard any previous binding first.
    for site in titrationSites:
        for state in site.protonationStates:
            state.exceptions = []

    if nonbondedForce.getNumExceptions() == 0:
        return

    # Build-state particle parameters as plain floats in OpenMM MD units (e, nm, kJ/mol).
    particle_params: List[Tuple[float, float, float]] = []
    for i in range(nonbondedForce.getNumParticles()):
        charge, sigma, epsilon = nonbondedForce.getParticleParameters(i)
        particle_params.append((
            charge.value_in_unit(elementary_charge),
            sigma.value_in_unit(nanometer),
            epsilon.value_in_unit(kilojoule_per_mole),
        ))

    # Map each unordered particle pair that owns an exception to its index and build-state
    # parameters, so a 1-4 pair can be resolved to the exception OpenMM already created.
    exception_by_pair: Dict[frozenset, Tuple[int, float, float, float]] = {}
    for k in range(nonbondedForce.getNumExceptions()):
        p1, p2, charge_prod, sigma, epsilon = nonbondedForce.getExceptionParameters(k)
        exception_by_pair[frozenset((p1, p2))] = (
            k,
            charge_prod.value_in_unit(elementary_charge ** 2),
            sigma.value_in_unit(nanometer),
            epsilon.value_in_unit(kilojoule_per_mole),
        )

    # Determine which atoms actually change parameters across each site's states (only
    # exceptions touching such an atom are state-dependent) and which site owns each.
    changing_by_site: List[set] = []
    site_of_changing: Dict[int, int] = {}
    for site_id, site in enumerate(titrationSites):
        changing = _changing_atom_indices(site)
        changing_by_site.append(changing)
        for idx in changing:
            site_of_changing[idx] = site_id

    # Every atom of every site, changing or not: a pair that reaches into another site is
    # recognised by membership, not by whether the other atom's parameters change.
    site_of_atom: Dict[int, int] = {}
    for site_id, site in enumerate(titrationSites):
        for state in site.protonationStates:
            for atom in state.atoms:
                site_of_atom[atom.index] = site_id

    adjacency = _bond_adjacency(topology)
    coulomb14scale, lj14scale = _extract_nonbonded_14_scales(
        nonbondedForce, particle_params, tolerance)

    # Atoms that every state of their site gives the same parameters, but that the force was built
    # with others: a force field whose residue templates carry other charges than their states
    # (ff19SB-constph.xml keeps ff19SB's own charges on its titratable templates, for residues that
    # are not titrated, while its states carry constant-pH charges). ProtonationLambdas.register sets
    # their particle parameters to the states' value, but no offset carries them, so no state's
    # exceptions would either. Rebase them here, once, onto the states' value -- the particle
    # parameters and every scaled 1-4 exception they take part in, at the 1-4 scales of the build
    # state -- so that the per-state binding below, and its verification, read a consistent force.
    _rebaseSharedParameters(nonbondedForce, titrationSites, particle_params, exception_by_pair,
                            adjacency, coulomb14scale, lj14scale, tolerance)

    for site_id, site in enumerate(titrationSites):
        changing = changing_by_site[site_id]
        if not changing:
            continue

        # Collect this site's state-dependent 1-4 exceptions, deduplicated by index.
        relevant: Dict[int, Tuple[int, int]] = {}
        for atom_index in changing:
            for other, distance in _distances_within(adjacency, atom_index).items():
                if distance != 3:
                    continue                       # 1-2 / 1-3 exclusions never change
                pair = frozenset((atom_index, other))
                if pair not in exception_by_pair:
                    continue                       # excluded via a ring, or not an exception
                if other in site_of_atom and site_of_atom[other] != site_id:
                    # A pair whose charge product is carried by another force (protonica.stateterms
                    # moves the Coulomb part of such pairs into a CustomBondForce that reads both
                    # sites' globals) has a zero charge product here and state-independent
                    # Lennard-Jones parameters on both atoms; it needs no per-state binding.
                    exc_index = exception_by_pair[pair][0]
                    _, _, qq, _, _ = nonbondedForce.getExceptionParameters(exc_index)
                    lj_fixed = (_lj_is_state_independent(site, atom_index)
                                and _lj_is_state_independent(titrationSites[site_of_atom[other]], other))
                    if abs(qq.value_in_unit(_E2)) < 1e-12 and lj_fixed:
                        continue
                    if other in site_of_changing:
                        raise NotImplementedError(
                            "A scaled 1-4 exception couples titratable atoms of two different "
                            f"sites (atoms {atom_index} and {other}); per-state exception binding "
                            "across coupled sites is not supported (protonica.stateterms handles the "
                            "Coulomb part of such pairs with a custom force)."
                        )
                    # The other atom keeps its parameters in every state of its own site: the
                    # pair depends on this site's state only and is reconstructed like any other.
                relevant[exception_by_pair[pair][0]] = (atom_index, other)

        if not relevant:
            continue

        # Verify the reconstruction reproduces the force's own build-state exceptions; a
        # mismatch means the force violates the uniform-scale + Lorentz-Berthelot model.
        for exc_index, (p1, p2) in relevant.items():
            _, cp_force, sigma_force, eps_force = exception_by_pair[frozenset((p1, p2))]
            cp_recon, sigma_recon, eps_recon = _reconstruct_14_exception(
                p1, p2, particle_params, coulomb14scale, lj14scale)
            # A pair without a Lennard-Jones well has no length scale: its sigma is whatever the
            # combining rule gives, or 0 once a binding has been registered (see the floor below).
            no_well = eps_recon == 0.0 and eps_force <= _EXCEPTION_EPSILON_FLOOR
            if (abs(cp_recon - cp_force) > tolerance * max(1.0, abs(cp_force))
                    or (not no_well and abs(sigma_recon - sigma_force) > tolerance * max(1.0, abs(sigma_force)))
                    or abs(eps_recon - eps_force) > tolerance * max(1.0, abs(eps_force))):
                raise ValueError(
                    f"Reconstructed 1-4 exception {exc_index} (atoms {p1}, {p2}) does not match the "
                    f"force's build-state value: (chargeProd, sigma, epsilon) = ({cp_recon:.6g}, "
                    f"{sigma_recon:.6g}, {eps_recon:.6g}) reconstructed against ({cp_force:.6g}, "
                    f"{sigma_force:.6g}, {eps_force:.6g}) in the force. The force field does not follow "
                    f"the uniform 1-4 scale with Lorentz-Berthelot combining that exception "
                    f"interpolation assumes."
                )

        # Precompute each state's atom parameter map once, then reconstruct per state.
        state_param_maps = [
            {atom.index: (atom.nonbondedParams.charge,
                          atom.nonbondedParams.sigma,
                          atom.nonbondedParams.epsilon)
             for atom in state.atoms}
            for state in site.protonationStates
        ]

        # Outer loop over sorted exceptions, inner over states, so every state's list ends
        # up in the same order -- the NCMC writer relies on that to zip from/to lists.
        for exc_index in sorted(relevant):
            p1, p2 = relevant[exc_index]
            for state, state_params in zip(site.protonationStates, state_param_maps):
                charge_prod, sigma, epsilon = _reconstruct_14_exception(
                    p1, p2, particle_params, coulomb14scale, lj14scale, state_params)
                # Floor epsilon so a proton-off exception (chargeProd == epsilon == 0) never
                # becomes a pure exclusion; this keeps the Context's exclusion partition fixed
                # across states (required on OpenMM 8.2, harmless on 8.5). A pair without a well
                # takes sigma 0, so the floor adds exactly nothing. See the constant.
                if epsilon == 0.0:
                    sigma = 0.0
                state.exceptions.append(ExceptionParams(
                    exceptionIndex=exc_index,
                    particle1=p1,
                    particle2=p2,
                    chargeProduct=charge_prod,
                    sigma=sigma,
                    epsilon=max(epsilon, _EXCEPTION_EPSILON_FLOOR),
                ))

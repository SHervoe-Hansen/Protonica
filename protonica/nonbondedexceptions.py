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

from dataclasses import replace
from math import sqrt
from typing import Collection, Dict, List, Tuple
# openmm.unit defines its units dynamically, so static analysis cannot see these names
# noinspection PyUnresolvedReferences
from openmm.unit import nanometer, elementary_charge, kilojoule_per_mole
from .titration_data import ExceptionParams


# ===========================================================================
# Binding the 1-4 exceptions to the protonation states
# ===========================================================================
#
# The particle parameters of a titratable atom (charge, sigma, epsilon) change when its residue is
# protonated or deprotonated. A switch makes this change with parameter offsets, which depend on the
# global parameters of the site (protonica.offsets). The *scaled 1-4 exceptions* of these atoms
# contain a charge product ``coulomb14scale * q_i * q_j`` and a scaled Lennard-Jones term. Both have
# to change together with the particle parameters. Otherwise the 1-4 electrostatics would stay in
# the state in which the System was built, and the Hamiltonian would not be consistent with the
# particle parameters.
#
# OpenMM creates the exceptions only for the *build* state, in which the System is built. The values
# for each protonation state are therefore calculated here from the particle parameters of the
# state. This calculation uses the global 1-4 scale factors of the force field and the
# Lorentz-Berthelot combining rules, in which sigma is the arithmetic mean and epsilon the scaled
# geometric mean. Both conventions are determined from the force and then checked against every
# calculated exception in the build state. A force field that does not follow them is refused with
# an error instead of getting wrong parameters. An example is CHARMM, which has explicit 1-4
# parameters.
# ---------------------------------------------------------------------------

# The global 1-4 scale factors are determined only from exceptions in which both atoms have an
# appreciable charge or Lennard-Jones well. A few pairs with a product close to zero would otherwise
# add numerical noise to the result, or make the check for uniform factors fail without a reason.
_CLEAN_CHARGE_PRODUCT = 1e-2
_CLEAN_EPSILON_PRODUCT = 1e-3


def _bond_adjacency(topology) -> Dict[int, set]:
    """
    Return a map from each atom index to the indices of the atoms that are bonded to it.

    Parameters
    ----------
    topology : openmm.app.Topology
        The topology whose ``bonds()`` define the connectivity.

    Returns
    -------
    dict of int to set of int
        The indices of the bonded atoms for each atom index.
    """
    adjacency: Dict[int, set] = {atom.index: set() for atom in topology.atoms()}
    for atom1, atom2 in topology.bonds():
        adjacency.setdefault(atom1.index, set()).add(atom2.index)
        adjacency.setdefault(atom2.index, set()).add(atom1.index)
    return adjacency


def _distances_within(adjacency: Dict[int, set], source: int, max_depth: int = 3) -> Dict[int, int]:
    """
    Return the distance in bonds from ``source`` to every atom within ``max_depth`` bonds.

    The search is breadth-first, so each atom gets its *shortest* distance. This agrees with the way
    in which OpenMM assigns the exceptions. A pair that is both 1-3 and 1-4 because of a ring is
    treated as the closer 1-3 exclusion, and never as a scaled 1-4 pair.

    Parameters
    ----------
    adjacency : dict of int to set of int
        The map of bonded atoms from :func:`_bond_adjacency`.
    source : int
        The index of the atom from which the distances are measured.
    max_depth : int, default=3
        The maximum number of bonds. A value of 3 includes every 1-4 partner.

    Returns
    -------
    dict of int to int
        The distance in bonds for each atom index that was reached, including ``source`` with 0.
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
    Determine the global 1-4 scale factors from the existing exceptions of a force.

    The Coulomb factor is ``chargeProd / (q_i q_j)`` and the Lennard-Jones factor is ``epsilon /
    sqrt(epsilon_i epsilon_j)``. Both are averaged over the exceptions with sufficiently large
    products.

    Parameters
    ----------
    nonbondedForce : openmm.NonbondedForce
        The force from whose exceptions the scale factors are determined.
    particle_params : list of tuple of float
        The ``(charge, sigma, epsilon)`` of every particle in OpenMM MD units, in the order of the
        particle indices.
    tolerance : float
        The relative spread that is allowed for uniform factors.

    Returns
    -------
    tuple of (float or None, float or None)
        ``(coulomb14scale, lj14scale)``. An entry is ``None`` if no exception determines it.

    Raises
    ------
    ValueError
        If one of the factors is not uniform across the force. The force field then does not use a
        single global 1-4 scale, and the values calculated for the states would be wrong.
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
        """Return the mean of the scale factors, or None if there are none. Raise an error if they
        are not uniform."""
        if not values:
            return None
        lo, hi = min(values), max(values)
        if hi - lo > tolerance * max(1.0, abs(hi)):
            raise ValueError(
                f"The NonbondedForce does not have one global {name} 1-4 scale factor (found values from {lo:.6g} "
                f"to {hi:.6g}). The exceptions of the states can only be calculated for a uniform scale factor "
                "with Lorentz-Berthelot combining rules. This force field is therefore not supported."
            )
        return sum(values) / len(values)

    return _uniform(coulomb_scales, "Coulomb"), _uniform(lj_scales, "Lennard-Jones")


def _changing_atom_indices(site) -> set:
    """
    Return the indices of the atoms of a site whose nonbonded parameters differ between its states.

    An exception depends on the state only if it contains one of these atoms. The indices therefore
    determine which exceptions :func:`bindNonbondedExceptions` calculates. Atoms with the same
    ``(charge, sigma, epsilon)`` in every state are not included.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue, whose atoms already have their indices in a topology.

    Returns
    -------
    set of int
        The topology indices of the atoms whose parameters change between the states.

    Raises
    ------
    RuntimeError
        If an atom has no topology index, because the site was never bound to a system.
    """
    params_by_index: Dict[int, set] = {}
    for state in site.protonationStates:
        for atom in state.atoms:
            index = atom.index
            if index is None:
                raise RuntimeError(
                    f"Atom {atom.name!r} of residue {site.residueName} has no topology index, because the site "
                    "was never bound to a topology. Take the sites from CpHModeller.getTitrationSites()."
                )
            params_by_index.setdefault(index, set()).add((
                atom.nonbondedParams.charge,
                atom.nonbondedParams.sigma,
                atom.nonbondedParams.epsilon,
            ))
    return {idx for idx, values in params_by_index.items() if len(values) > 1}


def _shared_atom_parameters(site) -> Dict[int, Tuple[float, float, float]]:
    """Return the atoms of a site that have the same ``(charge, sigma, epsilon)`` in every state,
    with this value."""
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
    Set the atoms that have the same parameters in every state of their site to these parameters.

    This is needed for atoms that have other parameters in the force. Every scaled 1-4 exception
    that contains one of them is calculated again. ``particle_params`` and ``exception_by_pair`` are
    updated in place, so that the caller continues with the corrected build state.

    The other atom of such a pair can change with the state of its own site. The exception is then
    calculated here with the build value of this atom, and its values for the states follow later.
    If both atoms are corrected here and belong to two sites, their exception does not depend on
    either state.

    The function returns the corrected atoms and their parameters. The result is empty if every
    state agrees with the force, as for a force field whose templates have the parameters of one of
    the states.

    Raises
    ------
    ValueError
        If an exception that has to be calculated again does not follow a uniform 1-4 scale with
        Lorentz-Berthelot combining of the particle parameters in the force. Every calculation here
        assumes this model, and the parameters of another force field would be overwritten without a
        message. For the atoms that change with the state, the model is checked later.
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
            # The exception in the force must follow the 1-4 model with the build parameters.
            # Otherwise the calculation below would replace a value that the force field has chosen,
            # without a message.
            cp_build, sigma_build, eps_build = _reconstruct_14_exception(
                p1, p2, build, coulomb14scale, lj14scale)
            no_well = eps_build == 0.0 and eps_force <= _EXCEPTION_EPSILON_FLOOR
            if (abs(cp_build - cp_force) > tolerance * max(1.0, abs(cp_force))
                    or (not no_well and abs(sigma_build - sigma_force) > tolerance * max(1.0, abs(sigma_force)))
                    or abs(eps_build - eps_force) > tolerance * max(1.0, abs(eps_force))):
                raise ValueError(
                    f"The 1-4 exception {exc_index} (atoms {p1}, {p2}) contains an atom whose parameters are the "
                    "same in all states, but it does not follow the uniform 1-4 scale with Lorentz-Berthelot "
                    f"combining rules. (chargeProd, sigma, epsilon) is ({cp_force:.6g}, {sigma_force:.6g}, "
                    f"{eps_force:.6g}) in the force and ({cp_build:.6g}, {sigma_build:.6g}, {eps_build:.6g}) "
                    "according to the particle parameters. The exception can therefore not be converted to the "
                    "parameters of the states.")
            charge_prod, sigma, epsilon = _reconstruct_14_exception(
                p1, p2, particle_params, coulomb14scale, lj14scale)
            nonbondedForce.setExceptionParameters(exc_index, p1, p2, charge_prod, sigma, epsilon)
            exception_by_pair[pair] = (exc_index, charge_prod, sigma, epsilon)
    return rebased


def _reconstruct_14_exception(idx1, idx2, particle_params, coulomb14scale, lj14scale,
                              state_params=None):
    """
    Calculate the parameters of a scaled 1-4 exception for one protonation state.

    The charge product is ``coulomb14scale * q_i * q_j``. The Lennard-Jones term uses
    Lorentz-Berthelot combining, in which sigma is the arithmetic mean and epsilon is the geometric
    mean multiplied by ``lj14scale``. ``state_params`` contains the parameters of the atoms that
    belong to the state. Every other particle keeps its value from the build state, which does not
    depend on the protonation state. With ``state_params=None``, the exception of the build state is
    calculated. This is used to check the result against the force.

    Parameters
    ----------
    idx1, idx2 : int
        The particle indices of the two atoms of the exception.
    particle_params : list of tuple of float
        The ``(charge, sigma, epsilon)`` of every particle in OpenMM MD units, in the order of the
        particle indices.
    coulomb14scale : float or None
        The global Coulomb 1-4 scale factor. It is ``None`` only if no exception determined it.
    lj14scale : float or None
        The global Lennard-Jones 1-4 scale factor. It is ``None`` only if no exception determined
        it.
    state_params : dict of int to tuple of float, optional
        The ``(charge, sigma, epsilon)`` of each atom in the state for which the exception is
        calculated. With the default ``None``, the values of the build state in ``particle_params``
        are used for both atoms.

    Returns
    -------
    tuple of float
        The ``(chargeProduct, sigma, epsilon)`` of the exception for this state.

    Raises
    ------
    ValueError
        If a term is not zero and its scale factor could not be determined from the force.
    """
    def _params(idx):
        """Return the (charge, sigma, epsilon) of atom ``idx`` in the state, or in the build state
        if the state does not contain it."""
        if state_params is not None and idx in state_params:
            return state_params[idx]
        return particle_params[idx]

    q1, s1, e1 = _params(idx1)
    q2, s2, e2 = _params(idx2)
    q_product = q1 * q2
    eps_product = e1 * e2
    if abs(q_product) > 0.0 and coulomb14scale is None:
        raise ValueError("The Coulomb 1-4 scale factor, which is needed to calculate a titratable exception, "
                         "could not be determined from the force.")
    if eps_product > 0.0 and lj14scale is None:
        raise ValueError("The Lennard-Jones 1-4 scale factor, which is needed to calculate a titratable "
                         "exception, could not be determined from the force.")
    chargeProduct = (coulomb14scale or 0.0) * q_product
    sigma = 0.5 * (s1 + s2)
    epsilon = (lj14scale or 0.0) * sqrt(eps_product) if eps_product > 0.0 else 0.0
    return chargeProduct, sigma, epsilon


# The lowest epsilon that is stored for a 1-4 exception (kJ/mol). If a dummy proton has no charge,
# its 1-4 exception has chargeProd == 0 and epsilon == 0, and OpenMM treats it as a pure exclusion.
# The division into excluded and non-excluded exceptions is fixed when the Context is created. In
# OpenMM 8.2.x, updateParametersInContext refuses to move an exception from one group to the other
# ("The number of non-excluded exceptions has changed"). OpenMM 8.5.x is less strict and allows a
# non-excluded exception to have only zero values. With this tiny epsilon, every exception that can
# be switched is non-excluded in every state. The division then never changes, and both versions
# behave in the same way.
#
# An exception with the lowest epsilon is stored with sigma 0, so it contributes exactly nothing to
# the energy in that state. A pair without a Lennard-Jones well has no length scale, and the sigma
# of its atoms is arbitrary. OpenMM gives a proton without a well sigma = 1 nm. Because of the
# factor (sigma/r)^12, the lowest epsilon would then contribute about 5e-5 kJ/mol per pair. This
# would be a constant for states that keep their Lennard-Jones parameters, but it would depend on
# the state for a residue whose heavy atoms change theirs. With sigma 0, the lowest epsilon has no
# thermodynamic effect in any force field. It cancels exactly in every free energy difference from
# NCMC or from charging.
_EXCEPTION_EPSILON_FLOOR = 1e-10


def bindNonbondedExceptions(nonbondedForce, topology, titrationSites,
                            tolerance: float = 1e-5, moved: Collection[int] = ()) -> None:
    """
    Give every protonation state its parameters for the scaled 1-4 exceptions.

    For each titration site, the function selects the exceptions of the ``NonbondedForce`` that
    fulfill both of these conditions:

    * The exception is a scaled 1-4 interaction, so its atoms are exactly three bonds apart.
    * It contains an atom whose parameters change between the states of the site.

    It then calculates the ``(chargeProd, sigma, epsilon)`` of these exceptions for every state.
    Each site gets new states that contain the values as
    :attr:`~protonica.titration_data.ProtonationState.exceptions`. The method
    :meth:`~protonica.offsets.ProtonationLambdas.register` turns them into exception parameter
    offsets. The discrete and the NCMC switches change the global parameters of the site. The 1-4
    terms therefore always change together with the particle parameters when a residue is protonated
    or deprotonated.

    Exclusions (1-2 and 1-3 pairs) are skipped. Their ``chargeProd`` and ``epsilon`` are zero in
    every state, so they never have to be updated. The function can be called again, because each
    call determines the exceptions anew. There are no exceptions for a force that defines none, or
    for a site whose atoms never change their parameters.

    Some atoms have the same parameters in every state of their site, but the force was built with
    other values. This happens if the charges of a residue template are not those of any state. For
    example, the titratable templates of ff19SB-constph.xml keep the charges of ff19SB for residues
    that are not titrated. These atoms are first set to the parameters of the states. Their particle
    parameters and every scaled 1-4 exception that contains one of them are changed in the force.
    This is done only once, because no state changes them. It is the only change that the function
    makes to the force itself.

    Parameters
    ----------
    nonbondedForce : openmm.NonbondedForce
        The force whose exceptions are read and for which the values of the states are calculated.
        Its current particle parameters define the "build" state, from which the 1-4 scale factors
        are determined and checked.
    topology : openmm.app.Topology
        The topology with the bonds from which the 1-2, 1-3 and 1-4 pairs are found. Its atom
        indices must be the same as those of ``nonbondedForce``.
    titrationSites : list of TitrationSite
        The sites that get states with the calculated exceptions. Their atoms must have their
        indices in ``topology``, like those from
        :meth:`protonica.modeller.CpHModeller.getTitrationSites`.
    tolerance : float, default=1e-5
        The relative tolerance for the check that the 1-4 scale factors are uniform. It is also used
        for the check that the calculation reproduces the exceptions of the force in the build
        state.
    moved : collection of int, optional
        The exceptions that need no values for the states, because another force contains their
        Coulomb part and their Lennard-Jones part is the same in every state. They are returned by
        :meth:`ReplacedTerms.movedExceptions()
        <protonica.stateterms.ReplacedTerms.movedExceptions>`.

    Raises
    ------
    ValueError
        If the 1-4 scale factors of the force are not uniform, or if the calculation does not
        reproduce the exceptions of the force in the build state. In the second case, the force
        field does not follow the model of a uniform scale with Lorentz-Berthelot combining that
        this function assumes.
    NotImplementedError
        If a scaled 1-4 exception connects titratable atoms of two different sites and is not in
        ``moved``. Its parameters would depend on the states of both sites.
    """
    # The function can be called again, because the result of an earlier call is not used. The
    # states are replaced at the end, either all of them or none.
    found: List[List[List[ExceptionParams]]] = [[[] for _ in site.protonationStates] for site in titrationSites]

    def bind() -> None:
        for site, ofStates in zip(titrationSites, found):
            site.protonationStates = [replace(state, exceptions=own) for state, own in zip(site.protonationStates, ofStates)]

    if nonbondedForce.getNumExceptions() == 0:
        bind()
        return

    # Particle parameters of the build state, as plain floats in OpenMM MD units (e, nm, kJ/mol).
    particle_params: List[Tuple[float, float, float]] = []
    for i in range(nonbondedForce.getNumParticles()):
        charge, sigma, epsilon = nonbondedForce.getParticleParameters(i)
        particle_params.append((
            charge.value_in_unit(elementary_charge),
            sigma.value_in_unit(nanometer),
            epsilon.value_in_unit(kilojoule_per_mole),
        ))

    # For each pair of particles with an exception, store the index of the exception and its
    # parameters in the build state. A 1-4 pair can then be assigned to the exception that OpenMM
    # has already created.
    exception_by_pair: Dict[frozenset, Tuple[int, float, float, float]] = {}
    for k in range(nonbondedForce.getNumExceptions()):
        p1, p2, charge_prod, sigma, epsilon = nonbondedForce.getExceptionParameters(k)
        exception_by_pair[frozenset((p1, p2))] = (
            k,
            charge_prod.value_in_unit(elementary_charge ** 2),
            sigma.value_in_unit(nanometer),
            epsilon.value_in_unit(kilojoule_per_mole),
        )

    # Find the atoms whose parameters change between the states of each site, and store the site of
    # each of them. Only exceptions with such an atom depend on the state.
    changing_by_site: List[set] = []
    site_of_changing: Dict[int, int] = {}
    for site_id, site in enumerate(titrationSites):
        changing = _changing_atom_indices(site)
        changing_by_site.append(changing)
        for idx in changing:
            site_of_changing[idx] = site_id

    adjacency = _bond_adjacency(topology)
    coulomb14scale, lj14scale = _extract_nonbonded_14_scales(
        nonbondedForce, particle_params, tolerance)

    # Some atoms have the same parameters in every state of their site, but the force was built with
    # other values. This is the case in a force field whose residue templates have other charges
    # than their states. For example, ff19SB-constph.xml keeps the charges of ff19SB in its
    # titratable templates, for residues that are not titrated, while its states have constant-pH
    # charges. ProtonationLambdas.register sets the particle parameters of these atoms to the value
    # of the states. There is no offset for them, so no exceptions of the states would contain this
    # value.
    #
    # The particle parameters and every scaled 1-4 exception of these atoms are therefore set here
    # once, with the 1-4 scale factors of the build state. The calculation for the states below, and
    # its check, then start from a consistent force.
    _rebaseSharedParameters(nonbondedForce, titrationSites, particle_params, exception_by_pair,
                            adjacency, coulomb14scale, lj14scale, tolerance)

    for site_id, site in enumerate(titrationSites):
        changing = changing_by_site[site_id]
        if not changing:
            continue

        # Collect the 1-4 exceptions of this site that depend on its state. The index is the key, so
        # each of them is stored only once.
        relevant: Dict[int, Tuple[int, int]] = {}
        for atom_index in changing:
            for other, distance in _distances_within(adjacency, atom_index).items():
                if distance != 3:
                    continue                       # exclusions (1-2 and 1-3) never change
                pair = frozenset((atom_index, other))
                if pair not in exception_by_pair:
                    continue                       # excluded because of a ring, or not an exception
                if exception_by_pair[pair][0] in moved:
                    continue                       # a force of protonica.stateterms uses the global parameters of both sites
                if site_of_changing.get(other, site_id) != site_id:
                    raise NotImplementedError(
                        "A scaled 1-4 exception connects titratable atoms of two different sites (atoms "
                        f"{atom_index} and {other}), which is not supported here. protonica.stateterms handles "
                        "the Coulomb part of such pairs with a custom force. Pass the pairs that it has moved."
                    )
                # The other atom can belong to another site. If it has the same parameters in every
                # state of that site, the pair depends only on the state of this site.
                relevant[exception_by_pair[pair][0]] = (atom_index, other)

        if not relevant:
            continue

        # Check that the calculation reproduces the exceptions of the force in the build state. If
        # it does not, the force does not follow the model of a uniform scale with Lorentz-Berthelot
        # combining.
        for exc_index, (p1, p2) in relevant.items():
            _, cp_force, sigma_force, eps_force = exception_by_pair[frozenset((p1, p2))]
            cp_recon, sigma_recon, eps_recon = _reconstruct_14_exception(
                p1, p2, particle_params, coulomb14scale, lj14scale)
            # A pair without a Lennard-Jones well has no length scale. Its sigma comes from the
            # combining rule, or it is 0 if the exceptions were registered before (see
            # _EXCEPTION_EPSILON_FLOOR).
            no_well = eps_recon == 0.0 and eps_force <= _EXCEPTION_EPSILON_FLOOR
            if (abs(cp_recon - cp_force) > tolerance * max(1.0, abs(cp_force))
                    or (not no_well and abs(sigma_recon - sigma_force) > tolerance * max(1.0, abs(sigma_force)))
                    or abs(eps_recon - eps_force) > tolerance * max(1.0, abs(eps_force))):
                raise ValueError(
                    f"The calculated 1-4 exception {exc_index} (atoms {p1}, {p2}) does not match the value of the "
                    f"force for the initial state. (chargeProd, sigma, epsilon) is ({cp_recon:.6g}, "
                    f"{sigma_recon:.6g}, {eps_recon:.6g}) from the calculation and ({cp_force:.6g}, "
                    f"{sigma_force:.6g}, {eps_force:.6g}) in the force. The force field does not follow the "
                    "uniform 1-4 scale with Lorentz-Berthelot combining rules that the calculation assumes."
                )

        # Collect the parameters of the atoms once for each state. They are used for all exceptions
        # below.
        state_param_maps = [
            {atom.index: (atom.nonbondedParams.charge,
                          atom.nonbondedParams.sigma,
                          atom.nonbondedParams.epsilon)
             for atom in state.atoms}
            for state in site.protonationStates
        ]

        # The outer loop runs over the sorted exceptions and the inner loop over the states, so that
        # every state has them in the same order.
        for exc_index in sorted(relevant):
            p1, p2 = relevant[exc_index]
            for ofState, state_params in zip(found[site_id], state_param_maps):
                charge_prod, sigma, epsilon = _reconstruct_14_exception(
                    p1, p2, particle_params, coulomb14scale, lj14scale, state_params)
                # Without its proton, an exception has chargeProd == epsilon == 0. The lowest
                # epsilon prevents it from becoming a pure exclusion, so the exclusions of the
                # Context are the same in every state. OpenMM 8.2 requires this, and it does no harm
                # in 8.5. A pair without a well gets sigma 0, so the lowest epsilon adds exactly
                # nothing. See _EXCEPTION_EPSILON_FLOOR.
                if epsilon == 0.0:
                    sigma = 0.0
                ofState.append(ExceptionParams(
                    exceptionIndex=exc_index,
                    particle1=p1,
                    particle2=p2,
                    chargeProduct=charge_prod,
                    sigma=sigma,
                    epsilon=max(epsilon, _EXCEPTION_EPSILON_FLOOR),
                ))
    bind()

"""
stateterms.py: Switches the bonded, CMAP and shared 1-4 terms that change with a protonation state.

The nonbonded parameters of a protonation state (charge, sigma, epsilon, and the 1-4 exceptions
within a site) are switched with parameter offsets of the ``NonbondedForce``
(:mod:`protonica.offsets`). In some force fields, the protonation states also differ in their atom
types. Other terms then change as well:

* the bonded terms between the atoms whose type changes
* the CMAP map of the residue
* the charge product of the scaled 1-4 pairs that two titratable residues share if they are bonded
  to each other, which depends on the states of both residues

This module switches these terms with the same global parameters as the offsets:

* Bonds, angles and torsions whose parameters differ between the states of a site are moved out of
  the harmonic and periodic forces. Each site gets one ``CustomBondForce``, ``CustomAngleForce`` and
  ``CustomTorsionForce`` for them. Their parameters are linear combinations of the values of the
  states, with the weights of the states as coefficients.
* A CMAP map that differs between the states is moved into a ``CustomCompoundBondForce``. This force
  combines the maps of the states, which are tabulated as periodic two-dimensional functions.
* If the two atoms of a scaled 1-4 pair belong to two different sites and both change their charge,
  the Coulomb part of the pair is moved into a ``CustomBondForce``. This force depends on the global
  parameters of both sites. The Lennard-Jones part of the pair stays in the exception.

The custom forces use the same global parameters ``protonica_lambda_<site>_<state>`` as the offsets.
The NCMC program on the device therefore switches them without any change, and the work, which is
calculated from the total energy, includes them. Every vertex of a switch is the residue of the
force field in this state, plus the bonded terms of the dummy protons. The original entries are set
to zero in place, so the reference state is reproduced if all global parameters are zero, as for the
offsets. If the states of a force field differ only in their charges, this module has nothing to do,
and the System is not changed.

The System is built from the residue template of the force field, whose atom types do not have to be
those of any state. In the carboxylates with four placements, for example, both oxygens have the
hydroxyl type in the template, so that every proton is bonded. In each state, they have the types of
the carboxylate or of the acid. The terms that do not change with the state are therefore also
adjusted to the states. This applies to the terms between the atoms of the residue:

* A term that has the same parameters in every state gets these parameters in the System.
* If the System does not have such a term, it is added. A bond, or an angle that HAngles constrains,
  becomes a constraint if the System constrains terms of its kind. Otherwise it becomes a harmonic
  term.
* If the System has the term as a constraint, the constraint is kept, with the distance that follows
  from the states.
* An angle or torsion of the System that exists in no state is set to zero, and a bond that exists
  in no state is an error. This does not apply to terms that contain two or more titratable protons,
  such as the angle between the two dummies on one carboxyl oxygen. No state has these terms,
  because the protons are never real at the same time. They are kept as the template builds them.

The terms of the states come from :class:`~protonica.cphforcefield.CpHForceField`, which derives
them from the force field if the states of a residue have different atom types. They are stored in
the :class:`~protonica.titration_data.ProtonationState` objects of each site.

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

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import openmm as mm
from openmm import app
from openmm import unit as u

from .nonbondedexceptions import _bond_adjacency, _distances_within, _extract_nonbonded_14_scales
from .offsets import ProtonationLambdas
from .titration_data import TitrationSite, bondedTermTables, orientedKey, stateDependentTerms

_TWO_PI = 2.0 * math.pi
# 1/(4 pi eps0) in kJ/mol nm / e^2, as defined in SimTKOpenMMRealType.h of OpenMM
_ONE_4PI_EPS0 = 138.93545764438198


@dataclass
class ReplacedTerms:
    """The terms that :func:`attachStateDependentTerms` has moved into custom forces, for
    inspection."""
    bonds: Dict[int, List[int]] = field(default_factory=dict)       # for each site, the bond entries that were set to zero
    angles: Dict[int, List[int]] = field(default_factory=dict)
    torsions: Dict[int, List[int]] = field(default_factory=dict)
    cmap: Dict[int, int] = field(default_factory=dict)              # for each site, the CMAP entry that was redirected
    forces: Dict[int, List[mm.Force]] = field(default_factory=dict)  # for each site, the custom forces that were added
    # For each pair of sites, the exception entries whose charge product was moved to a custom
    # force.
    crossSite: Dict[Tuple[int, int], List[int]] = field(default_factory=dict)
    crossSiteForces: List[mm.Force] = field(default_factory=list)
    # For each site, the (kind, atom names, action) of every term that does not change with the
    # state and was set, added or zeroed.
    reconciled: Dict[int, List[Tuple[str, Tuple[str, ...], str]]] = field(default_factory=dict)

    def movedExceptions(self) -> List[int]:
        """Return the exceptions whose Coulomb part is in a custom force, for
        :func:`~protonica.nonbondedexceptions.bindNonbondedExceptions`."""
        return sorted(entry for entries in self.crossSite.values() for entry in entries)

    def isEmpty(self) -> bool:
        return (not (self.forces and any(self.forces.values())) and not self.crossSiteForces
                and not any(self.reconciled.values()))


def _weights(names: Sequence[str], n_states: int, reference: int) -> List[str]:
    """Return the weights of the states as expressions of the global parameters of the site. The
    weight of the reference state is 1 minus the sum of the others."""
    weights, k = [], 0
    for s in range(n_states):
        if s == reference:
            weights.append("(1" + "".join(f"-{n}" for n in names) + ")" if names else "1")
        else:
            weights.append(names[k])
            k += 1
    return weights


def _periodic_grid(size: int, energies: Sequence[float]) -> Tuple[int, List[float]]:
    """Return a CMAP grid as a (size+1)^2 grid that closes the period. The angles of the CMAP grid
    start at 0 and have steps of 2pi/size."""
    n = size + 1
    values = [0.0] * (n * n)
    for j in range(n):
        for i in range(n):
            values[i + n * j] = float(energies[(i % size) + size * (j % size)])
    return n, values


def _neighbor_indices(topology: app.Topology, residue) -> Dict[str, int]:
    """Return the indices of ``-C`` and ``+N``, the neighbors of a residue through its peptide
    bonds."""
    found: Dict[str, int] = {}
    for a, b in topology.bonds():
        for x, y in ((a, b), (b, a)):
            if x.residue is residue and y.residue is not residue:
                if x.name == "N" and y.name == "C":
                    found["-C"] = y.index
                elif x.name == "C" and y.name == "N":
                    found["+N"] = y.index
    return found


def attachStateDependentTerms(system: mm.System, topology: app.Topology,
                              titrationSites: Sequence[TitrationSite]) -> ReplacedTerms:
    """
    Move the terms that change with the protonation state into custom forces.

    This includes every bonded and CMAP term whose parameters differ between the states of a site.
    It also includes the Coulomb part of every scaled 1-4 pair that two sites share, if both atoms
    change their charge. The custom forces combine the values of the states with the global
    parameters of the sites. The terms that do not change are adjusted to the states, because the
    atom types in the template of the System can differ from those of every state (see the
    documentation of the module).

    The function must be called before the ``Context`` is created, before
    :func:`~protonica.nonbondedexceptions.bindNonbondedExceptions` and before
    :meth:`~protonica.offsets.ProtonationLambdas.register`. The reference state is state 0 of every
    site, as in the last of these. The default values of the global parameters in the custom forces
    select the current state of each site. The class :class:`~protonica.cphsimulation.CpHSimulation`
    keeps them equal to those of the offsets.

    Parameters
    ----------
    system : openmm.System
        The System that was built from the topology. It is modified in place.
    topology : openmm.app.Topology
        The topology to which the sites belong. It is used to find the neighbors through the peptide
        bonds.
    titrationSites : sequence of TitrationSite
        The sites, with the atom indices of the topology, in the order in which the simulation uses
        them.

    Returns
    -------
    ReplacedTerms
        The terms that were moved. It is empty for a force field whose states differ only in their
        charges.

    Raises
    ------
    RuntimeError
        If the System already contains the forces of an earlier call.
    ValueError
        In the following cases:

        * A bond or angle that changes with the state is constrained. This happens with
          ``constraints=AllBonds`` or ``HAngles`` for histidine and the carboxylates.
        * An angle that is the same in every state is a constraint, but one of its bonds changes
          with the state.
        * A state has no parameters for a bond or angle that another state has.
        * A torsion has the same periodicity twice in one state.
        * The System has no force of the kind that a term needs, or no entry for a CMAP term that
          changes with the state.
        * The two dihedrals of a CMAP term do not share their middle atoms.
        * A site has no neighbor for a term that needs one.
        * A bond of the System has parameters in no state.
        * Two sites share 1-4 pairs, and the force has no single Coulomb scale factor for such
          pairs.
    NotImplementedError
        If two sites share a 1-4 pair in which a Lennard-Jones parameter of one of the atoms
        changes.
    """
    already = [f.getName() for f in system.getForces() if f.getName().startswith("protonica_state_")]
    if already:
        raise RuntimeError(
            f"attachStateDependentTerms was already called on this System, because {already[0]!r} is present. It "
            "must be called exactly once, before bindNonbondedExceptions and ProtonationLambdas.register.")
    lambdas = ProtonationLambdas(titrationSites)
    bond_force = angle_force = torsion_force = cmap_force = None
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce) and bond_force is None:
            bond_force = force
        elif isinstance(force, mm.HarmonicAngleForce) and angle_force is None:
            angle_force = force
        elif isinstance(force, mm.PeriodicTorsionForce) and torsion_force is None:
            torsion_force = force
        elif isinstance(force, mm.CMAPTorsionForce) and cmap_force is None:
            cmap_force = force
    bond_entries: Dict[Tuple[int, int], int] = {}
    if bond_force is not None:
        for b in range(bond_force.getNumBonds()):
            p1, p2, _, _ = bond_force.getBondParameters(b)
            bond_entries[tuple(sorted((p1, p2)))] = b
    angle_entries: Dict[Tuple[int, ...], int] = {}
    if angle_force is not None:
        for a in range(angle_force.getNumAngles()):
            p1, p2, p3 = angle_force.getAngleParameters(a)[:3]
            angle_entries[min((p1, p2, p3), (p3, p2, p1))] = a
    torsion_entries: Dict[Tuple[int, ...], List[int]] = {}
    if torsion_force is not None:
        for t in range(torsion_force.getNumTorsions()):
            p1, p2, p3, p4 = torsion_force.getTorsionParameters(t)[:4]
            torsion_entries.setdefault(min((p1, p2, p3, p4), (p4, p3, p2, p1)), []).append(t)
    cmap_entries: Dict[Tuple[int, ...], int] = {}
    if cmap_force is not None:
        for t in range(cmap_force.getNumTorsions()):
            cmap_entries[tuple(cmap_force.getTorsionParameters(t)[1:9])] = t
    constrained_pairs: Dict[Tuple[int, int], int] = {}
    for c in range(system.getNumConstraints()):
        p1, p2, _ = system.getConstraintParameters(c)
        constrained_pairs[tuple(sorted((p1, p2)))] = c
    residues = {r.index: r for r in topology.residues()}
    replaced = ReplacedTerms()
    zero_map = None
    for siteIndex, site in enumerate(titrationSites):
        states = site.protonationStates
        replaced.forces[siteIndex] = []
        replaced.reconciled[siteIndex] = []
        if not any(s.bonds or s.angles or s.torsions or s.cmap is not None for s in states):
            continue                                        # a definition that contains only charges
        keys = stateDependentTerms(site)
        tables = [bondedTermTables(s) for s in states]
        residue = residues[site.residueIndex]
        index_of = {a.name: a.index for a in residue.atoms()}
        index_of.update(_neighbor_indices(topology, residue))
        names = lambdas.siteNames(siteIndex)
        reference = lambdas._reference_index(site)
        weights = _weights(names, len(states), reference)
        defaults = lambdas.vertex(siteIndex, site.currentState)
        added: List[mm.Force] = []

        def add_globals(force):
            for name in names:
                force.addGlobalParameter(name, defaults[name])

        def indices(key):
            try:
                return tuple(index_of[n] for n in key)
            except KeyError as exc:
                raise ValueError(f"{site.label}: there is no atom {exc} for the term {key} (a terminal residue "
                                 "has no neighbor on that side)") from exc

        if keys["bonds"]:
            if bond_force is None:
                raise ValueError("the System has no HarmonicBondForce for the state-dependent bonds")
            kk = " + ".join(f"{w}*k{s}" for s, w in enumerate(weights))
            rr = " + ".join(f"{w}*r{s}" for s, w in enumerate(weights))
            force = mm.CustomBondForce(f"0.5*kk*(r-rr)^2; kk = {kk}; rr = {rr}")
            for s in range(len(states)):
                force.addPerBondParameter(f"k{s}")
                force.addPerBondParameter(f"r{s}")
            add_globals(force)
            zeroed = []
            for key in keys["bonds"]:
                idx = tuple(sorted(indices(key)))
                if idx in constrained_pairs:
                    raise ValueError(
                        f"{site.label}: the bond {key} is constrained, but a bond whose parameters change with "
                        "the protonation state must be flexible. constraints=HBonds keeps the bonds between "
                        "heavy atoms flexible, but AllBonds and HAngles do not")
                if idx in bond_entries:                     # the template may lack a parameter for it
                    entry = bond_entries[idx]
                    p1, p2, r0, k = bond_force.getBondParameters(entry)
                    bond_force.setBondParameters(entry, p1, p2, r0, 0.0)
                    zeroed.append(entry)
                per = []
                for s, t in enumerate(tables):
                    if key not in t["bonds"]:
                        raise ValueError(f"{site.label}: state {s} has no "
                                         f"parameters for the bond {key}, which another state has")
                    length, ks = t["bonds"][key]
                    per += [ks, length]
                force.addBond(idx[0], idx[1], per)
            force.setName(f"protonica_state_bonds_{siteIndex}")
            force.setForceGroup(bond_force.getForceGroup())
            system.addForce(force)
            added.append(force)
            replaced.bonds[siteIndex] = zeroed
        if keys["angles"]:
            if angle_force is None:
                raise ValueError("the System has no HarmonicAngleForce for the state-dependent angles")
            kk = " + ".join(f"{w}*k{s}" for s, w in enumerate(weights))
            tt = " + ".join(f"{w}*t{s}" for s, w in enumerate(weights))
            force = mm.CustomAngleForce(f"0.5*kk*(theta-tt)^2; kk = {kk}; tt = {tt}")
            for s in range(len(states)):
                force.addPerAngleParameter(f"k{s}")
                force.addPerAngleParameter(f"t{s}")
            add_globals(force)
            zeroed = []
            for key in keys["angles"]:
                idx = indices(key)
                oriented = min(idx, idx[::-1])
                if tuple(sorted((idx[0], idx[2]))) in constrained_pairs:
                    raise ValueError(
                        f"{site.label}: the angle {key} is constrained, but an angle whose parameters change with "
                        "the protonation state must be flexible. Create the System with constraints=HBonds or "
                        "without constraints")
                if oriented in angle_entries:               # the template may lack a parameter for it
                    entry = angle_entries[oriented]
                    p1, p2, p3, t0, k = angle_force.getAngleParameters(entry)
                    angle_force.setAngleParameters(entry, p1, p2, p3, t0, 0.0)
                    zeroed.append(entry)
                per = []
                for s, t in enumerate(tables):
                    if key not in t["angles"]:
                        raise ValueError(f"{site.label}: state {s} has no "
                                         f"parameters for the angle {key}, which another state has")
                    angle, ks = t["angles"][key]
                    per += [ks, angle]
                force.addAngle(idx[0], idx[1], idx[2], per)
            force.setName(f"protonica_state_angles_{siteIndex}")
            force.setForceGroup(angle_force.getForceGroup())
            system.addForce(force)
            added.append(force)
            replaced.angles[siteIndex] = zeroed
        if keys["torsions"]:
            if torsion_force is None:
                raise ValueError("the System has no PeriodicTorsionForce for the state-dependent torsions")
            kk = " + ".join(f"{w}*k{s}" for s, w in enumerate(weights))
            pp = " + ".join(f"{w}*p{s}" for s, w in enumerate(weights))
            force = mm.CustomTorsionForce(f"kk*(1+cos(n*theta-pp)); kk = {kk}; pp = {pp}")
            force.addPerTorsionParameter("n")
            for s in range(len(states)):
                force.addPerTorsionParameter(f"k{s}")
                force.addPerTorsionParameter(f"p{s}")
            add_globals(force)
            zeroed = []
            for key in keys["torsions"]:
                idx = indices(key)
                for entry in torsion_entries.get(min(idx, idx[::-1]), []):
                    p1, p2, p3, p4, n, phase, k = torsion_force.getTorsionParameters(entry)
                    torsion_force.setTorsionParameters(entry, p1, p2, p3, p4, n, phase, 0.0)
                    zeroed.append(entry)
                periodicities = sorted({n for t in tables for (n, _, _) in t["torsions"].get(key, [])})
                for n in periodicities:
                    per = [float(n)]
                    phase_any = next(ph for t in tables for (nn, ph, _) in t["torsions"].get(key, []) if nn == n)
                    for t in tables:
                        terms = [(ph, k) for (nn, ph, k) in t["torsions"].get(key, []) if nn == n]
                        if len(terms) > 1:
                            raise ValueError(f"{key}: periodicity {n} appears twice in one state")
                        ph, k = terms[0] if terms else (phase_any, 0.0)
                        per += [k, ph]
                    force.addTorsion(idx[0], idx[1], idx[2], idx[3], per)
            force.setName(f"protonica_state_torsions_{siteIndex}")
            force.setForceGroup(torsion_force.getForceGroup())
            system.addForce(force)
            added.append(force)
            replaced.torsions[siteIndex] = zeroed
        if keys["cmap"]:
            if cmap_force is None:
                raise ValueError("the System has no CMAPTorsionForce for the state-dependent CMAP")
            idx = indices(keys["cmap"][0])
            if idx[4:7] != idx[1:4]:
                raise ValueError(f"{site.label}: the CMAP dihedrals do not have their middle atoms in common, but "
                                 "only backbone phi/psi maps are supported")
            if idx not in cmap_entries:
                raise ValueError(f"{site.label}: its CMAP term is not in the System")
            entry = cmap_entries[idx]
            if zero_map is None:
                size = cmap_force.getMapParameters(0)[0]
                zero_map = cmap_force.addMap(size, [0.0] * (size * size))
            cmap_force.setTorsionParameters(entry, zero_map, *idx)
            terms = " + ".join(f"{w}*cmap{s}(phiw, psiw)" for s, w in enumerate(weights))
            force = mm.CustomCompoundBondForce(
                5, f"{terms}; phiw = phi + {_TWO_PI!r}*step(-phi); psiw = psi + {_TWO_PI!r}*step(-psi); "
                   f"phi = dihedral(p1,p2,p3,p4); psi = dihedral(p2,p3,p4,p5)")
            for s, state in enumerate(states):
                n, values = _periodic_grid(state.cmap.size, state.cmap.energies)
                function = mm.Continuous2DFunction(n, n, values, 0.0, _TWO_PI, 0.0, _TWO_PI, True)
                force.addTabulatedFunction(f"cmap{s}", function)
            add_globals(force)
            force.addBond([idx[0], idx[1], idx[2], idx[3], idx[7]], [])   # -C, N, CA, C, +N
            force.setName(f"protonica_state_cmap_{siteIndex}")
            force.setForceGroup(cmap_force.getForceGroup())
            system.addForce(force)
            added.append(force)
            replaced.cmap[siteIndex] = entry
        replaced.forces[siteIndex] = added
        replaced.reconciled[siteIndex] = _reconcileConstantTerms(
            system, site, residue, tables, keys, (bond_force, angle_force, torsion_force),
            (bond_entries, angle_entries, torsion_entries), constrained_pairs)
    _attachCrossSiteCoulomb(system, topology, titrationSites, lambdas, replaced)
    return replaced


def _close(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) for x, y in zip(a, b))


def _reconcileConstantTerms(system: mm.System, site: TitrationSite, residue, tables, keys, forces,
                            entries, constrained_pairs) -> List[Tuple[str, Tuple[str, ...], str]]:
    """
    Adjust the bonded terms that do not change with the state to the parameters of the states.

    This applies only to terms between the atoms of the residue. If a term has the same parameters
    in every state, it gets these parameters in the System. Angles and torsions of the System that
    exist in no state are set to zero. Terms that contain two or more titratable protons are an
    exception. These protons are never real at the same time, and the terms belong to the
    representation itself.

    Terms that reach a neighboring residue are not changed. When they are derived, it is checked
    that they are the same in every state, and the residue template gives them the backbone classes
    of the force field. The function returns the changes as ``(kind, atom names, action)``.

    An improper torsion is the same term for every order of its outer atoms. For an improper with
    wildcards, OpenMM orders the outer atoms in the same way as the atoms of the residue. The capped
    compound from which the terms are derived can have another atom order. If the System has a term
    in a different order than the states, the order of the System is kept.

    A term can be missing in the System, because the force field has no parameter for the atom types
    of the template. It is then added in the form that agrees with the constraints of the System.
    These are determined from the constraints within the residue:

    * A bond becomes a constraint if the System constrains bonds of its kind (those to hydrogen, or
      every bond).
    * An angle of the kind that ``constraints=HAngles`` constrains (H-X-H, H-O-X) becomes a distance
      constraint if the System constrains such angles.
    * Everything else becomes a harmonic or periodic term.
    """
    bond_force, angle_force, torsion_force = forces
    bond_entries, angle_entries, torsion_entries = entries
    own = {a.index: a.name for a in residue.atoms()}
    index_of = {name: index for index, name in own.items()}
    element = {a.name: a.element for a in residue.atoms()}
    protons = set(site.getTitratableHydrogens())
    label = site.label
    actions: List[Tuple[str, Tuple[str, ...], str]] = []

    def is_h(name):
        return element[name] is not None and element[name].symbol == "H"

    # Determine which terms the System constrains, from the constraints between the atoms of the
    # residue.
    bonded = {tuple(sorted((b[0].index, b[1].index))) for b in residue.internal_bonds()}
    residue_constraints = [pair for pair in constrained_pairs if pair[0] in own and pair[1] in own]
    constrains_h_bonds = any(pair in bonded and (is_h(own[pair[0]]) or is_h(own[pair[1]]))
                             for pair in residue_constraints)
    constrains_all_bonds = any(pair in bonded and not is_h(own[pair[0]]) and not is_h(own[pair[1]])
                               for pair in residue_constraints)
    constrains_h_angles = any(pair not in bonded for pair in residue_constraints)

    def bond_policy_constrains(key):
        return constrains_all_bonds or (constrains_h_bonds and (is_h(key[0]) or is_h(key[1])))

    def angle_policy_constrains(key):
        n_h = is_h(key[0]) + is_h(key[2])
        oxygen = element[key[1]] is not None and element[key[1]].symbol == "O"
        return constrains_h_angles and (n_h == 2 or (n_h == 1 and oxygen))

    def implied_distance(key, angle):
        """Return the 1-3 distance of an angle, calculated from its two bonds. This is the distance
        that OpenMM constrains (HAngles)."""
        lengths = []
        for bond in (tuple(sorted(key[:2])), tuple(sorted(key[1:]))):
            values = {t["bonds"].get(bond) for t in tables}
            if len(values) != 1 or None in values:
                raise ValueError(
                    f"{label}: the angle {key} is constrained (constraints=HAngles), but its bond {bond} changes "
                    "with the protonation state, so one distance cannot be correct for all states. Create the "
                    "System with constraints=HBonds")
            lengths.append(values.pop()[0])
        l1, l2 = lengths
        return math.sqrt(l1 * l1 + l2 * l2 - 2.0 * l1 * l2 * math.cos(angle))

    def keep_constraint(kind, key, pair, distance):
        c = constrained_pairs[pair]
        p1, p2, d = system.getConstraintParameters(c)
        if not math.isclose(d.value_in_unit(u.nanometer), distance, rel_tol=1e-9, abs_tol=1e-12):
            system.setConstraintParameters(c, p1, p2, distance)
            actions.append((kind, key, "constraint set"))

    def add_constraint(kind, key, pair, distance):
        constrained_pairs[pair] = system.addConstraint(pair[0], pair[1], distance)
        actions.append((kind, key, "constraint added"))

    def common(kind):
        return {k: v for k, v in tables[0][kind].items()
                if k not in keys[kind] and all(n in index_of for n in k)}

    def in_some_state(kind, key):
        return key in keys[kind] or any(key in t[kind] for t in tables)

    def representation_only(key):
        return len(set(key) & protons) >= 2

    # Bonds are set, kept as a constraint, or added. If a bond exists in no state, the template is
    # inconsistent.
    system_bonds = {tuple(sorted((own[p1], own[p2]))): e for (p1, p2), e in bond_entries.items()
                    if p1 in own and p2 in own}
    for key, (length, k) in common("bonds").items():
        idx = tuple(sorted(index_of[n] for n in key))
        present = False
        if key in system_bonds:                 # flexible, or with flexibleConstraints in addition to a constraint
            e = system_bonds[key]
            p1, p2, r0, k0 = bond_force.getBondParameters(e)
            if not _close((r0._value, k0._value), (length, k)):
                bond_force.setBondParameters(e, p1, p2, length, k)
                actions.append(("bond", key, "set"))
            present = True
        if idx in constrained_pairs:
            keep_constraint("bond", key, idx, length)
            present = True
        if present:
            continue
        if bond_policy_constrains(key):
            add_constraint("bond", key, idx, length)
        else:
            if bond_force is None:
                raise ValueError(f"{label}: the System has no HarmonicBondForce for the bond {key}")
            bond_entries[idx] = bond_force.addBond(idx[0], idx[1], length, k)
            actions.append(("bond", key, "added"))
    for key, e in system_bonds.items():
        if not in_some_state("bonds", key) and not representation_only(key):
            raise ValueError(f"{label}: no state has parameters for the bond {key} of the System")
    # Angles are set, kept as a constraint (HAngles), or added.
    system_angles = {}
    for (p1, p2, p3), e in angle_entries.items():
        if p1 in own and p2 in own and p3 in own:
            system_angles[orientedKey((own[p1], own[p2], own[p3]))] = e
    for key, (angle, k) in common("angles").items():
        idx = tuple(index_of[n] for n in key)
        outer = tuple(sorted((idx[0], idx[2])))
        present = False
        if key in system_angles:
            e = system_angles[key]
            p1, p2, p3, t0, k0 = angle_force.getAngleParameters(e)
            if not _close((t0._value, k0._value), (angle, k)):
                angle_force.setAngleParameters(e, p1, p2, p3, angle, k)
                actions.append(("angle", key, "set"))
            present = True
        if outer in constrained_pairs and outer not in bonded:
            keep_constraint("angle", key, outer, implied_distance(key, angle))
            present = True
        if present:
            continue
        if angle_policy_constrains(key):
            add_constraint("angle", key, outer, implied_distance(key, angle))
        else:
            if angle_force is None:
                raise ValueError(f"{label}: the System has no HarmonicAngleForce for the angle {key}")
            angle_entries[min(idx, idx[::-1])] = angle_force.addAngle(idx[0], idx[1], idx[2], angle, k)
            actions.append(("angle", key, "added"))
    for key, e in system_angles.items():
        if not in_some_state("angles", key) and not representation_only(key):
            p1, p2, p3, t0, k0 = angle_force.getAngleParameters(e)
            if k0._value != 0.0:
                angle_force.setAngleParameters(e, p1, p2, p3, t0, 0.0)
                actions.append(("angle", key, "zeroed"))
    # A torsion has one entry for each periodicity of the common value. All other entries are set to
    # zero.
    system_torsions: Dict[Tuple[str, ...], List[int]] = {}
    for (p1, p2, p3, p4), es in torsion_entries.items():
        if p1 in own and p2 in own and p3 in own and p4 in own:
            system_torsions.setdefault(orientedKey((own[p1], own[p2], own[p3], own[p4])), []).extend(es)

    def improper(key):
        """
        Return ``(center, outer atoms)`` if the torsion is an improper, and None otherwise.

        The third atom of an improper is bonded to the other three. Both directions of the key are
        tested, because the key can be reversed. The center is then the second atom.
        """
        for k in (key, key[::-1]):
            center = index_of[k[2]]
            if all(tuple(sorted((center, index_of[n]))) in bonded for n in (k[0], k[1], k[3])):
                return k[2], frozenset((k[0], k[1], k[3]))
        return None

    system_impropers: Dict[Tuple[str, frozenset], List[Tuple[str, ...]]] = {}
    for key in system_torsions:
        if key not in keys["torsions"] and improper(key) is not None:
            system_impropers.setdefault(improper(key), []).append(key)
    derived_impropers: Dict[Tuple[str, frozenset], int] = {}
    for key in common("torsions"):
        if improper(key) is not None:
            derived_impropers[improper(key)] = derived_impropers.get(improper(key), 0) + 1
    adopted = set()
    for key, terms in common("torsions").items():
        if key not in system_torsions and improper(key) is not None:
            held = system_impropers.get(improper(key), [])
            if len(held) == 1 and derived_impropers[improper(key)] == 1:
                key = held[0]                    # the same improper in the order of the System
                adopted.add(key)
        idx = tuple(index_of[n] for n in key)
        by_n: Dict[int, List[int]] = {}
        for e in system_torsions.get(key, []):
            by_n.setdefault(int(torsion_force.getTorsionParameters(e)[4]), []).append(e)
        wanted: Dict[int, Tuple[float, float]] = {}
        for n, phase, k in terms:
            if n in wanted:
                raise ValueError(f"{label}: {key}: periodicity {n} appears twice in one state")
            wanted[n] = (phase, k)
        changed = False
        for n, (phase, k) in wanted.items():
            if n in by_n:
                for j, e in enumerate(by_n[n]):
                    p1, p2, p3, p4, n0, ph0, k0 = torsion_force.getTorsionParameters(e)
                    target = (phase, k) if j == 0 else (ph0._value, 0.0)
                    if not _close((ph0._value, k0._value), target):
                        torsion_force.setTorsionParameters(e, p1, p2, p3, p4, n0, target[0], target[1])
                        changed = True
            else:
                if torsion_force is None:
                    raise ValueError(f"{label}: the System has no PeriodicTorsionForce for the torsion {key}")
                e = torsion_force.addTorsion(idx[0], idx[1], idx[2], idx[3], n, phase, k)
                torsion_entries.setdefault(min(idx, idx[::-1]), []).append(e)
                system_torsions.setdefault(key, []).append(e)
                changed = True
        for n, es in by_n.items():
            if n not in wanted:
                for e in es:
                    p1, p2, p3, p4, n0, ph0, k0 = torsion_force.getTorsionParameters(e)
                    if k0._value != 0.0:
                        torsion_force.setTorsionParameters(e, p1, p2, p3, p4, n0, ph0, 0.0)
                        changed = True
        if changed:
            actions.append(("torsion", key, "set" if by_n else "added"))
    for key, es in system_torsions.items():
        if key not in adopted and not in_some_state("torsions", key) and not representation_only(key):
            for e in es:
                p1, p2, p3, p4, n0, ph0, k0 = torsion_force.getTorsionParameters(e)
                if k0._value != 0.0:
                    torsion_force.setTorsionParameters(e, p1, p2, p3, p4, n0, ph0, 0.0)
                    if not actions or actions[-1] != ("torsion", key, "zeroed"):
                        actions.append(("torsion", key, "zeroed"))
    return actions


def _attachCrossSiteCoulomb(system: mm.System, topology: app.Topology, sites: Sequence[TitrationSite],
                            lambdas: ProtonationLambdas, replaced: ReplacedTerms) -> None:
    """
    Move the Coulomb part of the 1-4 pairs that two sites share into custom forces.

    This applies to scaled 1-4 pairs whose two atoms belong to two different sites and both change
    their charge. Their charge product depends on both states, and an offset cannot describe this,
    because it depends on a single global parameter. The Coulomb part therefore goes into one
    ``CustomBondForce`` for each pair of sites, and the exception keeps only its Lennard-Jones part.
    A pair in which only one atom changes is treated like any other pair, by
    :func:`~protonica.nonbondedexceptions.bindNonbondedExceptions`.
    """
    nb = next((f for f in system.getForces() if isinstance(f, mm.NonbondedForce)), None)
    if nb is None or len(sites) < 2:
        return
    site_of: Dict[int, int] = {}
    charges: Dict[int, List[float]] = {}
    lj: Dict[int, set] = {}
    for siteIndex, site in enumerate(sites):
        for state in site.protonationStates:
            for atom in state.atoms:
                site_of[atom.index] = siteIndex
                charges.setdefault(atom.index, []).append(atom.nonbondedParams.charge)
                lj.setdefault(atom.index, set()).add((atom.nonbondedParams.sigma, atom.nonbondedParams.epsilon))
    shared = []
    adjacency = _bond_adjacency(topology)
    for e in range(nb.getNumExceptions()):
        p1, p2, qq, sigma, epsilon = nb.getExceptionParameters(e)
        if p1 not in site_of or p2 not in site_of or site_of[p1] == site_of[p2]:
            continue
        if len(set(charges[p1])) == 1 or len(set(charges[p2])) == 1:
            continue                                            # depends on the state of only one site
        if _distances_within(adjacency, p1).get(p2) != 3:
            continue                                            # an exclusion, which cannot be recognized by its zero charge product
        shared.append((e, p1, p2, sigma, epsilon))              # a 1-4 pair of the template can have a zero charge product as well
    if not shared:
        return
    particles = [[value._value for value in nb.getParticleParameters(i)] for i in range(nb.getNumParticles())]
    scale, _ = _extract_nonbonded_14_scales(nb, particles, tolerance=1e-5)
    if scale is None:
        raise ValueError("no 1-4 pair of the NonbondedForce has charges from which its Coulomb 1-4 scale factor "
                         "could be calculated")
    forces: Dict[Tuple[int, int], mm.CustomBondForce] = {}
    for e, p1, p2, sigma, epsilon in shared:
        if len(lj[p1]) > 1 or len(lj[p2]) > 1:
            raise NotImplementedError(
                f"the 1-4 pair of atoms {p1} and {p2} belongs to two sites, and its Lennard-Jones parameters "
                "change with the state, but only the Coulomb part can be moved")
        a, b = sorted((site_of[p1], site_of[p2]))
        if a == site_of[p2]:
            p1, p2 = p2, p1
        key = (a, b)
        if key not in forces:
            wa = _weights(lambdas.siteNames(a), len(sites[a].protonationStates), lambdas._reference_index(sites[a]))
            wb = _weights(lambdas.siteNames(b), len(sites[b].protonationStates), lambdas._reference_index(sites[b]))
            qa = " + ".join(f"{w}*qa{i}" for i, w in enumerate(wa))
            qb = " + ".join(f"{w}*qb{j}" for j, w in enumerate(wb))
            force = mm.CustomBondForce(f"{_ONE_4PI_EPS0!r}*scale*qa*qb/r; qa = {qa}; qb = {qb}")
            force.addPerBondParameter("scale")
            for i in range(len(wa)):
                force.addPerBondParameter(f"qa{i}")
            for j in range(len(wb)):
                force.addPerBondParameter(f"qb{j}")
            for siteIndex in (a, b):
                defaults = lambdas.vertex(siteIndex, sites[siteIndex].currentState)
                for name in lambdas.siteNames(siteIndex):
                    force.addGlobalParameter(name, defaults[name])
            force.setName(f"protonica_state_coulomb14_{a}_{b}")
            force.setForceGroup(nb.getForceGroup())
            system.addForce(force)
            forces[key] = force
            replaced.crossSiteForces.append(force)
        forces[key].addBond(p1, p2, [scale] + charges[p1] + charges[p2])
        nb.setExceptionParameters(e, p1, p2, 0.0, sigma, epsilon)
        replaced.crossSite.setdefault(key, []).append(e)

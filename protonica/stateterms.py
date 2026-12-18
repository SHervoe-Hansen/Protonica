"""
stateterms.py: the bonded, CMAP and shared 1-4 terms that switch with a protonation state.

The nonbonded parameters of a protonation state (charge, sigma, epsilon, and the 1-4
exceptions within a site) are switched through parameter offsets of the ``NonbondedForce``
(:mod:`protonica.offsets`). A force field whose protonation states change atom types changes
more than those: the bonded terms among the atoms whose type changes, the residue's CMAP map,
and, when two titratable residues are bonded, the charge product of the scaled 1-4 pairs they
share, which depends on both states. This module carries those terms along the same lambda
globals:

* bonds, angles and torsions whose parameters differ between a site's states are moved out of
  the harmonic and periodic forces into one ``CustomBondForce``, ``CustomAngleForce`` and
  ``CustomTorsionForce`` per site, whose parameters are the state weights' linear blend of the
  per-state values;
* a CMAP map that differs between states is moved into a ``CustomCompoundBondForce`` that
  blends the per-state maps, tabulated as periodic two-dimensional functions;
* the Coulomb part of a scaled 1-4 pair whose two atoms belong to two different sites and both
  change charge goes into a ``CustomBondForce`` that reads both sites' globals, while the pair's
  Lennard-Jones part stays in the exception.

The custom forces read the same ``protonica_lambda_<site>_<state>`` globals as the offsets, so
the on-device NCMC program drives them without change, the work accumulated from the total
energy includes them, and every vertex of a switch is the force field's own residue of that
state. The original entries are zeroed in place, so the reference state is reproduced with every
global at zero, as for the offsets. For a force field whose states differ in their charges only,
nothing here has anything to do, and the System is left as it was.

The per-state terms come from :class:`~protonica.cphforcefield.CpHForceField`, which derives
them from the force field whenever a residue's states change atom types, and travel on the
:class:`~protonica.titration_data.ProtonationState` objects of each site.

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

from .offsets import ProtonationLambdas
from .titration_data import TitrationSite, bonded_term_tables, state_dependent_terms

_TWO_PI = 2.0 * math.pi
# 1/(4 pi eps0) in kJ/mol nm / e^2, as OpenMM's SimTKOpenMMRealType.h defines it
_ONE_4PI_EPS0 = 138.93545764438198


@dataclass
class ReplacedTerms:
    """What :func:`attachStateDependentTerms` moved into custom forces, for inspection."""
    bonds: Dict[int, List[int]] = field(default_factory=dict)       # site -> bond entries zeroed
    angles: Dict[int, List[int]] = field(default_factory=dict)
    torsions: Dict[int, List[int]] = field(default_factory=dict)
    cmap: Dict[int, int] = field(default_factory=dict)              # site -> CMAP entry redirected
    forces: Dict[int, List[mm.Force]] = field(default_factory=dict)  # site -> custom forces added
    # (site, site) -> exception entries whose charge product moved to a custom force
    cross_site: Dict[Tuple[int, int], List[int]] = field(default_factory=dict)
    cross_site_forces: List[mm.Force] = field(default_factory=list)

    def isEmpty(self) -> bool:
        return not (self.forces and any(self.forces.values())) and not self.cross_site_forces


def _weights(names: Sequence[str], n_states: int, reference: int) -> List[str]:
    """Expressions of the state weights in terms of the site's globals (reference = 1 - sum)."""
    weights, k = [], 0
    for s in range(n_states):
        if s == reference:
            weights.append("(1" + "".join(f"-{n}" for n in names) + ")" if names else "1")
        else:
            weights.append(names[k])
            k += 1
    return weights


def _periodic_grid(size: int, energies: Sequence[float]) -> Tuple[int, List[float]]:
    """A CMAP grid (angles from 0 in steps of 2pi/size) as a (size+1)^2 grid closing the period."""
    n = size + 1
    values = [0.0] * (n * n)
    for j in range(n):
        for i in range(n):
            values[i + n * j] = float(energies[(i % size) + size * (j % size)])
    return n, values


def _neighbour_indices(topology: app.Topology, residue) -> Dict[str, int]:
    """``-C`` and ``+N`` of a residue, through its peptide bonds."""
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
                              titration_sites: Sequence[TitrationSite]) -> ReplacedTerms:
    """
    Move every bonded and CMAP term whose parameters differ between a site's states, and the
    Coulomb part of every scaled 1-4 pair shared by two sites whose atoms both change charge,
    into custom forces that blend the per-state values with the lambda globals.

    Must run before the ``Context`` is created, before
    :func:`~protonica.protonationbuilder.bindNonbondedExceptions` and before
    :meth:`~protonica.offsets.ProtonationLambdas.register`; the reference state is state 0 of
    every site, as there, and the custom forces' globals default to each site's current state,
    which :class:`~protonica.cphsimulation.CpHSimulation` keeps aligned with the offsets'.

    Parameters
    ----------
    system : openmm.System
        The System built from the topology; modified in place.
    topology : openmm.app.Topology
        The topology the sites are bound to (for the neighbours through the peptide bonds).
    titration_sites : sequence of TitrationSite
        The sites, bound to the topology, in the order the simulation uses.

    Returns
    -------
    ReplacedTerms
        What was moved; empty for a force field whose states differ in their charges only.

    Raises
    ------
    ValueError
        If a state-dependent term has no entry in the System's forces, or if a site has no
        neighbour for a CMAP term that needs one.
    NotImplementedError
        If a 1-4 pair shared by two sites changes a Lennard-Jones parameter on either atom.
    """
    already = [f.getName() for f in system.getForces() if f.getName().startswith("protonica_state_")]
    if already:
        raise RuntimeError(
            f"attachStateDependentTerms has already run on this System ({already[0]!r} is present); it "
            "must run exactly once, before bindNonbondedExceptions and ProtonationLambdas.register.")
    lambdas = ProtonationLambdas(titration_sites)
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
    residues = {r.index: r for r in topology.residues()}
    replaced = ReplacedTerms()
    zero_map = None
    for site_index, site in enumerate(titration_sites):
        keys = state_dependent_terms(site)
        replaced.forces[site_index] = []
        if not any(keys.values()):
            continue
        states = site.protonation_states
        tables = [bonded_term_tables(s) for s in states]
        residue = residues[site.residue_index]
        index_of = {a.name: a.index for a in residue.atoms()}
        index_of.update(_neighbour_indices(topology, residue))
        names = lambdas.site_names(site_index)
        reference = lambdas._reference_index(site)
        weights = _weights(names, len(states), reference)
        defaults = lambdas.vertex(site_index, site.current_state)
        added: List[mm.Force] = []

        def add_globals(force):
            for name in names:
                force.addGlobalParameter(name, defaults[name])

        def indices(key):
            try:
                return tuple(index_of[n] for n in key)
            except KeyError as exc:
                raise ValueError(f"{site.residue_name} {site.residue_index}: no atom {exc} for the term "
                                 f"{key} (a terminal residue has no neighbour to bond to)") from exc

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
                if idx not in bond_entries:
                    constrained = any(set(system.getConstraintParameters(c)[:2]) == set(idx)
                                      for c in range(system.getNumConstraints()))
                    raise ValueError(
                        f"{site.residue_name} {site.residue_index}: bond {key} is not in the "
                        f"HarmonicBondForce" + (
                            " because it is constrained; a bond whose parameters change with the "
                            "protonation state must stay flexible (constraints=HBonds leaves the ring "
                            "bonds of histidine free, AllBonds and HAngles do not)" if constrained else ""))
                entry = bond_entries[idx]
                p1, p2, r0, k = bond_force.getBondParameters(entry)
                bond_force.setBondParameters(entry, p1, p2, r0, 0.0)
                per = []
                for s, t in enumerate(tables):
                    if key not in t["bonds"]:
                        raise ValueError(f"{site.residue_name} {site.residue_index}: state {s} has no "
                                         f"parameters for the bond {key}, which another state has")
                    length, ks = t["bonds"][key]
                    per += [ks, length]
                force.addBond(idx[0], idx[1], per)
                zeroed.append(entry)
            force.setName(f"protonica_state_bonds_{site_index}")
            system.addForce(force)
            added.append(force)
            replaced.bonds[site_index] = zeroed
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
                if oriented not in angle_entries:
                    raise ValueError(f"{site.residue_name} {site.residue_index}: angle {key} is not in the System")
                entry = angle_entries[oriented]
                p1, p2, p3, t0, k = angle_force.getAngleParameters(entry)
                angle_force.setAngleParameters(entry, p1, p2, p3, t0, 0.0)
                per = []
                for s, t in enumerate(tables):
                    if key not in t["angles"]:
                        raise ValueError(f"{site.residue_name} {site.residue_index}: state {s} has no "
                                         f"parameters for the angle {key}, which another state has")
                    angle, ks = t["angles"][key]
                    per += [ks, angle]
                force.addAngle(idx[0], idx[1], idx[2], per)
                zeroed.append(entry)
            force.setName(f"protonica_state_angles_{site_index}")
            system.addForce(force)
            added.append(force)
            replaced.angles[site_index] = zeroed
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
            force.setName(f"protonica_state_torsions_{site_index}")
            system.addForce(force)
            added.append(force)
            replaced.torsions[site_index] = zeroed
        if keys["cmap"]:
            if cmap_force is None:
                raise ValueError("the System has no CMAPTorsionForce for the state-dependent CMAP")
            idx = indices(keys["cmap"][0])
            if idx[4:7] != idx[1:4]:
                raise ValueError(f"{site.residue_name} {site.residue_index}: the CMAP dihedrals do not "
                                 "share their middle atoms; only backbone phi/psi maps are supported")
            if idx not in cmap_entries:
                raise ValueError(f"{site.residue_name} {site.residue_index}: its CMAP term is not in the System")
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
            force.setName(f"protonica_state_cmap_{site_index}")
            system.addForce(force)
            added.append(force)
            replaced.cmap[site_index] = entry
        replaced.forces[site_index] = added
    _attachCrossSiteCoulomb(system, titration_sites, lambdas, replaced)
    return replaced


def _attachCrossSiteCoulomb(system: mm.System, sites: Sequence[TitrationSite],
                            lambdas: ProtonationLambdas, replaced: ReplacedTerms) -> None:
    """
    Scaled 1-4 pairs whose two atoms belong to two different sites and both change charge: the
    charge product depends on both states, which no single-global offset can carry, so the
    Coulomb part goes into one ``CustomBondForce`` per pair of sites and the exception keeps only
    its Lennard-Jones part. A pair with one changing atom is reconstructed per state by the
    exception binder like any other.
    """
    nb = next((f for f in system.getForces() if isinstance(f, mm.NonbondedForce)), None)
    if nb is None or len(sites) < 2:
        return
    site_of: Dict[int, int] = {}
    charges: Dict[int, List[float]] = {}
    lj: Dict[int, set] = {}
    for site_index, site in enumerate(sites):
        for state in site.protonation_states:
            for atom in state.atoms:
                site_of[atom.index] = site_index
                charges.setdefault(atom.index, []).append(atom.nonbonded_params.charge)
                lj.setdefault(atom.index, set()).add((atom.nonbonded_params.sigma, atom.nonbonded_params.epsilon))
    shared = []
    for e in range(nb.getNumExceptions()):
        p1, p2, qq, sigma, epsilon = nb.getExceptionParameters(e)
        if p1 not in site_of or p2 not in site_of or site_of[p1] == site_of[p2]:
            continue
        if len(set(charges[p1])) == 1 or len(set(charges[p2])) == 1:
            continue                                            # one site's state only
        qq = qq.value_in_unit(u.elementary_charge ** 2)
        if abs(qq) < 1e-12:
            continue                                            # an exclusion, or already moved
        shared.append((e, p1, p2, qq, sigma, epsilon))
    if not shared:
        return
    # the force field's 1-4 Coulomb scale, recovered from the pairs' build-state charge products
    scales = []
    for e, p1, p2, qq, sigma, epsilon in shared:
        q1 = nb.getParticleParameters(p1)[0].value_in_unit(u.elementary_charge)
        q2 = nb.getParticleParameters(p2)[0].value_in_unit(u.elementary_charge)
        if abs(q1 * q2) > 1e-6:
            scales.append(qq / (q1 * q2))
    if not scales:
        raise ValueError("the 1-4 Coulomb scale cannot be recovered from the shared pairs' charges")
    scale = scales[0]
    if max(scales) - min(scales) > 1e-6:
        raise ValueError(f"the shared 1-4 pairs do not carry one Coulomb scale ({min(scales)} to {max(scales)})")
    forces: Dict[Tuple[int, int], mm.CustomBondForce] = {}
    for e, p1, p2, qq, sigma, epsilon in shared:
        if len(lj[p1]) > 1 or len(lj[p2]) > 1:
            raise NotImplementedError(
                f"the 1-4 pair of atoms {p1} and {p2} is shared by two sites and changes its "
                f"Lennard-Jones parameters with the state; only the Coulomb part can be moved")
        a, b = sorted((site_of[p1], site_of[p2]))
        if a == site_of[p2]:
            p1, p2 = p2, p1
        key = (a, b)
        if key not in forces:
            wa = _weights(lambdas.site_names(a), len(sites[a].protonation_states), lambdas._reference_index(sites[a]))
            wb = _weights(lambdas.site_names(b), len(sites[b].protonation_states), lambdas._reference_index(sites[b]))
            qa = " + ".join(f"{w}*qa{i}" for i, w in enumerate(wa))
            qb = " + ".join(f"{w}*qb{j}" for j, w in enumerate(wb))
            force = mm.CustomBondForce(f"{_ONE_4PI_EPS0!r}*scale*qa*qb/r; qa = {qa}; qb = {qb}")
            force.addPerBondParameter("scale")
            for i in range(len(wa)):
                force.addPerBondParameter(f"qa{i}")
            for j in range(len(wb)):
                force.addPerBondParameter(f"qb{j}")
            for site_index in (a, b):
                defaults = lambdas.vertex(site_index, sites[site_index].current_state)
                for name in lambdas.site_names(site_index):
                    force.addGlobalParameter(name, defaults[name])
            force.setName(f"protonica_state_coulomb14_{a}_{b}")
            system.addForce(force)
            forces[key] = force
            replaced.cross_site_forces.append(force)
        forces[key].addBond(p1, p2, [scale] + charges[p1] + charges[p2])
        nb.setExceptionParameters(e, p1, p2, 0.0, sigma, epsilon)
        replaced.cross_site.setdefault(key, []).append(e)

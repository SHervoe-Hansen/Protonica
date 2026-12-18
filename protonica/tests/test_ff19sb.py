"""
Tests of protonica.ff19sb: protonation states with the full ff19SB parameter set.

Pinned here:
- the per-state parameters derived from the ff19SB templates (dummies neutral and without LJ,
  integer net charges, the state-dependent bonded terms and CMAP maps of each residue kind),
- every vertex of the alchemical system reproduces the plain ff19SB energy of that state's template
  at the same coordinates, up to the state-independent terms of the dummy protons,
- the custom CMAP blend reproduces OpenMM's CMAPTorsionForce,
- the custom forces share the lambda globals (and their defaults) with the nonbonded offsets,
- the energy is continuous along a switch and the forces are the gradient of the energy,
- the per-state 1-4 exceptions equal those of the plain templates,
- the on-device switch of CpHSimulation works with the extra forces: the work of an instantaneous
  switch is the energy jump, and a symmetric switch is an involution to round-off,
- the titration moves respond to the pH,
- the preparation refuses what the module does not cover.
"""
import itertools
import math
import os

import numpy as np
import pytest
import openmm as mm
from openmm import app
from openmm import unit as u

from protonica import DATA_DIR
from protonica import ff19sb
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.moves import Proposal, Scheduler
from protonica.ncmc import cache_state, restore_state
from protonica.offsets import ProtonationLambdas
from protonica.protonationbuilder import bindNonbondedExceptions

REFERENCE = mm.Platform.getPlatformByName("Reference")
KINDS = ["AS4", "GL4", "HIP", "LYS", "CYS"]
PDB_OF = {"AS4": "ASP", "GL4": "GLU", "HIP": "HIS", "LYS": "LYS", "CYS": "CYS"}
SYSTEM_KWARGS = dict(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False, removeCMMotion=False)


@pytest.fixture(scope="module")
def ff():
    return ff19sb.load_ff19sb()


def _pdb(kind):
    return app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", f"ACE-{PDB_OF[kind]}-NME.pdb"))


def _prepared(ff, kind):
    pdb = _pdb(kind)
    return ff19sb.build_ff19sb_titration(pdb.topology, pdb.positions, ff, **SYSTEM_KWARGS)


def _energy(system, positions, groups=None):
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    ctx.setPositions(positions)
    kwargs = {} if groups is None else {"groups": groups}
    e = ctx.getState(getEnergy=True, **kwargs).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    del ctx
    return e


def _bound_context(system, topology, sites):
    """The Context as CpHSimulation builds it: exceptions bound, offsets registered, globals at the current state."""
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    bindNonbondedExceptions(nb, topology, sites)
    lambdas = ProtonationLambdas(sites)
    lambdas.register(nb)
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    lambdas.set_state_vector(ctx, [s.current_state for s in sites])
    return ctx, lambdas


def _plain_template_system(ff, topology, positions, residue_index, template, dummies):
    """The plain ff19SB system of one state's template: the dummies deleted and the residue renamed."""
    modeller = app.Modeller(topology, positions)
    residue = list(modeller.topology.residues())[residue_index]
    modeller.delete([a for a in residue.atoms() if a.name in dummies])
    list(modeller.topology.residues())[residue_index].name = template
    system = ff.createSystem(modeller.topology, **SYSTEM_KWARGS)
    return system, modeller.positions


def _chain_topology(ff, names):
    """A chain of ff19SB templates (ACE ... NME), bonded through the backbone, with no coordinates."""
    topology = app.Topology()
    chain = topology.addChain("A")
    previous = None
    for name in names:
        template = ff._templates[name]
        residue = topology.addResidue(name, chain)
        atoms = [topology.addAtom(a.name, ff._atomTypes[a.type].element, residue) for a in template.atoms]
        for i, j in template.bonds:
            topology.addBond(atoms[i], atoms[j])
        by_name = {a.name: a for a in atoms}
        if previous is not None:
            topology.addBond(previous["C"], by_name["N"])
        previous = by_name
    return topology


def _minimized_coordinates(ff, topology, seed=0):
    """Coordinates for a template-built chain: random start, minimized on the plain system."""
    system = ff.createSystem(topology, **SYSTEM_KWARGS)
    rng = np.random.RandomState(seed)
    n = topology.getNumAtoms()
    start = rng.uniform(-0.5, 0.5, size=(n, 3)) + np.arange(n)[:, None] * np.array([0.04, 0.0, 0.0])
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), REFERENCE)
    ctx.setPositions(start * u.nanometer)
    mm.LocalEnergyMinimizer.minimize(ctx, 1.0, 5000)
    positions = ctx.getState(getPositions=True).getPositions(asNumpy=True)
    del ctx
    return positions


def _dummy_terms_energy(union_system, dummy_indices, positions):
    """Energy of the bonded terms of the union system that involve a dummy proton (constant in every state)."""
    sub = mm.System()
    for i in range(union_system.getNumParticles()):
        sub.addParticle(1.0)
    for force in union_system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            f = mm.HarmonicBondForce()
            for b in range(force.getNumBonds()):
                p = force.getBondParameters(b)
                if p[0] in dummy_indices or p[1] in dummy_indices:
                    f.addBond(*p)
            sub.addForce(f)
        elif isinstance(force, mm.HarmonicAngleForce):
            f = mm.HarmonicAngleForce()
            for a in range(force.getNumAngles()):
                p = force.getAngleParameters(a)
                if any(i in dummy_indices for i in p[:3]):
                    f.addAngle(*p)
            sub.addForce(f)
        elif isinstance(force, mm.PeriodicTorsionForce):
            f = mm.PeriodicTorsionForce()
            for t in range(force.getNumTorsions()):
                p = force.getTorsionParameters(t)
                if any(i in dummy_indices for i in p[:4]):
                    f.addTorsion(*p)
            sub.addForce(f)
    return _energy(sub, positions)


# ---------------------------------------------------------------------------
# Parameters derived from the templates
# ---------------------------------------------------------------------------

EXPECTED = {   # (templates, proton counts, net charges, dummies, state-dependent bonds/angles/torsions, cmap differs)
    "AS4": (["ASP", "ASH"], [0, 1], [-1, 0], [("HD2",), ()], (2, 3, 6), True),
    "GL4": (["GLU", "GLH"], [0, 1], [-1, 0], [("HE2",), ()], (2, 3, 5), True),
    "HIP": (["HIP", "HID", "HIE"], [2, 1, 1], [1, 0, 0], [(), ("HE2",), ("HD1",)], (5, 2, 14), False),
    "LYS": (["LYS", "LYN"], [3, 2], [1, 0], [(), ("HZ1",)], (0, 0, 0), False),
    "CYS": (["CYS", "CYM"], [1, 0], [0, -1], [(), ("HG",)], (0, 0, 2), True),
}


@pytest.mark.parametrize("kind", KINDS)
def test_state_parameters_from_the_templates(ff, kind):
    templates, protons, charges, dummies, counts, cmap_differs = EXPECTED[kind]
    states = ff19sb.residue_state_parameters(ff, kind)
    assert [s.template for s in states] == templates
    assert [s.proton_count for s in states] == protons
    assert [s.dummies for s in states] == dummies
    for s, q in zip(states, charges):
        assert sum(a.charge for a in s.atoms.values()) == pytest.approx(q, abs=1e-6)
        assert set(s.atoms) == set(states[0].atoms)                      # the same atom set in every state
        for name in s.dummies:
            assert s.atoms[name].charge == 0.0 and s.atoms[name].epsilon == 0.0
    keys = ff19sb.state_dependent_keys(states)
    assert (len(keys["bonds"]), len(keys["angles"]), len(keys["torsions"])) == counts
    assert bool(keys["cmap"]) == cmap_differs
    assert all(s.cmap is not None and s.cmap[2] == 24 for s in states)


def test_aspartate_changes_what_ff19sb_says_it_changes(ff):
    asp, ash = ff19sb.residue_state_parameters(ff, "AS4")
    # the hydroxyl oxygen changes its Lennard-Jones type (O2 -> OH), the carbon does not
    assert asp.atoms["OD2"].sigma != ash.atoms["OD2"].sigma and asp.atoms["OD2"].epsilon != ash.atoms["OD2"].epsilon
    assert asp.atoms["CG"].sigma == ash.atoms["CG"].sigma
    assert asp.atoms["HD2"].sigma == ash.atoms["HD2"].sigma == 1.0 and ash.atoms["HD2"].epsilon == 0.0
    keys = ff19sb.state_dependent_keys([asp, ash])
    assert set(keys["bonds"]) == {("CG", "OD1"), ("CG", "OD2")}
    assert ("OD1", "CG", "OD2") in keys["angles"]
    assert asp.cmap[1] != ash.cmap[1]
    # the dummy keeps the protonated template's bonded terms in the deprotonated state
    assert asp.bonds[("HD2", "OD2")] == ash.bonds[("HD2", "OD2")]
    assert asp.angles[("CG", "OD2", "HD2")] == ash.angles[("CG", "OD2", "HD2")]


def test_unsupported_and_unknown_residues_raise(ff):
    with pytest.raises(NotImplementedError, match="tyrosine"):
        ff19sb.residue_state_parameters(ff, "TYR")
    with pytest.raises(KeyError):
        ff19sb.residue_state_parameters(ff, "SER")


# ---------------------------------------------------------------------------
# The alchemical system reproduces each template at its vertex
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_vertices_reproduce_the_plain_ff19sb_templates(ff, kind):
    topology, positions, system, sites, replaced = _prepared(ff, kind)
    site = sites[0]
    states = ff19sb.residue_state_parameters(ff, kind)
    residue = list(topology.residues())[site.residue_index]
    index_of = {a.name: a.index for a in residue.atoms()}
    union_system = ff.createSystem(topology, **SYSTEM_KWARGS)       # the template with every proton, untouched
    ctx, lambdas = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    for s, state in enumerate(states):
        lambdas.set_state(ctx, 0, s)
        e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        plain, plain_positions = _plain_template_system(ff, topology, positions, site.residue_index,
                                                        state.template, state.dummies)
        e_plain = _energy(plain, plain_positions)
        dummies = {index_of[n] for n in state.dummies}
        e_dummy = _dummy_terms_energy(union_system, dummies, positions) if dummies else 0.0
        # the residual is the floored (1e-10) 1-4 Lennard-Jones of the HO dummy, 1.2e-4 kJ/mol,
        # the same in every state
        assert e_alch == pytest.approx(e_plain + e_dummy, abs=5e-4), (kind, state.template, e_alch, e_plain, e_dummy)


def test_switching_off_the_custom_forces_breaks_the_vertex(ff):
    # Teeth for the test above: without the custom bonded and CMAP terms the deprotonated vertex is
    # not the ASP of ff19SB (the zeroed originals leave the terms out), by many kJ/mol.
    topology, positions, system, sites, replaced = _prepared(ff, "AS4")
    for force in replaced.forces[0]:
        force.setForceGroup(7)
    ctx, lambdas = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    lambdas.set_state(ctx, 0, 0)
    e_without = ctx.getState(getEnergy=True, groups={0}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    e_with = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    assert abs(e_with - e_without) > 5.0


def test_custom_cmap_matches_openmm_cmap_torsion_force(ff):
    topology, positions, system, sites, replaced = _prepared(ff, "AS4")
    cmap_custom = next(f for f in replaced.forces[0] if isinstance(f, mm.CustomCompoundBondForce))
    cmap_custom.setForceGroup(9)
    states = ff19sb.residue_state_parameters(ff, "AS4")
    p1, p2, p3, p4, p5 = cmap_custom.getBondParameters(0)[0]
    ctx, lambdas = _bound_context(system, topology, sites)
    rng = np.random.RandomState(3)
    base = np.array(positions.value_in_unit(u.nanometer))
    worst = 0.0
    for s, state in enumerate(states):
        ref_system = mm.System()
        for _ in range(system.getNumParticles()):
            ref_system.addParticle(1.0)
        ref_force = mm.CMAPTorsionForce()
        _, _, size, grid = state.cmap
        ref_force.addMap(size, [float(v) for v in grid])
        ref_force.addTorsion(0, p1, p2, p3, p4, p2, p3, p4, p5)
        ref_system.addForce(ref_force)
        lambdas.set_state(ctx, 0, s)
        for trial in range(12):
            x = base + rng.normal(scale=0.03 if trial else 0.0, size=base.shape)
            ctx.setPositions(x * u.nanometer)
            e_custom = ctx.getState(getEnergy=True, groups={9}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            e_ref = _energy(ref_system, x * u.nanometer)
            worst = max(worst, abs(e_custom - e_ref))
            assert e_custom == pytest.approx(e_ref, abs=5e-3), (state.template, trial, e_custom, e_ref)
    print(f"largest CMAP discrepancy {worst:.2e} kJ/mol")


# ---------------------------------------------------------------------------
# Globals, continuity, forces, exceptions
# ---------------------------------------------------------------------------

def test_custom_forces_share_the_globals_and_defaults_of_the_offsets(ff):
    topology, positions, system, sites, replaced = _prepared(ff, "HIP")
    lambdas = ProtonationLambdas(sites)
    names = lambdas.site_names(0)
    defaults = lambdas.vertex(0, sites[0].current_state)
    assert len(replaced.forces[0]) == 3                                   # bonds, angles, torsions; no CMAP change
    for force in replaced.forces[0]:
        got = {force.getGlobalParameterName(i): force.getGlobalParameterDefaultValue(i)
               for i in range(force.getNumGlobalParameters())}
        assert got == {n: defaults[n] for n in names}
    # the zeroed originals really are zero
    bond_force = next(f for f in system.getForces() if isinstance(f, mm.HarmonicBondForce))
    for entry in replaced.bonds[0]:
        assert bond_force.getBondParameters(entry)[3] == 0.0 * u.kilojoule_per_mole / u.nanometer ** 2


def test_lysine_changes_only_nonbonded_parameters(ff):
    topology, positions, system, sites, replaced = _prepared(ff, "LYS")
    assert replaced.forces[0] == [] and 0 not in replaced.cmap
    states = sites[0].protonation_states
    assert [s.proton_count for s in states] == [3, 2]
    hz1 = {a.name: a for a in states[1].atoms}["HZ1"]
    assert hz1.nonbonded_params.charge == 0.0 and hz1.nonbonded_params.epsilon == 0.0


def test_energy_is_continuous_along_the_edge_and_exact_at_its_ends(ff):
    topology, positions, system, sites, replaced = _prepared(ff, "AS4")
    ctx, lambdas = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    energies = []
    for lam in np.linspace(0.0, 1.0, 21):
        for name, value in lambdas.interpolated(0, 1, 0, lam).items():
            ctx.setParameter(name, value)
        energies.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    energies = np.array(energies)
    assert np.all(np.isfinite(energies))
    lambdas.set_state(ctx, 0, 1)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    lambdas.set_state(ctx, 0, 0)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    assert energies[0] == pytest.approx(e1, abs=1e-9) and energies[-1] == pytest.approx(e0, abs=1e-9)
    steps = np.abs(np.diff(energies))
    assert steps.max() < 0.25 * abs(e1 - e0) + 1.0                          # no jump along the path


@pytest.mark.parametrize("kind, from_state, to_state", [("AS4", 1, 0), ("GL4", 1, 0), ("HIP", 1, 2)])
def test_forces_are_the_gradient_of_the_energy_at_mid_switch(ff, kind, from_state, to_state):
    # GL4 blends torsion phases between its states; HIP's edge joins two non-reference states.
    topology, positions, system, sites, replaced = _prepared(ff, kind)
    ctx, lambdas = _bound_context(system, topology, sites)
    for name, value in lambdas.interpolated(0, from_state, to_state, 0.5).items():
        ctx.setParameter(name, value)
    x = np.array(positions.value_in_unit(u.nanometer))
    ctx.setPositions(x * u.nanometer)
    forces = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    residue = list(topology.residues())[1]
    index_of = {a.name: a.index for a in residue.atoms()}
    h = 1e-5
    for name in index_of:
        i = index_of[name]
        for d in range(3):
            xp, xm = x.copy(), x.copy()
            xp[i, d] += h
            xm[i, d] -= h
            ctx.setPositions(xp * u.nanometer)
            ep = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            ctx.setPositions(xm * u.nanometer)
            em = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            numeric = -(ep - em) / (2 * h)
            assert forces[i, d] == pytest.approx(numeric, abs=0.05 + 1e-4 * abs(numeric)), (name, d)


@pytest.mark.parametrize("kind", ["AS4", "HIP"])
def test_per_state_exceptions_equal_those_of_the_plain_templates(ff, kind):
    topology, positions, system, sites, replaced = _prepared(ff, kind)
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    bindNonbondedExceptions(nb, topology, sites)
    states = ff19sb.residue_state_parameters(ff, kind)
    site = sites[0]
    residue = list(topology.residues())[site.residue_index]
    name_of = {a.index: a.name for a in residue.atoms()}
    for s, state in enumerate(states):
        plain, _ = _plain_template_system(ff, topology, positions, site.residue_index, state.template, state.dummies)
        plain_nb = next(f for f in plain.getForces() if isinstance(f, mm.NonbondedForce))
        # atom indices shift when dummies are deleted: map by (residue, name) through the plain topology
        plain_top = app.Modeller(topology, positions)
        plain_res = list(plain_top.topology.residues())[site.residue_index]
        plain_top.delete([a for a in plain_res.atoms() if a.name in state.dummies])
        plain_index = {(a.residue.index, a.name): a.index for a in plain_top.topology.atoms()}
        alch_atoms = list(topology.atoms())
        plain_params = {}
        for e in range(plain_nb.getNumExceptions()):
            p1, p2, qq, sig, eps = plain_nb.getExceptionParameters(e)
            plain_params[(p1, p2)] = (qq._value, sig._value, eps._value)
        checked = 0
        for exc in site.protonation_states[s].exceptions:
            a1, a2 = alch_atoms[exc.particle1], alch_atoms[exc.particle2]
            if a1.name in state.dummies and a1.residue is residue or a2.name in state.dummies and a2.residue is residue:
                assert exc.charge_product == pytest.approx(0.0, abs=1e-12)
                continue
            key = (plain_index[(a1.residue.index, a1.name)], plain_index[(a2.residue.index, a2.name)])
            qq, sig, eps = plain_params.get(key) or plain_params[key[::-1]]
            assert exc.charge_product == pytest.approx(qq, abs=1e-6)
            assert exc.sigma == pytest.approx(sig, abs=1e-9)
            assert exc.epsilon == pytest.approx(eps, abs=1e-6)
            checked += 1
        assert checked > 0


# ---------------------------------------------------------------------------
# The switch of CpHSimulation with the extra forces
# ---------------------------------------------------------------------------

def _gref(kind):
    return {"metadata": {"units": "kJ/mol"}, "residues": {kind: {"default": 0.0}}}


def _simulation(ff, kind, **kwargs):
    topology, positions, system, sites, replaced = _prepared(ff, kind)
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                        scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref(kind), **kwargs)
    sim.context.setPositions(positions)
    return sim, sites


def test_instantaneous_switch_work_is_the_energy_jump(ff):
    sim, sites = _simulation(ff, "AS4", perturbation_steps=1, propagation_steps=0)
    ctx = sim.context
    sim._lambdas.set_state(ctx, 0, 1)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy()
    sim._lambdas.set_state(ctx, 0, 0)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy()
    sim._lambdas.set_state(ctx, 0, 1)
    work, cached = sim.titration.move.run(Proposal(sites=[0], old_states=[1], new_states=[0]))
    assert work.value_in_unit(u.kilojoule_per_mole) == pytest.approx((e0 - e1).value_in_unit(u.kilojoule_per_mole), abs=1e-6)
    sim.titration.move.reject(cached)


def test_symmetric_switch_is_an_involution_with_the_full_parameter_set(ff):
    sim, sites = _simulation(ff, "AS4", perturbation_steps=4, propagation_steps=4)
    ctx = sim.context
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    sim._lambdas.set_state(ctx, 0, 1)
    x0 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    v0 = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    w_f, _ = sim.titration.move.run(Proposal(sites=[0], old_states=[1], new_states=[0]))
    v_end = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    ctx.setVelocities((-v_end) * u.nanometer / u.picosecond)
    w_b, _ = sim.titration.move.run(Proposal(sites=[0], old_states=[0], new_states=[1]))
    x2 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    v2 = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    assert np.abs(x2 - x0).max() < 1e-9 and np.abs(v2 + v0).max() < 1e-7
    assert (w_f + w_b).value_in_unit(u.kilojoule_per_mole) == pytest.approx(0.0, abs=1e-6)


def test_titration_occupancy_is_exact_on_the_frozen_residue(ff):
    # With massless particles nothing moves, so the instantaneous switch does the same work every
    # time, and with a reference free energy that cancels it the chain is a two-state chain whose
    # protonated fraction is 1 / (1 + 10^(pH - pKa)) exactly: the whole switch machinery of
    # CpHSimulation, custom forces included, has to reproduce that at two pH values.
    import random
    random.seed(20261218)
    topology, positions, system, sites, replaced = _prepared(ff, "AS4")
    for i in range(system.getNumParticles()):
        system.setParticleMass(i, 0.0)
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                        scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref("AS4"),
                        perturbation_steps=1, propagation_steps=0)
    ctx = sim.context
    ctx.setPositions(positions)
    sim._lambdas.set_state(ctx, 0, 1)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy()
    sim._lambdas.set_state(ctx, 0, 0)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy()
    sim._lambdas.set_state(ctx, 0, 1)
    sim.titration.gref_map["residues"]["AS4"]["default"] = -(e1 - e0).value_in_unit(u.kilojoule_per_mole)
    for ph, expected in ((3.0, 1 / (1 + 10 ** (3.0 - 4.0))), (5.0, 1 / (1 + 10 ** (5.0 - 4.0)))):
        sim.setpH(ph)
        sim.titration.resetCounts()
        occ = []
        for k in range(1500):
            sim.runCpHMD(1, 1, record=False)
            if k >= 100:
                occ.append(1 if sim.protonation.getStateVector()[0] == 1 else 0)
            if k % 100 == 0:
                _assert_consistent(sim)                # Context, controller and site agree
        fraction = float(np.mean(occ))
        # two-state chain, non-null proposal with probability 1/2: tau = (1 + lam) / (1 - lam)
        a01, a10 = min(1.0, 10 ** (4.0 - ph)), min(1.0, 10 ** (ph - 4.0))
        lam = 1.0 - (a01 + a10) / 2.0
        tau = (1.0 + lam) / (1.0 - lam)
        sigma = math.sqrt(expected * (1 - expected) * tau / len(occ))
        assert abs(fraction - expected) < 4 * sigma + 0.01, (ph, fraction, expected, sigma)
        assert sim.titration.n_accepted > 0


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------

def test_prepare_topology_adds_the_protons_and_renames(ff):
    pdb = _pdb("AS4")
    assert "HD2" not in {a.name for a in list(pdb.topology.residues())[1].atoms()}
    modeller, chosen = ff19sb.prepare_topology(pdb.topology, pdb.positions, ff)
    residue = list(modeller.topology.residues())[1]
    assert chosen == [1] and residue.name == "ASH"
    assert "HD2" in {a.name for a in residue.atoms()}
    assert len(modeller.positions) == modeller.topology.getNumAtoms()
    modeller2, chosen2 = ff19sb.prepare_topology(pdb.topology, pdb.positions, ff, titratable=[])
    assert chosen2 == [] and list(modeller2.topology.residues())[1].name == "ASP"


def test_prepare_topology_refuses_tyrosine_and_terminal_residues(ff):
    pdb = app.PDBFile(os.path.join(str(DATA_DIR), "pdbs", "ACE-TYR-NME.pdb"))
    with pytest.raises(NotImplementedError, match="tyrosine"):
        ff19sb.prepare_topology(pdb.topology, pdb.positions, ff, titratable=[1])
    with pytest.warns(UserWarning, match="tyrosine"):
        modeller, chosen = ff19sb.prepare_topology(pdb.topology, pdb.positions, ff)   # skipped when not asked
    assert chosen == []
    # a titratable residue at the end of its chain: skipped with a warning, refused when asked for
    topology = _chain_topology(ff, ("ACE", "ALA", "ASP"))
    positions = [mm.Vec3(0, 0, 0)] * topology.getNumAtoms() * u.nanometer
    with pytest.warns(UserWarning, match="terminus"):
        modeller, chosen = ff19sb.prepare_topology(topology, positions, ff, add_hydrogens=False)
    assert chosen == []
    with pytest.raises(ValueError, match="terminus"):
        ff19sb.prepare_topology(topology, positions, ff, titratable=[2], add_hydrogens=False)
    # an index that is not a titratable residue
    with pytest.raises(KeyError, match="not a titratable"):
        ff19sb.prepare_topology(topology, positions, ff, titratable=[1], add_hydrogens=False)
    with pytest.raises(KeyError, match="not in the topology"):
        ff19sb.prepare_topology(topology, positions, ff, titratable=[7], add_hydrogens=False)
    # the caller's topology is left alone
    assert [r.name for r in topology.residues()] == ["ACE", "ALA", "ASP"]


def test_prepare_topology_skips_bridged_cysteines_unless_asked(ff):
    topology = app.Topology()
    sg = []
    for chain_id in ("A", "B"):
        chain = topology.addChain(chain_id)
        previous = None
        for name in ("ACE", "CYS", "NME"):
            template = ff._templates[name]
            residue = topology.addResidue(name, chain)
            atoms = [topology.addAtom(a.name, ff._atomTypes[a.type].element, residue) for a in template.atoms]
            for i, j in template.bonds:
                topology.addBond(atoms[i], atoms[j])
            by_name = {a.name: a for a in atoms}
            if previous is not None:
                topology.addBond(previous["C"], by_name["N"])
            previous = by_name
            if name == "CYS":
                sg.append(by_name["SG"])
    topology.addBond(sg[0], sg[1])
    positions = [mm.Vec3(0, 0, 0)] * topology.getNumAtoms() * u.nanometer
    with pytest.warns(UserWarning, match="disulfide"):
        modeller, chosen = ff19sb.prepare_topology(topology, positions, ff, add_hydrogens=False)
    assert chosen == []
    with pytest.raises(ValueError, match="disulfide"):
        ff19sb.prepare_topology(topology, positions, ff, titratable=[1], add_hydrogens=False)


def test_build_sites_requires_the_prepared_names(ff):
    pdb = _pdb("AS4")
    with pytest.raises(ValueError, match="prepare_topology"):
        ff19sb.build_sites(ff, pdb.topology, [1])


# ---------------------------------------------------------------------------
# The production setting: solvated, PME, constrained hydrogens
# ---------------------------------------------------------------------------

def test_solvated_pme_vertices_match_the_templates(ff):
    pytest.importorskip("openmm")
    ff_water = ff19sb.load_ff19sb("amber14/tip3p.xml")
    pdb = _pdb("AS4")
    modeller, chosen = ff19sb.prepare_topology(pdb.topology, pdb.positions, ff_water)
    modeller.addSolvent(ff_water, model="tip3p", padding=0.7 * u.nanometer)
    kwargs = dict(nonbondedMethod=app.PME, nonbondedCutoff=0.8 * u.nanometer, constraints=app.HBonds,
                  rigidWater=True)
    topology, positions = modeller.topology, modeller.positions
    system = ff_water.createSystem(topology, **kwargs)
    union_system = ff_water.createSystem(topology, **kwargs)
    sites, parameters = ff19sb.build_sites(ff_water, topology, chosen)
    replaced = ff19sb.attach_state_dependent_terms(system, topology, sites, parameters)
    assert replaced.forces[0] and 0 in replaced.cmap

    platform = mm.Platform.getPlatformByName("CPU")
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    bindNonbondedExceptions(nb, topology, sites)
    lambdas = ProtonationLambdas(sites)
    lambdas.register(nb)
    ctx = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtosecond), platform)
    ctx.setPositions(positions)
    states = ff19sb.residue_state_parameters(ff_water, "AS4")
    residue = list(topology.residues())[sites[0].residue_index]
    index_of = {a.name: a.index for a in residue.atoms()}

    def plain_energy(template, dummies, use_dispersion):
        plain_mod = app.Modeller(topology, positions)
        plain_res = list(plain_mod.topology.residues())[sites[0].residue_index]
        plain_mod.delete([a for a in plain_res.atoms() if a.name in dummies])
        list(plain_mod.topology.residues())[sites[0].residue_index].name = template
        plain = ff_water.createSystem(plain_mod.topology, **kwargs)
        next(f for f in plain.getForces() if isinstance(f, mm.NonbondedForce)).setUseDispersionCorrection(use_dispersion)
        pctx = mm.Context(plain, mm.VerletIntegrator(1.0 * u.femtosecond), platform)
        pctx.setPositions(plain_mod.positions)
        e = pctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        del pctx
        return e
    # OpenMM evaluates the long-range dispersion correction once, for the initial state (the
    # protonated template here), and keeps it along a switch: every vertex reproduces its plain
    # template up to the dummy terms and the correction of the initial state in place of its own.
    dispersion = {state.template: plain_energy(state.template, state.dummies, True)
                  - plain_energy(state.template, state.dummies, False) for state in states}
    initial = states[sites[0].current_state].template
    for s, state in enumerate(states):
        lambdas.set_state(ctx, 0, s)
        e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        e_plain = plain_energy(state.template, state.dummies, True)
        dummies = {index_of[n] for n in state.dummies}
        e_dummy = _dummy_terms_energy(union_system, dummies, positions) if dummies else 0.0
        expected = e_plain + e_dummy + dispersion[initial] - dispersion[state.template]
        assert e_alch == pytest.approx(expected, abs=1e-3), (state.template, e_alch, expected)
    delta = dispersion["ASH"] - dispersion["ASP"]
    print(f"dispersion-correction difference between ASH and ASP: {delta:+.4f} kJ/mol")
    assert 0.0 < abs(delta) < 0.5


# ---------------------------------------------------------------------------
# The rest of the titration machinery sees ordinary sites
# ---------------------------------------------------------------------------

def test_histidine_tautomers_are_distinct_macrostates_with_their_own_channels(ff):
    topology, positions, system, sites, replaced = _prepared(ff, "HIP")
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                        scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref("HIP"),
                        perturbation_steps=1, propagation_steps=0)
    site = sim.titration.titration_data.titration_sites[0]
    assert sorted(site.getTitratableHydrogens()) == ["HD1", "HE2"]
    macrostates = [s.macrostate for s in site.protonation_states]
    assert len(set(macrostates)) == 3, macrostates                      # HIP, HID and HIE are told apart


def test_the_prescreen_applies_to_ff19sb_sites(ff):
    import random
    from protonica.prescreen import InherentPKaPrescreen
    random.seed(20261218)
    topology, positions, system, sites, replaced = _prepared(ff, "AS4")
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                        scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref("AS4"),
                        perturbation_steps=1, propagation_steps=0, prescreen=InherentPKaPrescreen())
    sim.context.setPositions(positions)
    sim.protonation.setStateVector([0])
    sim._lambdas.set_state(sim.context, 0, 0)
    sim.setpH(9.0)                                                        # five units above: protonations are stopped
    for _ in range(40):
        sim.runCpHMD(1, 1, record=False)
    assert sim.titration.n_attempts > 0 and sim.titration.n_switches == 0
    assert sim.prescreen_rate == 1.0 and sim.protonation.getStateVector() == [0]


# ---------------------------------------------------------------------------
# Two titratable residues next to each other, and a site that starts deprotonated
# ---------------------------------------------------------------------------

def test_adjacent_titratable_residues_reproduce_both_templates(ff):
    # The shared 1-4 pairs across the peptide bond carry a charge product that depends on both
    # states; their Coulomb part lives in a custom force reading both sites' globals.
    topology = _chain_topology(ff, ("ACE", "ASH", "GLH", "NME"))
    positions = _minimized_coordinates(ff, topology)
    system = ff.createSystem(topology, **SYSTEM_KWARGS)
    union_system = ff.createSystem(topology, **SYSTEM_KWARGS)
    sites, parameters = ff19sb.build_sites(ff, topology, [1, 2])
    replaced = ff19sb.attach_state_dependent_terms(system, topology, sites, parameters)
    assert len(replaced.cross_site_forces) == 1 and len(replaced.cross_site[(0, 1)]) == 10
    ctx, lambdas = _bound_context(system, topology, sites)          # the binder skips the shared pairs
    ctx.setPositions(positions)
    asp_states = ff19sb.residue_state_parameters(ff, "AS4")
    glu_states = ff19sb.residue_state_parameters(ff, "GL4")
    residues = list(topology.residues())
    index_of = {(r.index, a.name): a.index for r in residues for a in r.atoms()}
    for (sa, a_state), (sb, b_state) in itertools.product(enumerate(asp_states), enumerate(glu_states)):
        lambdas.set_state(ctx, 0, sa)
        lambdas.set_state(ctx, 1, sb)
        e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        modeller = app.Modeller(topology, positions)
        res = list(modeller.topology.residues())
        modeller.delete([a for a in res[1].atoms() if a.name in a_state.dummies]
                        + [a for a in res[2].atoms() if a.name in b_state.dummies])
        res = list(modeller.topology.residues())
        res[1].name, res[2].name = a_state.template, b_state.template
        plain = ff.createSystem(modeller.topology, **SYSTEM_KWARGS)
        e_plain = _energy(plain, modeller.positions)
        dummies = {index_of[(1, n)] for n in a_state.dummies} | {index_of[(2, n)] for n in b_state.dummies}
        e_dummy = _dummy_terms_energy(union_system, dummies, positions) if dummies else 0.0
        assert e_alch == pytest.approx(e_plain + e_dummy, abs=1e-3), (a_state.template, b_state.template, e_alch, e_plain, e_dummy)


def test_a_site_may_start_deprotonated(ff):
    topology, positions, system, sites, replaced = _prepared(ff, "AS4")
    sites[0].current_state = 0                                        # start as the carboxylate
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                        scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref("AS4"))
    sim.context.setPositions(positions)
    assert sim.protonation.getStateVector() == [0]
    # the simulation aligned the custom forces' defaults with the start state (the Context would
    # not build otherwise); every global of the site now defaults to the deprotonated vertex
    for force in replaced.forces[0]:
        assert all(force.getGlobalParameterDefaultValue(i) == 0.0 for i in range(force.getNumGlobalParameters()))
    e = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    asp = ff19sb.residue_state_parameters(ff, "AS4")[0]
    plain, plain_positions = _plain_template_system(ff, topology, positions, 1, asp.template, asp.dummies)
    residue = list(topology.residues())[1]
    dummies = {a.index for a in residue.atoms() if a.name in asp.dummies}
    union_system = ff.createSystem(topology, **SYSTEM_KWARGS)
    expected = _energy(plain, plain_positions) + _dummy_terms_energy(union_system, dummies, positions)
    assert e == pytest.approx(expected, abs=5e-4)


# ---------------------------------------------------------------------------
# Chains of several titratable residues, in every combination of their states
# ---------------------------------------------------------------------------

def _chain_vertices_match(ff, names, titratable, tolerance=1e-3):
    """Every combination of the sites' states of a template-built chain reproduces the plain templates."""
    topology = _chain_topology(ff, names)
    positions = _minimized_coordinates(ff, topology)
    system = ff.createSystem(topology, **SYSTEM_KWARGS)
    union_system = ff.createSystem(topology, **SYSTEM_KWARGS)
    sites, parameters = ff19sb.build_sites(ff, topology, titratable)
    replaced = ff19sb.attach_state_dependent_terms(system, topology, sites, parameters)
    ctx, lambdas = _bound_context(system, topology, sites)
    ctx.setPositions(positions)
    all_states = [ff19sb.residue_state_parameters(ff, site.residue_name) for site in sites]
    residues = list(topology.residues())
    index_of = {(r.index, a.name): a.index for r in residues for a in r.atoms()}
    residuals = []
    for combo in itertools.product(*[range(len(states)) for states in all_states]):
        for site_index, s in enumerate(combo):
            lambdas.set_state(ctx, site_index, s)
        e_alch = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        modeller = app.Modeller(topology, positions)
        res = list(modeller.topology.residues())
        to_delete, dummies = [], set()
        for site, states, s in zip(sites, all_states, combo):
            to_delete += [a for a in res[site.residue_index].atoms() if a.name in states[s].dummies]
            dummies |= {index_of[(site.residue_index, n)] for n in states[s].dummies}
        modeller.delete(to_delete)
        res = list(modeller.topology.residues())
        for site, states, s in zip(sites, all_states, combo):
            res[site.residue_index].name = states[s].template
        plain = ff.createSystem(modeller.topology, **SYSTEM_KWARGS)
        e_plain = _energy(plain, modeller.positions)
        e_dummy = _dummy_terms_energy(union_system, dummies, positions) if dummies else 0.0
        residuals.append(e_alch - e_plain - e_dummy)
        assert abs(residuals[-1]) < tolerance, (names, combo, e_alch, e_plain, e_dummy)
    return replaced, residuals


@pytest.mark.parametrize("names, titratable", [
    (("ACE", "ASH", "CYS", "NME"), [1, 2]),            # cysteine keeps its backbone charges
    (("ACE", "CYS", "CYS", "NME"), [1, 2]),
    (("ACE", "ASH", "GLH", "HIP", "NME"), [1, 2, 3]),  # a residue with titratable neighbours on both sides
    (("ACE", "LYS", "LYS", "ASH", "NME"), [1, 2, 3]),
])
def test_chains_of_titratable_residues_reproduce_every_combination(ff, names, titratable):
    replaced, residuals = _chain_vertices_match(ff, names, titratable)
    assert len(replaced.cross_site_forces) == len(titratable) - 1
    # the residual is the constant floor term of the carboxyl dummies, the same in every combination
    assert max(residuals) - min(residuals) < 1e-5


def test_binder_still_refuses_a_shared_pair_it_cannot_carry(ff):
    # Without attach_state_dependent_terms the shared 1-4 pairs keep their charge product and depend
    # on both states: the binder must say so rather than bind them to one site.
    topology = _chain_topology(ff, ("ACE", "ASH", "GLH", "NME"))
    system = ff.createSystem(topology, **SYSTEM_KWARGS)
    sites, parameters = ff19sb.build_sites(ff, topology, [1, 2])
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    with pytest.raises(NotImplementedError, match="two different sites"):
        bindNonbondedExceptions(nb, topology, sites)


def test_edge_of_one_site_with_the_neighbour_in_each_state(ff):
    topology = _chain_topology(ff, ("ACE", "ASH", "GLH", "NME"))
    positions = _minimized_coordinates(ff, topology)
    system = ff.createSystem(topology, **SYSTEM_KWARGS)
    sites, parameters = ff19sb.build_sites(ff, topology, [1, 2])
    ff19sb.attach_state_dependent_terms(system, topology, sites, parameters)
    ctx, lambdas = _bound_context(system, topology, sites)
    x = np.array(positions.value_in_unit(u.nanometer))
    ctx.setPositions(x * u.nanometer)
    atoms = [a.index for r in list(topology.residues())[1:3] for a in r.atoms()]
    for neighbour_state in (0, 1):
        lambdas.set_state(ctx, 1, neighbour_state)
        energies = []
        for lam in np.linspace(0.0, 1.0, 11):
            for name, value in lambdas.interpolated(0, 1, 0, lam).items():
                ctx.setParameter(name, value)
            energies.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        lambdas.set_state(ctx, 0, 1)
        e_start = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        lambdas.set_state(ctx, 0, 0)
        e_end = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        assert energies[0] == e_start and energies[-1] == e_end and np.all(np.isfinite(energies))
        assert np.abs(np.diff(energies)).max() < 0.5 * abs(e_end - e_start) + 1.0
        # forces at mid-switch, over every atom of both residues (the cross-site force included)
        for name, value in lambdas.interpolated(0, 1, 0, 0.5).items():
            ctx.setParameter(name, value)
        ctx.setPositions(x * u.nanometer)
        forces = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        h = 1e-5
        for i in atoms:
            for d in range(3):
                xp, xm = x.copy(), x.copy()
                xp[i, d] += h
                xm[i, d] -= h
                ctx.setPositions(xp * u.nanometer)
                ep = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                ctx.setPositions(xm * u.nanometer)
                em = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                numeric = -(ep - em) / (2 * h)
                assert forces[i, d] == pytest.approx(numeric, abs=0.05 + 1e-4 * abs(numeric)), (i, d)
        ctx.setPositions(x * u.nanometer)


def test_constant_ph_residue_names_in_a_pdb_are_refused_with_a_clear_error(ff):
    topology = _chain_topology(ff, ("ACE", "ASH", "NME"))
    list(topology.residues())[1].name = "AS4"
    # a PDB reader would not have bonded AS4 to its neighbours: remove the peptide bonds
    bare = app.Topology()
    chain = bare.addChain("A")
    atoms = {}
    for residue in topology.residues():
        r = bare.addResidue(residue.name, chain)
        for a in residue.atoms():
            atoms[a] = bare.addAtom(a.name, a.element, r)
    for a, b in topology.bonds():
        if a.residue is b.residue:
            bare.addBond(atoms[a], atoms[b])
    positions = [mm.Vec3(0, 0, 0)] * bare.getNumAtoms() * u.nanometer
    with pytest.raises(ValueError, match="not bonded"):
        ff19sb.prepare_topology(bare, positions, ff, add_hydrogens=False)


# ---------------------------------------------------------------------------
# Bookkeeping: the Context, the controller and the sites agree after every kind of move
# ---------------------------------------------------------------------------

def _assert_consistent(sim):
    """Globals at the vertex of current_state, controller vector equal to the sites, energy at that vertex."""
    lambdas = sim._lambdas
    sites = sim.titration.titration_data.titration_sites
    vector = sim.protonation.getStateVector()
    assert vector == [s.current_state for s in sites]
    for site_index, state in enumerate(vector):
        for name, value in lambdas.vertex(site_index, state).items():
            assert sim.context.getParameter(name) == value, (site_index, name)
    e = sim.context.getState(getEnergy=True).getPotentialEnergy()
    lambdas.set_state_vector(sim.context, vector)
    assert sim.context.getState(getEnergy=True).getPotentialEnergy() == e


@pytest.mark.parametrize("kind, prescreen", [("AS4", False), ("HIP", False), ("AS4", True)])
def test_bookkeeping_stays_consistent_through_accepted_rejected_and_stopped_moves(ff, kind, prescreen):
    import random
    from protonica.prescreen import InherentPKaPrescreen
    random.seed(20261218)
    topology, positions, system, sites, replaced = _prepared(ff, kind)
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                        scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref(kind),
                        perturbation_steps=1, propagation_steps=0,
                        prescreen=InherentPKaPrescreen(leniency_kT=0.5) if prescreen else None)
    ctx = sim.context
    ctx.setPositions(positions)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 2)
    site = sim.titration.titration_data.titration_sites[0]
    # a reference energy near the vacuum jump keeps both directions alive
    e_by_state = []
    for s in range(len(site.protonation_states)):
        sim._lambdas.set_state(ctx, 0, s)
        e_by_state.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    sim._lambdas.set_state(ctx, 0, site.current_state)
    jump = e_by_state[-1] - e_by_state[0] if kind == "AS4" else 0.0
    sim.titration.gref_map["residues"][kind]["default"] = -jump
    _assert_consistent(sim)
    outcomes = set()
    for ph in (2.0, 4.0, 7.0):
        sim.setpH(ph)
        for _ in range(60):
            before = sim.protonation.getStateVector()
            attempts, accepted, switches = sim.titration.n_attempts, sim.titration.n_accepted, sim.titration.n_switches
            sim.runCpHMD(1, 2, record=False)
            after = sim.protonation.getStateVector()
            _assert_consistent(sim)
            if sim.titration.n_attempts > attempts:
                if sim.titration.n_accepted > accepted:
                    outcomes.add("accepted"); assert after != before
                elif sim.titration.n_switches > switches:
                    outcomes.add("rejected"); assert after == before
                else:
                    outcomes.add("stopped"); assert after == before
            else:
                assert after == before
    # the chain is stochastic (the integrator's random stream is not seeded), so only the outcomes
    # that every run produces are required here; accepted moves are checked for consistency in
    # test_titration_occupancy_is_exact_on_the_frozen_residue, which is deterministic
    assert ("stopped" if prescreen else "rejected") in outcomes, outcomes
    assert sim.titration.n_attempts > 0
    # the counters add up
    tm = sim.titration
    assert tm.n_accepted <= tm.n_switches <= tm.n_attempts
    assert tm.acceptance_rate == pytest.approx(tm.n_accepted / tm.n_attempts)
    assert tm.switch_acceptance_rate == pytest.approx(tm.n_accepted / tm.n_switches)
    assert sim.prescreen_rate == pytest.approx(1 - tm.n_switches / tm.n_attempts)


def test_the_hybrid_engine_refuses_full_parameter_states_and_leaves_the_system_pristine(ff):
    from protonica.hybrid import GBSoluteModel, HybridGBOptions
    topology, positions, system, sites, replaced = _prepared(ff, "AS4")
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    with pytest.raises(NotImplementedError, match="hybrid engine"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE, hybrid=HybridGBOptions(),
                      reference_energies=_gref("AS4"))
    # refused before the System was touched: the same System still builds with the NCMC engine
    assert nb.getNumGlobalParameters() == 0 and nb.getNumParticleParameterOffsets() == 0
    CpHSimulation(topology, system, createCpHMDIntegrator(), sites, REFERENCE,
                  scheduler=Scheduler(pair_probability=0.0), reference_energies=_gref("AS4"))
    # the sites alone, without their custom forces, are refused by the GB model as well
    plain = ff.createSystem(topology, **SYSTEM_KWARGS)
    plain_nb = next(f for f in plain.getForces() if isinstance(f, mm.NonbondedForce))
    bindNonbondedExceptions(plain_nb, topology, sites)
    with pytest.raises(NotImplementedError, match="Lennard-Jones"):
        GBSoluteModel(plain, topology, sites, HybridGBOptions(), platform=REFERENCE)


def test_the_legacy_base_parameter_writer_refuses_an_offset_registered_force(ff):
    from protonica.ncmc import LinearPerturbation
    topology, positions, system, sites, replaced = _prepared(ff, "AS4")
    ctx, lambdas = _bound_context(system, topology, sites)
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    s1, s0 = sites[0].protonation_states[1], sites[0].protonation_states[0]
    with pytest.raises(RuntimeError, match="offsets"):
        LinearPerturbation().apply(nb, s1.atoms, s0.atoms, 1.0, s1.exceptions, s0.exceptions)

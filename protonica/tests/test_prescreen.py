"""
Tests of protonica.prescreen: the two-step inherent-pKa acceptance (Chen & Roux 2015; NAMD).

Pinned here:
- the inherent chemical term of a move (reference pKa by default, per-site and per-proton
  overrides, no reference-energy term) against protonation_bias,
- the two stage-1 probabilities and their relation to the Chen-Roux factorization,
- validation of the settings, of the keys against the sites of the simulation, and the read-only
  mapping,
- the rejected-move velocity protocol on a stage-1 rejection (flip or redraw, no switch run),
- the counters n_switches / prescreen_rate / switch_acceptance_rate and the CpHSimulation plumbing,
- exactness on a system with an analytically known protonated fraction: massless particles never
  move, so the instantaneous switch does a constant work dU and the fraction is
  1/(1 + e^{(dU + b)/kT}) exactly; the pre-screened chains (zero leniency, with leniency, with an
  arbitrary inherent pKa) must all reproduce it while skipping the expected share of switches, and a
  correction of the wrong sign or none at all moves the fraction by more than ten standard errors,
- a proton-transfer proposal's inherent term,
- the hybrid engine running stage 1 before its GB move.
"""
import copy
import dataclasses
import json
import math
import pickle
import random

import numpy as np
import pytest
import openmm as mm
import openmm.app as app
from openmm import unit as u

from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.moves import Proposal, Scheduler
from protonica.ncmc import leapfrog_reversed_velocities
from protonica.prescreen import InherentPKaPrescreen
from protonica.titration import protonation_bias
from protonica.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite

REFERENCE = mm.Platform.getPlatformByName("Reference")
LN10 = math.log(10.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _state(names, charges, proton_count, first_index=0):
    atoms = [Atom(name, first_index + i, NonBondedParams(q, 0.3, 0.5))
             for i, (name, q) in enumerate(zip(names, charges))]
    return ProtonationState(atoms=atoms, proton_count=proton_count)


def _as4_site(q_deprot=(-0.8, 0.0), q_prot=(-0.5, 0.4)):
    names = ("OD1", "HD11")
    return TitrationSite(residue_index=0, residue_name="AS4", current_state=0,
                         protonation_states=[_state(names, q_deprot, 0), _state(names, q_prot, 1)])


def _hip_site(index=1):
    """A histidine-like site with the two channels of pKa.json (HD1 / HE2)."""
    names = ("HD1", "HE2")
    return TitrationSite(residue_index=index, residue_name="HIP", current_state=0,
                         protonation_states=[_state(names, (0.3, 0.3), 2, 2 * index),     # HIP
                                             _state(names, (0.0, 0.3), 1, 2 * index),     # HIE
                                             _state(names, (0.3, 0.0), 1, 2 * index)])    # HID


def _live_sim(site, pH, prescreen=None, reference_energies=None, rejection_velocities="reverse",
              propagation_steps=0, perturbation_steps=1, seed=7, fixed=False):
    """
    One site plus a water particle on the Reference platform, with an instantaneous switch by default.
    ``fixed=True`` makes the particles massless, so nothing moves and the energy jump of the switch is
    a constant: the chain is then a two-state Markov chain with an analytically known occupancy.
    """
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(3):
        system.addParticle(0.0 if fixed else 12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)
    top = app.Topology()
    chain = top.addChain(id="A")
    res = top.addResidue("AS4", chain, id="1")
    top.addAtom("OD1", app.element.oxygen, res)
    top.addAtom("HD11", app.element.hydrogen, res)
    hoh = top.addResidue("HOH", chain, id="2")
    top.addAtom("O", app.element.oxygen, hoh)
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site], REFERENCE,
                        scheduler=Scheduler(pair_probability=0.0), prescreen=prescreen,
                        reference_energies=reference_energies, rejection_velocities=rejection_velocities,
                        propagation_steps=propagation_steps, perturbation_steps=perturbation_steps)
    sim.setpH(pH)
    if fixed:
        sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(3.0, 0, 0), mm.Vec3(6.0, 0, 0)] * u.nanometer)
    else:
        sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
        sim.context.setVelocitiesToTemperature(300 * u.kelvin, seed)
    return sim


def _energy_jump_kT(sim):
    """U(protonated) - U(deprotonated) at the current (fixed) coordinates, in kT."""
    ctx = sim.context
    def energy(state):
        sim._lambdas.set_state(ctx, 0, state)
        return ctx.getState(getEnergy=True).getPotentialEnergy()
    u_d, u_p = energy(0), energy(1)
    sim._lambdas.set_state(ctx, 0, sim.protonation.getStateVector()[0])
    return float((u_p - u_d) / sim._RT())


ZERO_GREF = {"metadata": {"units": "kJ/mol"},
             "residues": {"AS4": {"default": 0.0}, "HIP": {"default": 0.0}}}


def _bias_kT(sim, proposal):
    rt = sim._RT()
    tm = sim.titration
    return float(protonation_bias(proposal, tm.titration_data.titration_sites, tm.pka_map, tm.gref_map,
                                  float(sim.getpH()), rt) / rt)


# ---------------------------------------------------------------------------
# The inherent term and the stage-1 probabilities
# ---------------------------------------------------------------------------

def test_inherent_term_is_the_pH_part_of_the_bias_by_default():
    # With the reference pKa and zero reference energies the inherent term IS the bias.
    sim = _live_sim(_as4_site(), pH=5.3, reference_energies=ZERO_GREF)
    prop = Proposal(sites=[0], old_states=[0], new_states=[1])
    screen = InherentPKaPrescreen()
    sites = sim.titration.titration_data.titration_sites
    b = screen.inherent_bias_kT(prop, sites, sim.titration.pka_map, 5.3)
    assert b == pytest.approx(_bias_kT(sim, prop), abs=1e-12)
    assert b == pytest.approx(LN10 * (5.3 - 4.0))                       # protonation, nu = +1
    rev = Proposal(sites=[0], old_states=[1], new_states=[0])
    assert screen.inherent_bias_kT(rev, sites, sim.titration.pka_map, 5.3) == pytest.approx(-b)
    # the reference free energy is NOT part of the inherent term
    sim2 = _live_sim(_as4_site(), pH=5.3, reference_energies={"metadata": {"units": "kJ/mol"},
                                                              "residues": {"AS4": {"default": 10.0}}})
    assert screen.inherent_bias_kT(prop, sites, sim2.titration.pka_map, 5.3) == pytest.approx(b)
    assert _bias_kT(sim2, prop) != pytest.approx(b)


def test_per_site_and_per_proton_overrides():
    sites = [_as4_site(), _hip_site(1)]
    pka_map = {"residues": {"AS4": {"default": 4.0}, "HIP": {"HD1": 6.5, "HE2": 7.1}}}
    # a single value for a site applies to every channel; a mapping sets channels individually
    screen = InherentPKaPrescreen(inherent_pka={0: 3.2, 1: {"HD1": 6.0}})
    def term(site, old, new):
        return screen.inherent_bias_kT(Proposal(sites=[site], old_states=[old], new_states=[new]),
                                       sites, pka_map, 7.0)

    assert term(0, 0, 1) == pytest.approx(LN10 * (7.0 - 3.2))
    # HIP -> HIE removes HD1 (nu = -1): the overridden channel
    assert term(1, 0, 1) == pytest.approx(-LN10 * (7.0 - 6.0))
    # HIP -> HID removes HE2: not overridden, the reference value is used
    assert term(1, 0, 2) == pytest.approx(-LN10 * (7.0 - 7.1))
    # a tautomer change keeps the difference of the two channels
    assert term(1, 1, 2) == pytest.approx(LN10 * (7.0 - 6.0) - LN10 * (7.0 - 7.1))
    # an unchanged site contributes nothing
    assert term(0, 1, 1) == 0.0


def test_stage1_probabilities_and_the_chen_roux_factorization():
    screen = InherentPKaPrescreen()
    for b in (-3.0, -0.5, 0.0, 0.7, 4.0):
        log_g, log_g_rev = screen.log_stage1(b)
        assert log_g == pytest.approx(min(0.0, -b)) and log_g_rev == pytest.approx(min(0.0, b))
        # product of the stages for a move with log ratio log_r: g * min(1, R g_rev/g)
        for log_r in (-2.0, 0.0, 1.5):
            two_step = math.exp(log_g) * math.exp(min(0.0, log_r + log_g_rev - log_g))
            factorized = min(1.0, math.exp(-b)) * min(1.0, math.exp(log_r + b))   # Chen & Roux
            assert two_step == pytest.approx(factorized, rel=1e-12)
            assert two_step <= min(1.0, math.exp(log_r)) + 1e-12     # never more than the one-step test
    lenient = InherentPKaPrescreen(leniency_kT=1.5)
    assert lenient.log_stage1(0.7) == (0.0, 0.0)                      # within the leniency: always run
    assert lenient.log_stage1(4.0)[0] == pytest.approx(1.5 - 4.0)


def test_settings_are_validated_and_frozen():
    with pytest.raises(ValueError, match="leniency"):
        InherentPKaPrescreen(leniency_kT=-0.1)
    with pytest.raises(ValueError, match="leniency"):
        InherentPKaPrescreen(leniency_kT=float("nan"))
    with pytest.raises(ValueError, match="inherent_pka"):
        InherentPKaPrescreen(inherent_pka={0: float("inf")})
    with pytest.raises(ValueError, match="inherent_pka"):
        InherentPKaPrescreen(inherent_pka={0: {}})
    screen = InherentPKaPrescreen(inherent_pka={"2": 5, np.int64(3): {"HD1": 6.0}})
    assert screen.inherent_pka == {2: 5.0, 3: {"HD1": 6.0}}          # digit strings, numpy ints
    for bad in ({2.7: 5.0}, {True: 5.0}, {"HD1": 5.0}, {None: 5.0}):
        with pytest.raises(TypeError, match="site index"):
            InherentPKaPrescreen(inherent_pka=bad)
    with pytest.raises(TypeError, match="mapping"):
        InherentPKaPrescreen(inherent_pka=[5.0])
    assert InherentPKaPrescreen(inherent_pka=None).inherent_pka == {}
    with pytest.raises(ValueError, match="leniency"):
        InherentPKaPrescreen(leniency_kT=True)                        # a bool is not a leniency
    assert InherentPKaPrescreen(leniency_kT=2).leniency_kT == 2.0 and \
        isinstance(InherentPKaPrescreen(leniency_kT=2).leniency_kT, float)
    with pytest.raises(dataclasses.FrozenInstanceError):
        screen.leniency_kT = 2.0
    with pytest.raises(TypeError):
        screen.inherent_pka[2] = 9.0                                               # read-only mapping
    with pytest.raises(TypeError):
        screen.inherent_pka[3]["HD1"] = 9.0
    assert screen == InherentPKaPrescreen(inherent_pka={2: 5.0, 3: {"HD1": 6}})
    assert hash(screen) == hash(InherentPKaPrescreen(inherent_pka={2: 5.0, 3: {"HD1": 6}}))
    assert hash(screen) != hash(InherentPKaPrescreen(inherent_pka={2: 5.5, 3: {"HD1": 6}}))
    with pytest.raises(ValueError, match="No pKa"):
        InherentPKaPrescreen().inherent_pka_of(0, "XYZ", "H", {"residues": {}})


def test_settings_copy_pickle_and_serialize_as_plain_data():
    # Settings travel: deep copies, pickles (replica exchange, multiprocessing), asdict / JSON for
    # logging; each gives back equal, still read-only settings or plain data.
    screen = InherentPKaPrescreen(leniency_kT=1.5, inherent_pka={0: 5.5, 1: {"HD1": 6.0, "HE2": 6.8}})
    for other in (copy.deepcopy(screen), copy.copy(screen), pickle.loads(pickle.dumps(screen)),
                  dataclasses.replace(screen, leniency_kT=1.5)):
        assert other == screen and other.inherent_pka == {0: 5.5, 1: {"HD1": 6.0, "HE2": 6.8}}
        with pytest.raises(TypeError):
            other.inherent_pka[0] = 9.0
        with pytest.raises(TypeError):
            other.inherent_pka[1]["HD1"] = 9.0
    assert dataclasses.replace(screen, leniency_kT=0.0) != screen
    plain = json.loads(json.dumps(dataclasses.asdict(screen)))
    assert plain == {"leniency_kT": 1.5, "inherent_pka": {"0": 5.5, "1": {"HD1": 6.0, "HE2": 6.8}}}
    assert InherentPKaPrescreen(**json.loads(json.dumps(dataclasses.asdict(screen)))) == screen


def test_overrides_are_checked_against_the_simulation():
    # A misnamed site or proton would otherwise fall back to the reference pKa in silence.
    with pytest.raises(ValueError, match="site 99"):
        _live_sim(_as4_site(), pH=4.0, prescreen=InherentPKaPrescreen(inherent_pka={99: 5.0}))
    with pytest.raises(ValueError, match="HD2"):
        _live_sim(_as4_site(), pH=4.0, prescreen=InherentPKaPrescreen(inherent_pka={0: {"HD2": 6.0}}))
    sim = _live_sim(_as4_site(), pH=4.0, prescreen=InherentPKaPrescreen(inherent_pka={0: {"HD11": 6.0}}))
    assert sim.titration.prescreen.inherent_pka[0]["HD11"] == 6.0
    with pytest.raises(TypeError, match="InherentPKaPrescreen"):
        _live_sim(_as4_site(), pH=4.0, prescreen={"leniency_kT": 1.0})


# ---------------------------------------------------------------------------
# The manager: stage 1 before the switch, counters, velocity protocol
# ---------------------------------------------------------------------------

def _velocities(sim):
    state = sim.context.getState(getVelocities=True)
    return state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)


def test_stage1_rejection_flips_the_momenta_and_runs_no_switch(monkeypatch):
    # pH far above the pKa: a protonation is hopeless on the inherent term (g = 10^-6), so every
    # attempt from the deprotonated state is stopped at stage 1.
    random.seed(20261217)
    sim = _live_sim(_as4_site(), pH=10.0, prescreen=InherentPKaPrescreen(), reference_energies=ZERO_GREF)
    ran = []
    original = sim.titration.move.run
    monkeypatch.setattr(sim.titration.move, "run", lambda proposal: (ran.append(1), original(proposal))[1])
    v0 = _velocities(sim).copy()
    md = sim.compoundIntegrator.getIntegrator(0)
    reversal = leapfrog_reversed_velocities(sim.context, v0, md.getStepSize(),
                                            groups=md.getIntegrationForceGroups()).value_in_unit(u.nanometer / u.picosecond)
    accepted = sim.titration._run_proposal(Proposal(sites=[0], old_states=[0], new_states=[1]))
    assert not accepted and ran == []
    assert np.allclose(_velocities(sim), reversal, rtol=0, atol=1e-12)          # the momentum flip (leapfrog)
    assert sim.titration.n_attempts == 1 and sim.titration.n_switches == 0
    assert sim.titration.prescreen_rate == 1.0 and sim.protonation.getStateVector() == [0]


def test_stage1_rejection_reinitializes_velocities_when_asked():
    random.seed(20261217)
    sim = _live_sim(_as4_site(), pH=10.0, prescreen=InherentPKaPrescreen(), reference_energies=ZERO_GREF,
                    rejection_velocities="reinitialize")
    v0 = _velocities(sim).copy()
    sim.titration._run_proposal(Proposal(sites=[0], old_states=[0], new_states=[1]))
    v1 = _velocities(sim)
    assert not np.allclose(v1, v0) and not np.allclose(v1, -v0)


def test_favorable_moves_always_run_their_switch():
    # pH far below the pKa: protonation is favorable on the inherent term, g = 1, so the switch runs.
    sim = _live_sim(_as4_site(), pH=1.0, prescreen=InherentPKaPrescreen(), reference_energies=ZERO_GREF)
    for _ in range(5):
        sim.protonation.setStateVector([0])
        sim.titration._run_proposal(Proposal(sites=[0], old_states=[0], new_states=[1]))
    assert sim.titration.n_switches == 5 and sim.titration.prescreen_rate == 0.0


def test_counters_and_plumbing():
    # One unit above the pKa with half a kT of leniency: protonation attempts pass stage 1 with
    # probability 0.17, deprotonation attempts always run, so both branches are exercised.
    random.seed(20261217)
    sim = _live_sim(_as4_site(), pH=5.0, prescreen=InherentPKaPrescreen(leniency_kT=0.5),
                    reference_energies=ZERO_GREF)
    assert sim.titration.prescreen is not None and sim.titration.prescreen.leniency_kT == 0.5
    assert math.isnan(sim.titration.prescreen_rate) and math.isnan(sim.titration.switch_acceptance_rate)
    sim.runCpHMD(60, 1, record=False)
    tm = sim.titration
    assert 1 <= tm.n_switches < tm.n_attempts and tm.n_accepted <= tm.n_switches
    assert 0.0 < tm.prescreen_rate < 1.0
    assert tm.prescreen_rate == pytest.approx(1 - tm.n_switches / tm.n_attempts)
    assert tm.switch_acceptance_rate == pytest.approx(tm.n_accepted / tm.n_switches)
    assert sim.prescreen_rate == tm.prescreen_rate
    assert sim.switch_acceptance_rate == tm.switch_acceptance_rate
    assert sim.acceptance_rate == tm.acceptance_rate
    sim.resetAcceptanceCounts()
    assert tm.n_switches == 0 and math.isnan(tm.prescreen_rate) and math.isnan(tm.switch_acceptance_rate)
    assert math.isnan(sim.prescreen_rate) and math.isnan(sim.switch_acceptance_rate)
    plain = _live_sim(_as4_site(), pH=4.0, reference_energies=ZERO_GREF)
    plain.runCpHMD(10, 1, record=False)
    assert plain.titration.prescreen is None and plain.titration.prescreen_rate == 0.0
    assert plain.titration.switch_acceptance_rate == plain.titration.acceptance_rate


# ---------------------------------------------------------------------------
# Exactness on an analytically known system
# ---------------------------------------------------------------------------

def _protonated_fraction(sim, sweeps, burn=200):
    occ = []
    for k in range(sweeps):
        sim.runCpHMD(1, 1, record=False)
        if k >= burn:
            occ.append(sim.protonation.getStateVector()[0])
    return float(np.mean(occ)), len(occ)


def _chain_deviation_in_sigma(prescreen, sweeps=6000):
    """
    Run the two-state chain of the exactness test; return ``(deviation of the occupancy in standard
    errors, sim, exact occupancy)``.

    Massless particles never move, so the energy jump dU of the instantaneous switch is a constant
    and the chain is a two-state Markov chain. Its total acceptances are min{g, R g'} for the
    protonation and min{g', g / R} for the deprotonation, R = exp(-(dU + b)/kT) and g, g' the two
    stage-1 probabilities (both 1 without a pre-screen); their ratio is R whatever g is, so the
    occupancy is 1/(1 + exp((dU + b)/kT)) exactly, b = kT ln10 (pH - pKa) at zero reference energy.
    Python's random module is the only source of randomness here, so the run is reproducible.
    """
    random.seed(20261217)
    site = _as4_site(q_deprot=(-0.8, 0.0), q_prot=(-0.8, 0.1))
    sim = _live_sim(site, pH=4.65, prescreen=prescreen, reference_energies=ZERO_GREF, fixed=True)
    du = _energy_jump_kT(sim)
    b = LN10 * (4.65 - 4.0)
    exact = 1.0 / (1.0 + math.exp(du + b))
    assert 0.2 < exact < 0.8, (du, b, exact)                 # a half-way case, where the test has power
    f, n = _protonated_fraction(sim, sweeps=sweeps)
    # Successive sweeps are correlated: the proposal is non-null with probability 1/2 and the
    # total acceptances are a01 = min{g, R g'} and a10 = min{g', g / R}, so the second eigenvalue
    # of the chain is lam = 1 - (a01 + a10) / 2 and its integrated autocorrelation time
    # tau = (1 + lam) / (1 - lam). Allow four sigma of n / tau effective samples.
    if prescreen is None:
        log_g, log_g_rev = 0.0, 0.0
    else:
        b_inh = prescreen.inherent_bias_kT(Proposal(sites=[0], old_states=[0], new_states=[1]),
                                           sim.titration.titration_data.titration_sites,
                                           sim.titration.pka_map, 4.65)
        log_g, log_g_rev = prescreen.log_stage1(b_inh)
    a01 = min(math.exp(log_g), math.exp(-(du + b) + log_g_rev))
    a10 = min(math.exp(log_g_rev), math.exp(du + b + log_g))
    lam = 1.0 - (a01 + a10) / 2.0
    tau = (1.0 + lam) / (1.0 - lam)
    sigma = math.sqrt(exact * (1 - exact) * tau / n)
    return (f - exact) / sigma, sim, exact


@pytest.mark.parametrize("prescreen", [
    None,
    InherentPKaPrescreen(),
    InherentPKaPrescreen(leniency_kT=1.0),
    InherentPKaPrescreen(inherent_pka={0: 5.5}),           # an arbitrary inherent pKa: exact all the same
])
def test_prescreened_chains_reproduce_the_analytic_fraction(prescreen):
    deviation, sim, exact = _chain_deviation_in_sigma(prescreen)
    assert abs(deviation) < 4.0, (deviation, prescreen)
    b = LN10 * (4.65 - 4.0)
    if prescreen is not None and prescreen.leniency_kT == 0.0 and not prescreen.inherent_pka:
        # Share of non-null attempts stopped at stage 1: the protonation attempts (made while
        # deprotonated, a fraction 1 - exact of the time) pass with probability exp(-b), the
        # deprotonation attempts always run.
        expected_skip = (1 - exact) * (1 - math.exp(-b))
        assert abs(sim.titration.prescreen_rate - expected_skip) < 0.05


@pytest.mark.parametrize("wrong", ["negated", "dropped"])
def test_exactness_test_has_teeth(monkeypatch, wrong):
    # Negative control for the test above: with the stage-2 correction negated or dropped, the same
    # chain lands more than ten standard errors from the analytic fraction (measured -25 and -17).
    from protonica.titration import TitrationManager
    original = TitrationManager._acceptMove

    def broken(self, proposal, work, log_correction=0.0):
        return original(self, proposal, work, -log_correction if wrong == "negated" else 0.0)

    monkeypatch.setattr(TitrationManager, "_acceptMove", broken)
    deviation, _, _ = _chain_deviation_in_sigma(InherentPKaPrescreen())
    assert abs(deviation) > 10.0, deviation


def test_the_energy_jump_is_constant_on_the_fixed_system():
    # The premise of the exactness test above: nothing moves, so the work of the instantaneous
    # switch equals the energy jump at the fixed coordinates, every time.
    site = _as4_site(q_deprot=(-0.8, 0.0), q_prot=(-0.8, 0.1))
    sim = _live_sim(site, pH=4.65, reference_energies=ZERO_GREF, fixed=True)
    du = _energy_jump_kT(sim)
    sim.runCpHMD(5, 1, record=False)
    sim.protonation.setStateVector([0])
    sim._lambdas.set_state(sim.context, 0, 0)
    work, cached = sim.titration.move.run(Proposal(sites=[0], old_states=[0], new_states=[1]))
    assert float(work / sim._RT()) == pytest.approx(du, abs=1e-9)
    sim.titration.move.reject(cached)


# ---------------------------------------------------------------------------
# Proton transfers and the hybrid engine
# ---------------------------------------------------------------------------

def test_transfer_proposal_inherent_term_is_the_difference_of_the_sites():
    glu = TitrationSite(residue_index=1, residue_name="GL4", current_state=1, protonation_states=[
        ProtonationState(atoms=[Atom("OE1", 2, NonBondedParams(-0.8, 0.3, 0.5)),
                                Atom("HE11", 3, NonBondedParams(0.0, 0.3, 0.5))], proton_count=0),
        ProtonationState(atoms=[Atom("OE1", 2, NonBondedParams(-0.5, 0.3, 0.5)),
                                Atom("HE11", 3, NonBondedParams(0.4, 0.3, 0.5))], proton_count=1)])
    sites = [_as4_site(), glu]
    pka_map = {"residues": {"AS4": {"default": 4.0}, "GL4": {"default": 4.4}}}
    transfer = Proposal(sites=[0, 1], old_states=[0, 1], new_states=[1, 0], log_q_fwd=0.0, log_q_rev=0.0)
    screen = InherentPKaPrescreen()
    # +1 proton on AS4, -1 on GL4: the pH cancels and the difference of the pKa values remains
    assert screen.inherent_bias_kT(transfer, sites, pka_map, 7.0) == pytest.approx(LN10 * (4.4 - 4.0))


def test_hybrid_engine_runs_stage1_before_its_gb_move(monkeypatch):
    # The hybrid engine goes through the same _run_proposal, so a hopeless protonation (pH 10 on an
    # aspartate) is stopped before the GB move runs; its rejection is a no-op, so the velocities stay.
    from protonica.hybrid import HybridGBOptions
    from protonica.tests.test_hybrid import _vacuum_compound
    random.seed(20261217)
    system, topology, positions, sites = _vacuum_compound("AS4")
    table = {"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": 1.5}}}
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, platform=REFERENCE,
                        hybrid=HybridGBOptions(), reference_energies=table,
                        prescreen=InherentPKaPrescreen(leniency_kT=0.5))
    assert sim.titration.prescreen.leniency_kT == 0.5
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 3)
    sim.setpH(10.0)
    state0 = list(sim.protonation.getStateVector())
    ran = []
    monkeypatch.setattr(sim.titration.move, "run", lambda proposal: ran.append(proposal))
    v0 = _velocities(sim).copy()
    accepted = sim.titration._run_proposal(Proposal(sites=[0], old_states=[0], new_states=[1]))
    assert not accepted and ran == []
    assert sim.titration.n_attempts == 1 and sim.titration.n_switches == 0
    assert sim.titration.prescreen_rate == 1.0
    assert np.array_equal(_velocities(sim), v0)
    assert list(sim.protonation.getStateVector()) == state0

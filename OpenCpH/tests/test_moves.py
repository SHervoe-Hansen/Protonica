"""
Unit tests for OpenCpH.moves -- the Monte Carlo proposal layer.

Scope: proposal distribution + log_q + the Scheduler sweep. The physical switching
work is covered by the ncmc tests; the full accept/reject cycle by the titration tests.

SingleSiteMove proposes a change for a GIVEN site (chosen by the Scheduler): a
macrostate uniformly (including the current one), then a microstate within it
uniformly. The Scheduler turns one NCMC stage into a sweep -- one proposal per site,
covering every site exactly once, in random order.

Properties locked here:
1. Degeneracy-free single-site distribution (every amino acid, stochastic).
2. Ergodicity: tautomers mix even when the other macrostate is locked out.
3. The sweep is a true cover (every site once) and gives correct per-site marginals on
   a multi-residue system.
"""
import itertools
import math
import os
import random
from collections import Counter

import pytest

from OpenCpH.cphforcefield import CpHForceField
from OpenCpH.titration_data import TitrationData, TitrationSite, ProtonationState
from OpenCpH.moves import SingleSiteMove, Scheduler, Proposal

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
XML = os.path.join(_ROOT, "data", "amber10-constph.xml")

AMINO_ACIDS = ["AS4", "GL4", "CYS", "LYS", "TYR", "HIP"]
TAUTOMER_RESIDUES = ["AS4", "GL4", "HIP"]


@pytest.fixture(scope="module")
def ff():
    return CpHForceField(XML)


def _site_from_forcefield(residue_name, forcefield, residue_index=0):
    return TitrationSite(
        residue_index=residue_index,
        residue_name=residue_name,
        protonation_states=forcefield.getResidueStates(residue_name),
        current_state=0,
    )


def _degeneracy_free_target(states):
    """Per-state-index target: each macrostate 1/K, uniform within (zero energy)."""
    macro_sizes = Counter(s.proton_count for s in states)
    n_macros = len(macro_sizes)
    return {k: (1.0 / n_macros) / macro_sizes[states[k].proton_count] for k in range(len(states))}


def _run_single_site_chain(site, n_trials, energies=None):
    """
    Proposal-only Markov chain on a single site, applying the same MH acceptance as
    titration._acceptMove with zero NCMC work. ``energies`` is an optional per-state
    energy (RT units); None means zero. Returns per-state visit counts.
    """
    data = TitrationData([site])
    counts: Counter = Counter()
    for _ in range(n_trials):
        p = SingleSiteMove.propose(data, 0)
        old, new = p.old_states[0], p.new_states[0]
        de = 0.0 if energies is None else (energies[new] - energies[old])
        log_accept = -de + (p.log_q_rev - p.log_q_fwd)
        if log_accept >= 0.0 or math.log(random.random()) < log_accept:
            site.current_state = new
        counts[site.current_state] += 1
    return counts


def _run_sweep_chain(sites, n_stages):
    """Proposal-only chain over full Scheduler sweeps at zero energy; per-site counts."""
    data = TitrationData(sites)
    counts = [Counter() for _ in sites]
    for _ in range(n_stages):
        for p in Scheduler.propose_sweep(data):
            si, old, new = p.sites[0], p.old_states[0], p.new_states[0]
            log_accept = p.log_q_rev - p.log_q_fwd
            if log_accept >= 0.0 or math.log(random.random()) < log_accept:
                sites[si].current_state = new
        for si, s in enumerate(sites):
            counts[si][s.current_state] += 1
    return counts


# =========================================================
# Single-site proposal distribution (the detailed-balance guard)
# =========================================================

@pytest.mark.stochastic
@pytest.mark.parametrize("residue_name", AMINO_ACIDS)
def test_single_site_proposal_is_degeneracy_free(residue_name, ff):
    """
    Zero energy/work: SingleSiteMove samples every amino acid degeneracy-free -- each
    macrostate 0.5, uniform within (AS4/GL4 0.5/0.125x4; CYS/LYS/TYR 0.5/0.5; HIP 0.5
    protonated / 0.25 per neutral tautomer). Uniform macro weighting produces this;
    weighting by microstate count would give the degeneracy-leaked distribution.
    """
    site = _site_from_forcefield(residue_name, ff)
    states = site.protonation_states
    expected = _degeneracy_free_target(states)

    n_trials = 100_000
    counts = _run_single_site_chain(site, n_trials)

    for k in range(len(states)):
        frac = counts[k] / n_trials
        assert frac == pytest.approx(expected[k], abs=0.02), (
            f"{residue_name} state {k} (pc={states[k].proton_count}): "
            f"observed {frac:.3f} vs expected {expected[k]:.3f}"
        )


@pytest.mark.stochastic
@pytest.mark.parametrize("residue_name", TAUTOMER_RESIDUES)
def test_single_site_move_mixes_tautomers_when_other_macrostates_locked(residue_name, ff):
    """
    Ergodicity guard. With every macrostate except the tautomer-bearing one made
    energetically inaccessible (extreme pH), SingleSiteMove must still mix that
    macrostate's tautomers evenly -- it proposes same-macrostate moves directly.
    """
    site = _site_from_forcefield(residue_name, ff)
    states = site.protonation_states

    macro_sizes = Counter(s.proton_count for s in states)
    tautomer_pc = max(macro_sizes, key=lambda pc: macro_sizes[pc])
    tautomers = [k for k, s in enumerate(states) if s.proton_count == tautomer_pc]
    others = [k for k, s in enumerate(states) if s.proton_count != tautomer_pc]
    assert len(tautomers) >= 2

    energies = [0.0 if states[k].proton_count == tautomer_pc else 50.0 for k in range(len(states))]
    site.current_state = tautomers[0]
    n_trials = 40_000
    counts = _run_single_site_chain(site, n_trials, energies=energies)

    for k in others:
        assert counts[k] / n_trials < 0.01
    for k in tautomers:
        assert counts[k] / n_trials == pytest.approx(1.0 / len(tautomers), abs=0.03)


# =========================================================
# Scheduler sweep
# =========================================================

def _three_sites(ff, names=("AS4", "CYS", "HIP")):
    return [_site_from_forcefield(name, ff, residue_index=i) for i, name in enumerate(names)]


def test_scheduler_covers_every_site_exactly_once(ff):
    proposals = Scheduler.propose_sweep(TitrationData(_three_sites(ff)))
    covered = sorted(p.sites[0] for p in proposals)
    assert covered == [0, 1, 2]                        # every site once, no overlap
    assert all(len(p.sites) == 1 for p in proposals)   # v1: all singletons


def test_scheduler_empty_system():
    assert Scheduler.propose_sweep(TitrationData([])) == []


@pytest.mark.stochastic
def test_scheduler_reaches_all_titration_orders_uniformly(ff):
    """
    For 3 sites the Scheduler must reach all 3! = 6 residue-titration orders, each with
    probability 1/6 -- every ordering is possible, and none is favoured.
    """
    data = TitrationData(_three_sites(ff))
    perms = set(itertools.permutations(range(3)))
    n_sweeps = 60_000
    counts = Counter(
        tuple(p.sites[0] for p in Scheduler.propose_sweep(data)) for _ in range(n_sweeps)
    )
    assert set(counts) == perms  # every one of the 6 orderings appears
    for perm in perms:
        assert counts[perm] / n_sweeps == pytest.approx(1.0 / 6, abs=0.02)


@pytest.mark.stochastic
def test_scheduler_places_each_site_in_each_position_uniformly(ff):
    """
    Ordering unbiasedness at larger N without enumerating N! permutations: over many
    sweeps each site lands in each position of the titration order with probability 1/N.
    """
    names = ["AS4", "GL4", "CYS", "LYS", "TYR"]
    sites = [_site_from_forcefield(name, ff, residue_index=i) for i, name in enumerate(names)]
    data = TitrationData(sites)
    n = len(sites)

    position_counts = [[0] * n for _ in range(n)]  # position_counts[site_index][position]
    n_sweeps = 30_000
    for _ in range(n_sweeps):
        order = [p.sites[0] for p in Scheduler.propose_sweep(data)]
        for position, site_index in enumerate(order):
            position_counts[site_index][position] += 1

    for site_index in range(n):
        for position in range(n):
            assert position_counts[site_index][position] / n_sweeps == pytest.approx(1.0 / n, abs=0.02)


@pytest.mark.stochastic
def test_sweep_gives_correct_per_site_marginals(ff):
    """
    A full-sweep chain over a diverse multi-residue system must reproduce each site's
    single-site degeneracy-free marginal (the sites are independent in v1).
    """
    sites = _three_sites(ff, names=("AS4", "CYS", "HIP"))
    n_stages = 40_000
    counts = _run_sweep_chain(sites, n_stages)

    for si, site in enumerate(sites):
        expected = _degeneracy_free_target(site.protonation_states)
        for k in range(len(site.protonation_states)):
            frac = counts[si][k] / n_stages
            assert frac == pytest.approx(expected[k], abs=0.02), (
                f"site {si} ({site.residue_name}) state {k}: {frac:.3f} vs {expected[k]:.3f}"
            )


# =========================================================
# Proposal / SingleSiteMove contracts
# =========================================================

def _two_state_site():
    return TitrationSite(
        residue_index=0,
        residue_name="LYS",
        protonation_states=[ProtonationState(proton_count=0), ProtonationState(proton_count=1)],
        current_state=0,
    )


def test_single_site_move_returns_valid_proposal():
    p = SingleSiteMove.propose(TitrationData([_two_state_site()]), 0)
    assert isinstance(p, Proposal)
    assert p.sites == [0]
    assert p.old_states == [0]
    assert p.new_states[0] in (0, 1)
    assert p.log_q_fwd == 0.0 and p.log_q_rev == 0.0


def test_proposal_log_q_defaults_to_zero():
    p = Proposal(sites=[0], old_states=[1], new_states=[2])
    assert p.log_q_fwd == 0.0 and p.log_q_rev == 0.0


def test_proposal_is_null_single_and_multi_site():
    assert Proposal(sites=[0], old_states=[2], new_states=[2]).is_null            # one site, stays
    assert not Proposal(sites=[0], old_states=[2], new_states=[3]).is_null        # one site, moves
    assert Proposal(sites=[0, 1], old_states=[3, 2], new_states=[3, 2]).is_null   # all sites stay
    assert not Proposal(sites=[0, 1], old_states=[3, 2], new_states=[3, 5]).is_null  # one site moves


def test_proposal_value_equality():
    assert Proposal(sites=[0], old_states=[0], new_states=[1]) == \
        Proposal(sites=[0], old_states=[0], new_states=[1])
    assert Proposal(sites=[0], old_states=[0], new_states=[1]) != \
        Proposal(sites=[0], old_states=[0], new_states=[2])


def test_single_site_move_explores_both_the_other_macrostate_and_a_stay():
    data = TitrationData([_two_state_site()])
    seen = {SingleSiteMove.propose(data, 0).new_states[0] for _ in range(200)}
    assert seen == {0, 1}


def test_single_site_move_proposes_within_a_single_macrostate():
    site = TitrationSite(
        residue_index=0, residue_name="X",
        protonation_states=[ProtonationState(proton_count=1), ProtonationState(proton_count=1)],
        current_state=0,
    )
    data = TitrationData([site])
    seen = {SingleSiteMove.propose(data, 0).new_states[0] for _ in range(200)}
    assert seen == {0, 1}

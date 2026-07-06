"""
Unit tests for OpenCpH.moves -- the Monte Carlo *proposal* layer.

Scope, by design (see the CpHMD test layering): these tests validate only the
proposal distribution and the ``log_q`` bookkeeping. The physical switching work is
covered by the ncmc tests; the full accept/reject cycle (proposal + NCMC + pH bias)
by the titration tests.

SingleSiteMove chooses a macrostate UNIFORMLY (including the current one) then a
microstate within it uniformly. Two properties this file locks:

1. Degeneracy-free distribution. With zero energies/work the sampled distribution is
   shaped entirely by the proposal: every macrostate is equiprobable (1/K) and the
   microstates within a macrostate are uniform, so each state's target probability is
   (1/K) / (microstates in its macrostate). This is checked stochastically for every
   titratable amino acid (uniform macro weighting -- weighting by microstate count
   would collapse to uniform-over-microstates and leak the degeneracy into the
   macrostate populations). Marked ``stochastic``: unseeded, so it draws a fresh
   random stream each run and is exercised across seeds by the stochastic-stress CI.

2. Ergodicity. Because the current macrostate is allowed, tautomers are proposed
   directly, so they keep mixing even when every other macrostate is energetically
   inaccessible (extreme pH). A between-macrostate-only move would freeze.

A self-proposal (new == old) is a NULL move -- a stay that must be counted as a step,
never retried; that self-proposal probability is load-bearing for property 1.
"""
import math
import os
import random
from collections import Counter

import pytest

from OpenCpH.cphforcefield import CpHForceField
from OpenCpH.titration_data import TitrationData, TitrationSite, ProtonationState
from OpenCpH.moves import SingleSiteMove

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
XML = os.path.join(_ROOT, "data", "amber10-constph.xml")

# Titratable amino acids in the constant-pH force field (the AMBER-validated set).
# The XML also defines nucleotide residues (DG/DT/G/U/AP/CP/DAP/DCP); the move treats
# them identically, but the protein pipeline only titrates these.
AMINO_ACIDS = ["AS4", "GL4", "CYS", "LYS", "TYR", "HIP"]
# Amino acids with a macrostate that holds more than one microstate (real tautomers):
# AS4/GL4 (4 protonated carboxyl microstates), HIP (2 neutral histidine tautomers).
TAUTOMER_RESIDUES = ["AS4", "GL4", "HIP"]


@pytest.fixture(scope="module")
def ff():
    return CpHForceField(XML)


def _site_from_forcefield(residue_name, forcefield):
    """A single titratable site carrying the real force-field protonation states."""
    return TitrationSite(
        residue_index=0,
        residue_name=residue_name,
        protonation_states=forcefield.getResidueStates(residue_name),
        current_state=0,
    )


def _run_single_site_chain(site, n_trials, energies=None):
    """
    Proposal-only Markov chain driven solely by SingleSiteMove.

    Applies the same Metropolis-Hastings acceptance as ``titration._acceptMove`` but
    with zero NCMC work: ``log_accept = -(E_new - E_old) + (log_q_rev - log_q_fwd)``.
    ``energies`` is an optional per-state-index intrinsic energy in units of RT (None
    means all zero). A null proposal (new == old) flows through as an accepted no-op,
    i.e. a stay. Returns per-state visit counts.
    """
    data = TitrationData([site])
    counts: Counter = Counter()
    for _ in range(n_trials):
        proposal = SingleSiteMove.propose(data)
        if proposal is not None:
            old = proposal["old_states"][0]
            new = proposal["new_states"][0]
            de = 0.0 if energies is None else (energies[new] - energies[old])
            log_accept = -de + (proposal["log_q_rev"] - proposal["log_q_fwd"])
            if log_accept >= 0.0 or math.log(random.random()) < log_accept:
                site.current_state = new
        counts[site.current_state] += 1
    return counts


def _degeneracy_free_target(states):
    """Per-state-index target: each macrostate 1/K, uniform within (zero energy)."""
    macro_sizes = Counter(s.proton_count for s in states)
    n_macros = len(macro_sizes)
    return {k: (1.0 / n_macros) / macro_sizes[states[k].proton_count] for k in range(len(states))}


# =========================================================
# Proposal-distribution benchmark (the detailed-balance guard)
# =========================================================

@pytest.mark.stochastic
@pytest.mark.parametrize("residue_name", AMINO_ACIDS)
def test_single_site_proposal_is_degeneracy_free(residue_name, ff):
    """
    Zero energy/work: SingleSiteMove samples every titratable amino acid
    degeneracy-free -- each macrostate 0.5, uniform within (e.g. AS4/GL4:
    0.5 / 0.125x4; CYS/LYS/TYR: 0.5 / 0.5; HIP: 0.5 protonated / 0.25 per neutral
    tautomer). Uniform macro weighting produces this; weighting by microstate count
    would give the degeneracy-leaked distribution instead. Unseeded on purpose.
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
    energetically inaccessible (mimicking an extreme pH), SingleSiteMove must still
    mix that macrostate's tautomers evenly -- it proposes same-macrostate moves
    directly. A between-macrostate-only move would freeze on the starting tautomer.
    """
    site = _site_from_forcefield(residue_name, ff)
    states = site.protonation_states

    macro_sizes = Counter(s.proton_count for s in states)
    tautomer_pc = max(macro_sizes, key=lambda pc: macro_sizes[pc])  # macro with most microstates
    tautomers = [k for k, s in enumerate(states) if s.proton_count == tautomer_pc]
    others = [k for k, s in enumerate(states) if s.proton_count != tautomer_pc]
    assert len(tautomers) >= 2  # sanity: this residue really has tautomers to mix

    # Big penalty (RT units) on every other macrostate -> effectively locked out.
    energies = [0.0 if states[k].proton_count == tautomer_pc else 50.0 for k in range(len(states))]

    site.current_state = tautomers[0]  # start in one tautomer
    n_trials = 40_000
    counts = _run_single_site_chain(site, n_trials, energies=energies)

    for k in others:
        assert counts[k] / n_trials < 0.01  # locked-out macrostates essentially never visited
    for k in tautomers:
        assert counts[k] / n_trials == pytest.approx(1.0 / len(tautomers), abs=0.03)


# =========================================================
# SingleSiteMove proposal contracts
# =========================================================

def _two_state_site():
    return TitrationSite(
        residue_index=0,
        residue_name="LYS",
        protonation_states=[ProtonationState(proton_count=0), ProtonationState(proton_count=1)],
        current_state=0,
    )


def test_single_site_move_returns_valid_proposal():
    data = TitrationData([_two_state_site()])
    proposal = SingleSiteMove.propose(data)

    assert proposal is not None
    assert proposal["sites"] == [0]
    assert proposal["old_states"] == [0]
    assert proposal["new_states"][0] in (0, 1)
    assert proposal["log_q_fwd"] == 0.0 and proposal["log_q_rev"] == 0.0


def test_single_site_move_explores_both_the_other_macrostate_and_a_stay():
    # Over many draws from state 0 it proposes the other macrostate (1) and also
    # stays (0, a null) -- the two macrostates are chosen with equal probability.
    data = TitrationData([_two_state_site()])
    seen = {SingleSiteMove.propose(data)["new_states"][0] for _ in range(200)}
    assert seen == {0, 1}


def test_single_site_move_proposes_within_a_single_macrostate():
    # A single-macrostate site with two tautomers: the move proposes within it
    # (the other tautomer, or a stay) and never returns None. This within-macro
    # proposal is exactly the ergodicity it adds over a between-macrostate-only move.
    site = TitrationSite(
        residue_index=0,
        residue_name="X",
        protonation_states=[ProtonationState(proton_count=1), ProtonationState(proton_count=1)],
        current_state=0,
    )
    data = TitrationData([site])
    seen = {SingleSiteMove.propose(data)["new_states"][0] for _ in range(200)}
    assert seen == {0, 1}
    assert SingleSiteMove.propose(data) is not None


def test_single_site_move_none_on_empty_system():
    assert SingleSiteMove.propose(TitrationData([])) is None

"""
Unit tests for protonica.moves -- the Monte Carlo proposal layer.

Scope: proposal distribution + log_q + the MoveSet sweep and its configuration, plus
transition-matrix detailed-balance checks (each move, the move selection, and their
combination are reversible w.r.t. the degeneracy-free target for arbitrary energies). The
physical switching work is covered by the ncmc tests; the full accept/reject cycle through
the real pKa/pH/work acceptance by the titration tests (Week 29).

Moves:
* SingleSiteMove -- change one given site's protonation (uniform macrostate incl. the
  current one, then uniform microstate). Degeneracy-free, ergodic, log_q = 0.
* PairTransferMove -- move a proton between two given sites (donor direction randomized),
  conserving total protons. The asymmetric-proposal-left-uncorrected divides out the
  microstate degeneracy so the two exchanged configurations are equiprobable. log_q = 0
  only where every proton count hosts ONE macrostate (every shipped residue but
  histidine, whose pc=1 holds the distinct HID / HIE tautomers, so a transfer touching it
  reports the ln 2 macrostate-selection asymmetry instead).

The MoveSet generates each stage's proposals: it partitions the sites (single-site,
plus neighbor pair-transfers at a configurable probability) and dispatches singletons to
SingleSiteMove and pairs to PairTransferMove, covering every site exactly once.
"""
import itertools
import math
import os
import random
from collections import Counter

import numpy as np
import pytest

from protonica.cphforcefield import CpHForceField
from protonica.titration_data import (
    TitrationData,
    TitrationSite,
    ProtonationState,
    Atom,
    NonBondedParams,
)
from protonica.moves import (
    SingleSiteMove,
    PairTransferMove,
    MoveSet,
    Proposal,
    _macrostate_groups,
    _macrostates_by_proton_count,
)
from protonica.titration import assignMacrostates

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
XML = os.path.join(_ROOT, "protonica", "data", "amber10-constph.xml")

AMINO_ACIDS = ["AS4", "GL4", "CYS", "LYS", "TYR", "HIP"]
TAUTOMER_RESIDUES = ["AS4", "GL4", "HIP"]


@pytest.fixture(scope="module")
def ff():
    return CpHForceField(XML)


def _site_from_forcefield(residueName, forcefield, residueIndex=0):
    return TitrationSite(
        residueIndex=residueIndex,
        residueName=residueName,
        protonationStates=forcefield.getResidueStates(residueName),
        currentState=0,
    )


def _degeneracy_free_target(states):
    """Per-state-index target: each macrostate 1/K, uniform within (zero energy)."""
    macro_sizes = Counter(s.protonCount for s in states)
    n_macros = len(macro_sizes)
    return {k: (1.0 / n_macros) / macro_sizes[states[k].protonCount] for k in range(len(states))}


def _macro_extremes(site):
    """Return (high_state_index, low_state_index, high_pc, low_pc) for a site."""
    pcs = [s.protonCount for s in site.protonationStates]
    hi, lo = max(pcs), min(pcs)
    return pcs.index(hi), pcs.index(lo), hi, lo


def _run_single_site_chain(site, n_trials, energies=None):
    """Single-site proposal-only chain (MH acceptance, zero NCMC work); per-state counts."""
    data = TitrationData([site])
    counts: Counter = Counter()
    for _ in range(n_trials):
        p = SingleSiteMove.propose(data, 0)
        old, new = p.oldStates[0], p.newStates[0]
        de = 0.0 if energies is None else (energies[new] - energies[old])
        log_accept = -de + (p.logQRev - p.logQFwd)
        if log_accept >= 0.0 or math.log(random.random()) < log_accept:
            site.currentState = new
        counts[site.currentState] += 1
    return counts


def _run_sweep_chain(sites, n_stages):
    """Proposal-only chain over full single-site MoveSet sweeps; per-site counts."""
    data = TitrationData(sites)
    moveSet = MoveSet(pairProbability=0.0)
    counts = [Counter() for _ in sites]
    for _ in range(n_stages):
        for p in moveSet.proposeSweep(data):
            si, new = p.sites[0], p.newStates[0]
            log_accept = p.logQRev - p.logQFwd
            if log_accept >= 0.0 or math.log(random.random()) < log_accept:
                sites[si].currentState = new
        for si, s in enumerate(sites):
            counts[si][s.currentState] += 1
    return counts


def _three_sites(ff, names=("AS4", "CYS", "HIP")):
    return [_site_from_forcefield(name, ff, residueIndex=i) for i, name in enumerate(names)]


# =========================================================
# SingleSiteMove -- distribution & ergodicity
#
# The degeneracy-free proposal distribution is now checked exactly (all energies) by the
# transition-matrix detailed-balance tests at the bottom of this file; what remains here
# is the ergodicity guard, which those matrix tests do not capture.
# =========================================================

@pytest.mark.stochastic
@pytest.mark.parametrize("residueName", TAUTOMER_RESIDUES)
def test_single_site_move_mixes_tautomers_when_other_macrostates_locked(residueName, ff):
    """With every other macrostate locked out, the tautomers still mix evenly."""
    site = _site_from_forcefield(residueName, ff)
    states = site.protonationStates

    macro_sizes = Counter(s.protonCount for s in states)
    tautomer_pc = max(macro_sizes, key=lambda pc: macro_sizes[pc])
    tautomers = [k for k, s in enumerate(states) if s.protonCount == tautomer_pc]
    others = [k for k, s in enumerate(states) if s.protonCount != tautomer_pc]
    assert len(tautomers) >= 2

    energies = [0.0 if states[k].protonCount == tautomer_pc else 50.0 for k in range(len(states))]
    site.currentState = tautomers[0]
    n_trials = 40_000
    counts = _run_single_site_chain(site, n_trials, energies=energies)

    for k in others:
        assert counts[k] / n_trials < 0.01
    for k in tautomers:
        assert counts[k] / n_trials == pytest.approx(1.0 / len(tautomers), abs=0.03)


# =========================================================
# PairTransferMove
# =========================================================

def _transfer_pair(ff, res_i, res_j):
    """Two sites set up for transfer: site 0 donor-ready (high macro), site 1 acceptor-ready (low)."""
    site_i = _site_from_forcefield(res_i, ff, residueIndex=0)
    site_j = _site_from_forcefield(res_j, ff, residueIndex=1)
    hi_i, _, _, _ = _macro_extremes(site_i)
    _, lo_j, _, _ = _macro_extremes(site_j)
    site_i.currentState = hi_i
    site_j.currentState = lo_j
    return site_i, site_j


def test_pair_transfer_conserves_total_protons(ff):
    site_i, site_j = _transfer_pair(ff, "AS4", "CYS")
    data = TitrationData([site_i, site_j])
    reals = 0
    for _ in range(500):
        p = PairTransferMove.propose(data, (0, 1))
        if p.isNull:
            continue
        reals += 1
        old_total = sum(data.titrationSites[s].protonationStates[o].protonCount
                        for s, o in zip(p.sites, p.oldStates))
        new_total = sum(data.titrationSites[s].protonationStates[n].protonCount
                        for s, n in zip(p.sites, p.newStates))
        assert new_total == old_total  # donor -1, acceptor +1 -> conserved
    assert reals > 0  # sanity: at least one real transfer occurred


def test_pair_transfer_null_when_no_proton_to_move(ff):
    # Both sites in their low (deprotonated) macrostate: nothing to transfer either way.
    site_i = _site_from_forcefield("AS4", ff, 0)
    site_j = _site_from_forcefield("CYS", ff, 1)
    _, lo_i, _, _ = _macro_extremes(site_i)
    _, lo_j, _, _ = _macro_extremes(site_j)
    site_i.currentState, site_j.currentState = lo_i, lo_j
    data = TitrationData([site_i, site_j])
    assert all(PairTransferMove.propose(data, (0, 1)).isNull for _ in range(50))


def test_pair_transfer_null_when_acceptor_cannot_gain_a_proton():
    # Both sites already at their max proton count (pc=1, no pc=2 state): whoever is picked to
    # receive cannot gain a proton, so the move nulls regardless of the randomized direction.
    def _maxed(idx):
        return TitrationSite(residueIndex=idx, residueName="X", currentState=1,
                             protonationStates=[ProtonationState(protonCount=0),
                                                 ProtonationState(protonCount=1)])
    data = TitrationData([_maxed(0), _maxed(1)])
    assert all(PairTransferMove.propose(data, (0, 1)).isNull for _ in range(50))


def test_single_site_move_on_single_state_site_is_always_null():
    # One state -> one macrostate, one microstate -> the only proposable state is the current
    # one, i.e. a permanent null. (Guards the single-titratable-state boundary.)
    site = TitrationSite(residueIndex=0, residueName="X", currentState=0,
                         protonationStates=[ProtonationState(protonCount=1)])
    data = TitrationData([site])
    assert all(SingleSiteMove.propose(data, 0).isNull for _ in range(50))


def test_moves_report_zero_log_q(ff):
    # Both moves keep log_q = 0: the microstate degeneracy is divided out by the PROPOSAL
    # structure (uniform-macro / uniform-within-target), NOT by a proposal-density correction.
    # Reporting the true density ratio (the nearly-shipped +ln(g) formula) would leak the
    # degeneracy into the sampled populations -- so this pins the design against re-adding it.
    # Scope: residues whose every proton count hosts ONE macrostate, which is what makes the
    # transfer's macrostate-selection term vanish here. Histidine is the exception, covered by
    # test_pair_transfer_reports_macrostate_selection_log_q_for_histidine.
    single = TitrationData([_site_from_forcefield("HIP", ff)])
    for _ in range(50):
        p = SingleSiteMove.propose(single, 0)
        assert p.logQFwd == 0.0 and p.logQRev == 0.0

    site_i, site_j = _transfer_pair(ff, "AS4", "CYS")
    pair = TitrationData([site_i, site_j])
    for _ in range(50):
        p = PairTransferMove.propose(pair, (0, 1))
        assert p.logQFwd == 0.0 and p.logQRev == 0.0


@pytest.mark.stochastic
def test_reference_convention_gives_half_protonation_at_pka(ff):
    """END-TO-END contract between the calibration combination and the move base.

    Synthetic per-microstate dG_ref_i with a real syn/anti split -> the shipped
    boltzmannCombineReferenceEnergies -> the SingleSiteMove kernel with the semi-grand
    acceptance (perfect-switch work + the reference bias, pH = pKa) -> the protonated
    MACROSTATE must sit at 50/50, and the microstates within it at their own Boltzmann ratio.

    This is the interface the kT ln 4 carboxylate bias slipped through in 2026-09: the
    degeneracy-dividing kernel and the (then entropy-including) combination were each
    self-consistent in isolation, and only a test that runs them TOGETHER can see their
    conventions disagree. If either side's degeneracy bookkeeping changes, this fails.
    """
    from protonica.calibration import boltzmannCombineReferenceEnergies

    kt = 8.31446261815324e-3 * 298.15
    site = _site_from_forcefield("AS4", ff)
    dgi = [-2.0, -10.0, -2.0, -10.0]                 # syn/syn/anti/anti-style split, kJ/mol
    R, _std, _w = boltzmannCombineReferenceEnergies(dgi, [0.0] * 4, temperature=298.15)
    G = [0.0] + [-d for d in dgi]                    # G_deprot = 0; dG_i = G_deprot - G_i

    data = TitrationData([site])
    counts = Counter()
    for _ in range(400_000):
        p = SingleSiteMove.propose(data, 0)
        old, new = p.oldStates[0], p.newStates[0]
        nu = (1 if new != 0 else 0) - (1 if old != 0 else 0)
        work = G[new] - G[old]                       # perfect-switch NCMC work
        la = -(work + nu * R) / kt + (p.logQRev - p.logQFwd)
        if la >= 0.0 or math.log(random.random()) < la:
            site.currentState = new
        counts[site.currentState] += 1

    n = sum(counts.values())
    protonated = sum(counts[k] for k in (1, 2, 3, 4)) / n
    assert protonated == pytest.approx(0.5, abs=0.015)
    # Within the macrostate the syn/anti split must survive untouched: Boltzmann in dG_i.
    ratio = (counts[2] + counts[4]) / max(1, counts[1] + counts[3])
    assert ratio == pytest.approx(math.exp((dgi[1] - dgi[0]) / kt), rel=0.25)


@pytest.mark.stochastic
def test_pair_transfer_direction_is_randomized(ff):
    # From a total-1 state only the protonated site can donate, so exactly half the
    # (1/2-randomized) direction picks land on the non-donor -> a null.
    site_i, site_j = _transfer_pair(ff, "AS4", "CYS")
    data = TitrationData([site_i, site_j])
    n = 20_000
    nulls = sum(PairTransferMove.propose(data, (0, 1)).isNull for _ in range(n))
    assert nulls / n == pytest.approx(0.5, abs=0.03)


@pytest.mark.stochastic
def test_transfer_preserves_single_site_marginals(ff):
    """
    SMOKE that adding PairTransferMove to a single-site sweep does not distort the per-site
    marginals at the PROPOSAL level (proposals applied UNCONDITIONALLY, no acceptance step / no
    log_q). The EXACT degeneracy-free marginals and the log_q teeth are proven by the
    transition-matrix DB tests and test_titration.py::test_acceptMove_uses_log_q_terms; this is a
    short, generous-tolerance sanity check of the real propose/apply plumbing.
    """
    sites = [_site_from_forcefield("AS4", ff, 0), _site_from_forcefield("CYS", ff, 1)]
    data = TitrationData(sites)
    counts = [Counter() for _ in sites]
    n_stages = 5_000
    for _ in range(n_stages):
        if random.random() < 0.5:
            p = PairTransferMove.propose(data, (0, 1))
            if not p.isNull:
                for s, ns in zip(p.sites, p.newStates):
                    sites[s].currentState = ns
        else:
            for i in range(len(sites)):
                sites[i].currentState = SingleSiteMove.propose(data, i).newStates[0]
        for i, s in enumerate(sites):
            counts[i][s.currentState] += 1

    for i, site in enumerate(sites):
        expected = _degeneracy_free_target(site.protonationStates)
        for k in range(len(site.protonationStates)):
            assert counts[i][k] / n_stages == pytest.approx(expected[k], abs=0.04), (
                f"site {i} ({site.residueName}) state {k}"
            )


# =========================================================
# MoveSet sweep + configuration
# =========================================================

def test_move_set_single_site_base_covers_every_site_exactly_once(ff):
    proposals = MoveSet(pairProbability=0.0).proposeSweep(TitrationData(_three_sites(ff)))
    covered = sorted(p.sites[0] for p in proposals)
    assert covered == [0, 1, 2]                        # every site once, no overlap
    assert all(len(p.sites) == 1 for p in proposals)   # single-site base: all singletons


def test_move_set_empty_system():
    assert MoveSet(pairProbability=0.0).proposeSweep(TitrationData([])) == []


@pytest.mark.stochastic
def test_move_set_reaches_all_titration_orders_uniformly(ff):
    """For 3 sites all 3! = 6 titration orders appear, each with probability 1/6; the same sweeps
    also pin the per-position marginal (each site in each position with prob 1/N), subsuming the
    former separate larger-N marginal test -- both only exercise the move set's shuffle."""
    moveSet = MoveSet(pairProbability=0.0)
    data = TitrationData(_three_sites(ff))
    perms = set(itertools.permutations(range(3)))
    n_sweeps = 60_000
    counts = Counter(
        tuple(p.sites[0] for p in moveSet.proposeSweep(data)) for _ in range(n_sweeps)
    )
    assert set(counts) == perms
    for perm in perms:
        assert counts[perm] / n_sweeps == pytest.approx(1.0 / 6, abs=0.02)
    # Per-position marginal, derived from the same sweeps: each site lands in each position 1/N.
    n = 3
    for site in range(n):
        for position in range(n):
            hits = sum(c for perm, c in counts.items() if perm[position] == site)
            assert hits / n_sweeps == pytest.approx(1.0 / n, abs=0.02)


@pytest.mark.stochastic
def test_sweep_gives_correct_per_site_marginals(ff):
    """SMOKE that a full-sweep chain over a diverse system reproduces each site's single-site
    marginal. The EXACT marginals are proven by the transition-matrix detailed-balance tests; this
    is a light end-to-end sanity check of the real propose/apply plumbing, so it runs a short chain
    at a generous tolerance rather than a heavy high-precision sample."""
    sites = _three_sites(ff, names=("AS4", "CYS", "HIP"))
    n_stages = 5_000
    counts = _run_sweep_chain(sites, n_stages)

    for si, site in enumerate(sites):
        expected = _degeneracy_free_target(site.protonationStates)
        assert set(counts[si]) == set(range(len(site.protonationStates)))   # every state visited
        for k in range(len(site.protonationStates)):
            frac = counts[si][k] / n_stages
            assert frac == pytest.approx(expected[k], abs=0.04), (
                f"site {si} ({site.residueName}) state {k}: {frac:.3f} vs {expected[k]:.3f}"
            )


# =========================================================
# MoveSet -- two-move base: distance-based neighbor pairing
# =========================================================

def _groups_of(proposals):
    """The site-groups a sweep produced, as sorted tuples (singletons and pairs)."""
    return sorted(tuple(sorted(p.sites)) for p in proposals)


def test_move_set_default_moves_single_sites():
    # What the default engine, which holds nothing fixed, can go with. It asks for no positions.
    moveSet = MoveSet()
    assert moveSet.pairProbability == 0.0 and moveSet.cutoff == pytest.approx(0.2)
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1)])
    pos = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])  # neighbors, 1 Angstrom apart
    for positions in (pos, None):
        assert all(_groups_of(moveSet.proposeSweep(data, positions=positions)) == [(0,), (1,)] for _ in range(20))


@pytest.mark.stochastic
def test_a_move_set_with_a_pair_probability_is_the_two_move_base():
    # It pairs neighbors some of the time and leaves them single the rest (0 < p < 1), i.e. neither
    # single-only nor always-pair.
    moveSet = MoveSet(pairProbability=0.25)
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1)])
    pos = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])  # neighbors, 1 Angstrom apart
    grouped = [_groups_of(moveSet.proposeSweep(data, positions=pos)) for _ in range(400)]
    assert [(0, 1)] in grouped                          # sometimes pairs -> two-move base active
    assert [(0,), (1,)] in grouped                      # sometimes single -> not always-pair


def test_move_set_validates_params():
    with pytest.raises(ValueError):
        MoveSet(pairProbability=1.5)
    with pytest.raises(ValueError):
        MoveSet(pairProbability=-0.1)
    with pytest.raises(ValueError):
        MoveSet(cutoff=-0.1)


def test_move_set_requires_positions_when_pairing():
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1)])
    with pytest.raises(ValueError, match="positions"):
        MoveSet(pairProbability=1.0).proposeSweep(data)   # no positions supplied


def _proton_site(residueIndex, h_indices, name_prefix="H"):
    """
    Minimal titratable site whose titrating protons sit at the given topology indices.

    Two states (deprotonated / protonated); each listed hydrogen toggles its charge
    0 <-> +0.4, so ``getTitratableHydrogens`` flags exactly those atoms. Passing several
    indices models a residue with more than one titrating proton (for the min-distance
    neighbor rule). No force field needed -- the pairing only reads names/indices/positions.
    """
    if isinstance(h_indices, int):
        h_indices = [h_indices]
    deprot = ProtonationState(
        atoms=[Atom(f"{name_prefix}{k}", idx, NonBondedParams(0.0, 1.0, 0.0))
               for k, idx in enumerate(h_indices)],
        protonCount=0,
    )
    prot = ProtonationState(
        atoms=[Atom(f"{name_prefix}{k}", idx, NonBondedParams(0.4, 1.0, 0.0))
               for k, idx in enumerate(h_indices)],
        protonCount=1,
    )
    return TitrationSite(residueIndex=residueIndex, residueName="LYS",
                         protonationStates=[deprot, prot], currentState=0)


def test_move_set_pairs_only_close_sites():
    # Sites 0 and 1 sit 1.5 Angstrom apart (neighbors); site 2 is far from both.
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1), _proton_site(2, 2)])
    pos = np.array([[0.0, 0.0, 0.0],
                    [0.15, 0.0, 0.0],   # 0.15 nm from site 0 -> within 0.2 nm cutoff
                    [1.0, 0.0, 0.0]])    # far from both
    moveSet = MoveSet(pairProbability=1.0, cutoff=0.2)
    for _ in range(50):
        groups = _groups_of(moveSet.proposeSweep(data, positions=pos))
        assert groups == [(0, 1), (2,)]   # only the close pair forms; far site stays single


def test_move_set_respects_cutoff():
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1)])
    moveSet = MoveSet(pairProbability=1.0, cutoff=0.2)
    far = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])   # 2.5 Angstrom -> beyond cutoff
    assert all(_groups_of(moveSet.proposeSweep(data, positions=far)) == [(0,), (1,)]
               for _ in range(50))
    near = np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]])  # 1.5 Angstrom -> within cutoff
    assert all(_groups_of(moveSet.proposeSweep(data, positions=near)) == [(0, 1)]
               for _ in range(50))


def test_move_set_pairing_cutoff_boundary_is_tight():
    # Pin the neighbor cutoff tightly: a separation a hair INSIDE cutoff pairs, a hair OUTSIDE
    # does not. Avoids the float knife-edge of testing distance == cutoff exactly (where
    # sqrt(0.2**2) <= 0.2 is rounding-dependent); the epsilon here is ~1e11 ULPs clear of that.
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1)])
    moveSet = MoveSet(pairProbability=1.0, cutoff=0.2)
    eps = 1e-6
    inside = np.array([[0.0, 0.0, 0.0], [0.2 - eps, 0.0, 0.0]])
    assert all(_groups_of(moveSet.proposeSweep(data, positions=inside)) == [(0, 1)]
               for _ in range(30))
    outside = np.array([[0.0, 0.0, 0.0], [0.2 + eps, 0.0, 0.0]])
    assert all(_groups_of(moveSet.proposeSweep(data, positions=outside)) == [(0,), (1,)]
               for _ in range(30))


def test_move_set_uses_min_hydrogen_distance():
    # Site 0 has two protons (idx 0, 1); site 1 has one (idx 2). Only site 0's second
    # proton is close to site 1's -- the MINIMUM H-H distance makes them neighbors.
    data = TitrationData([_proton_site(0, [0, 1]), _proton_site(1, 2)])
    moveSet = MoveSet(pairProbability=1.0, cutoff=0.2)
    near = np.array([[0.0, 0.0, 0.0],    # site 0, H0 -- far from site 1
                     [0.90, 0.0, 0.0],   # site 0, H1
                     [0.95, 0.0, 0.0]])   # site 1, H -- 0.05 nm from site 0's H1
    assert all(_groups_of(moveSet.proposeSweep(data, positions=near)) == [(0, 1)]
               for _ in range(30))
    # Move site 1's proton away from BOTH of site 0's -> min distance now exceeds cutoff.
    far = np.array([[0.0, 0.0, 0.0], [0.90, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert all(_groups_of(moveSet.proposeSweep(data, positions=far)) == [(0,), (1,)]
               for _ in range(30))


@pytest.mark.stochastic
def test_move_set_honors_pair_probability():
    """Two neighbors, pairProbability=0.25 -> they co-titrate ~1/4 of the time."""
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1)])
    pos = np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]])   # neighbors
    moveSet = MoveSet(pairProbability=0.25, cutoff=0.2)
    n = 40_000
    paired = sum(_groups_of(moveSet.proposeSweep(data, positions=pos)) == [(0, 1)]
                 for _ in range(n))
    assert paired / n == pytest.approx(0.25, abs=0.02)


@pytest.mark.stochastic
def test_move_set_pairing_always_covers_every_site_once():
    """Random dense geometry: the sweep is always an exact cover of singles and pairs."""
    n_sites = 6
    data = TitrationData([_proton_site(i, i) for i in range(n_sites)])
    moveSet = MoveSet(pairProbability=0.5, cutoff=0.2)
    rng = np.random.default_rng(0)
    for _ in range(200):
        pos = rng.uniform(0.0, 0.3, size=(n_sites, 3))   # many pairs land within cutoff
        proposals = moveSet.proposeSweep(data, positions=pos)
        assert sorted(i for p in proposals for i in p.sites) == list(range(n_sites))
        assert all(len(p.sites) in (1, 2) for p in proposals)


def test_move_set_pairing_is_state_independent():
    """
    DB-critical: the pairing must depend only on geometry, never on the protonation state.
    With the same RNG seed and geometry, the sweep's grouping is identical regardless of
    each site's currentState -- so the pair-formation probability is the same forward and
    reverse and cancels in the acceptance (no graph-formation correction; PairTransfer log_q
    stays 0). This fails the instant the MoveSet's pairing reads currentState.
    """
    pos = np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.16, 0.0, 0.0]])
    moveSet = MoveSet(pairProbability=0.5, cutoff=0.2)

    def grouping_for(states):
        sites = [_proton_site(i, i) for i in range(3)]
        for site, state in zip(sites, states):
            site.currentState = state
        random.seed(20260707)
        return _groups_of(moveSet.proposeSweep(TitrationData(sites), positions=pos))

    baseline = grouping_for((0, 0, 0))
    assert grouping_for((1, 1, 1)) == baseline
    assert grouping_for((1, 0, 1)) == baseline


def test_a_sweep_is_drawn_from_the_generator_it_is_given_and_from_nothing_else():
    # A simulation hands its own generator to the sweep, which is what its seed fixes: the pairing,
    # the order and every proposal come from it, and Python's module-level generator is left alone.
    pos = np.zeros((4, 3))
    pos[:, 0] = [0.0, 0.1, 0.2, 0.3]                          # a chain of neighbors
    sites = [_proton_site(i, i) for i in range(4)]
    sites[0].currentState = sites[2].currentState = 1         # protons to hand over, so transfers are real
    data = TitrationData(sites)
    moveSet = MoveSet(pairProbability=0.5, cutoff=0.15)

    def sweeps(rng):
        return [[(tuple(p.sites), tuple(p.oldStates), tuple(p.newStates))
                 for p in moveSet.proposeSweep(data, positions=pos, rng=rng)] for _ in range(20)]

    random.seed(5)
    untouched = random.getstate()
    first, again, other = sweeps(random.Random(3)), sweeps(random.Random(3)), sweeps(random.Random(4))
    assert first == again and first != other
    assert random.getstate() == untouched
    # Among them are transfers in which a proton does change hands, whose targets are drawn too.
    assert any(len(group) == 2 and old != new for sweep in first for group, old, new in sweep)
    # The moves on their own take it the same way.
    assert (SingleSiteMove.propose(data, 0, random.Random(8)).newStates
            == SingleSiteMove.propose(data, 0, random.Random(8)).newStates)
    assert (PairTransferMove.propose(data, (0, 1), random.Random(8)).newStates
            == PairTransferMove.propose(data, (0, 1), random.Random(8)).newStates)
    assert random.getstate() == untouched
    # Without one, the module-level generator decides, as for anyone calling the moves directly.
    random.seed(5)
    default = sweeps(None)
    random.seed(5)
    assert sweeps(None) == default and random.getstate() != untouched


def test_move_set_dispatches_pair_transfers():
    # Two neighbors + full pairing -> the MoveSet dispatches a 2-site PairTransferMove.
    sites = [_proton_site(0, 0), _proton_site(1, 1)]
    sites[0].currentState = 1   # protonated -> a proton is available to transfer
    data = TitrationData(sites)
    pos = np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]])
    proposals = MoveSet(pairProbability=1.0, cutoff=0.2).proposeSweep(data, positions=pos)
    assert len(proposals) == 1
    assert len(proposals[0].sites) == 2               # a pair -> PairTransferMove
    assert sorted(proposals[0].sites) == [0, 1]       # still covers every site once


# =========================================================
# Proposal / SingleSiteMove contracts
# =========================================================

def _two_state_site():
    return TitrationSite(
        residueIndex=0,
        residueName="LYS",
        protonationStates=[ProtonationState(protonCount=0), ProtonationState(protonCount=1)],
        currentState=0,
    )


def test_single_site_move_returns_structurally_valid_proposal():
    # Over many draws: acts only on the given site, reports old == current, and every proposed
    # new state is a real state index of that site.
    site = _two_state_site()
    data = TitrationData([site])
    for _ in range(50):
        p = SingleSiteMove.propose(data, 0)
        assert isinstance(p, Proposal)
        assert p.sites == [0]
        assert p.oldStates == [site.currentState]
        assert 0 <= p.newStates[0] < site.getNumStates()


def test_proposal_is_null_single_and_multi_site():
    assert Proposal(sites=[0], oldStates=[2], newStates=[2]).isNull
    assert not Proposal(sites=[0], oldStates=[2], newStates=[3]).isNull
    assert Proposal(sites=[0, 1], oldStates=[3, 2], newStates=[3, 2]).isNull
    assert not Proposal(sites=[0, 1], oldStates=[3, 2], newStates=[3, 5]).isNull


def test_single_site_move_explores_both_the_other_macrostate_and_a_stay():
    data = TitrationData([_two_state_site()])
    seen = {SingleSiteMove.propose(data, 0).newStates[0] for _ in range(200)}
    assert seen == {0, 1}


def test_single_site_move_proposes_within_a_single_macrostate():
    site = TitrationSite(
        residueIndex=0, residueName="X",
        protonationStates=[ProtonationState(protonCount=1), ProtonationState(protonCount=1)],
        currentState=0,
    )
    data = TitrationData([site])
    seen = {SingleSiteMove.propose(data, 0).newStates[0] for _ in range(200)}
    assert seen == {0, 1}


# =========================================================
# Detailed balance -- transition-matrix / Kolmogorov checks
#
# The tests above check each move's proposal *distribution*. These check the stronger
# property with the acceptance folded in: the full Metropolis-Hastings kernel (proposal +
# min(1, e^{-dE}) acceptance, using the move's reported log_q = 0) is in DETAILED BALANCE
# with the degeneracy-free target for ARBITRARY macrostate energies -- the exact,
# energy-resolved statement the zero-energy marginal tests only sampled at one point.
#
# Energies here are reduced (units of kT) macrostate free energies; they stand in for the
# g_k + ln(10)*(pH - pKa)*dn channel that titration._acceptMove will supply in Week 29.
# All dummy microstates of a macrostate share its energy (dummies don't interact), so the
# degeneracy-free microstate target is pi(i) ∝ exp(-E_macro(i)) / g_macro(i).
#
# The analytic proposal matrices below encode each move's documented rule; the two
# *_matches_analytic_q bridge tests confirm the real move code reproduces them (fixed
# seed -> deterministic), so the exact 1e-12 DB checks are anchored to the code.
# =========================================================

def _macros(states):
    return [int(s.protonCount) for s in states]


def _micro_energies(states, macro_energy):
    """Per-microstate reduced energy = its macrostate's energy (dummy microstates share it)."""
    return np.array([macro_energy[m] for m in _macros(states)])


def _degeneracy_free_pi(states, macro_energy):
    """Degeneracy-free target over microstates: macro pop ∝ exp(-E_macro), split evenly within."""
    macros = _macros(states)
    g = Counter(macros)
    w = np.array([math.exp(-macro_energy[m]) / g[m] for m in macros])
    return w / w.sum()


def _single_site_q_row(states):
    """SingleSiteMove is an independence sampler: q(i->j) = (1/M)(1/g_{macro(j)}), any i."""
    macros = _macros(states)
    g = Counter(macros)
    n_macros = len(g)
    return np.array([1.0 / (n_macros * g[m]) for m in macros])


def _pair_q_matrix(states_a, states_b):
    """
    Joint PairTransferMove proposal matrix over the 2-site microstate space (flat index
    ia*nb + ib). Each row's deficit from 1 is the null/stay probability (the chosen donor
    direction couldn't transfer); it lands on the diagonal when the kernel is built.
    """
    macros_a, macros_b = _macros(states_a), _macros(states_b)
    g_a, g_b = Counter(macros_a), Counter(macros_b)
    by_macro_a, by_macro_b = {}, {}
    for k, m in enumerate(macros_a):
        by_macro_a.setdefault(m, []).append(k)
    for k, m in enumerate(macros_b):
        by_macro_b.setdefault(m, []).append(k)
    na, nb = len(states_a), len(states_b)
    q = np.zeros((na * nb, na * nb))
    for ia in range(na):
        for ib in range(nb):
            ca, cb = macros_a[ia], macros_b[ib]
            i = ia * nb + ib
            # direction A donates -> B (prob 1/2): a: ca->ca-1, b: cb->cb+1
            if (ca - 1) in by_macro_a and (cb + 1) in by_macro_b:
                for ja in by_macro_a[ca - 1]:
                    for jb in by_macro_b[cb + 1]:
                        q[i, ja * nb + jb] += 0.5 / (g_a[ca - 1] * g_b[cb + 1])
            # direction B donates -> A (prob 1/2): b: cb->cb-1, a: ca->ca+1
            if (cb - 1) in by_macro_b and (ca + 1) in by_macro_a:
                for ja in by_macro_a[ca + 1]:
                    for jb in by_macro_b[cb - 1]:
                        q[i, ja * nb + jb] += 0.5 / (g_a[ca + 1] * g_b[cb - 1])
    return q


def _kernel_from_q(q, energies):
    """
    Metropolis-Hastings kernel from a proposal matrix q (q[i,j] = P(propose j | at i)) with
    log_q = 0 and acceptance A(i->j) = min(1, exp(-(E_j - E_i))). Rejected moves and
    proposal-nulls both fall onto the diagonal.
    """
    n = len(energies)
    t = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if j != i and q[i, j] > 0.0:
                t[i, j] = q[i, j] * min(1.0, math.exp(-(energies[j] - energies[i])))
        t[i, i] = 1.0 - t[i].sum()
    return t


def _assert_stationary(pi, t, tol=1e-12):
    assert np.allclose(pi @ t, pi, atol=tol), "not stationary: pi @ T != pi"


def _assert_reversible(pi, t, tol=1e-12):
    flux = pi[:, None] * t                                   # flux[i,j] = pi_i * T_ij
    assert np.allclose(flux, flux.T, atol=tol), "detailed balance violated: pi_i T_ij != pi_j T_ji"


def _random_macro_energies(macros, rng, scale=5.0):
    return {m: float(rng.uniform(-scale, scale)) for m in macros}


# --- bridge: the real move code reproduces the analytic proposal matrices ---

@pytest.mark.parametrize("residueName", AMINO_ACIDS)
def test_single_site_proposal_matches_analytic_q(residueName, ff):
    """The real SingleSiteMove proposes with the analytic q the DB tests use (fixed seed)."""
    site = _site_from_forcefield(residueName, ff)
    states = site.protonationStates
    n = len(states)
    data = TitrationData([site])
    random.seed(1234)
    counts = Counter()
    n_draws = 60_000
    for _ in range(n_draws):
        counts[SingleSiteMove.propose(data, 0).newStates[0]] += 1
    empirical = np.array([counts[j] / n_draws for j in range(n)])
    assert np.allclose(empirical, _single_site_q_row(states), atol=0.01), residueName


def test_pair_transfer_proposal_matches_analytic_q(ff):
    """The real PairTransferMove reproduces the analytic joint q (incl. null/stay mass)."""
    site_a = _site_from_forcefield("AS4", ff, 0)   # asymmetric 4 vs 1 -- the sharp case
    site_b = _site_from_forcefield("CYS", ff, 1)
    states_a, states_b = site_a.protonationStates, site_b.protonationStates
    na, nb = len(states_a), len(states_b)
    q = _pair_q_matrix(states_a, states_b)
    data = TitrationData([site_a, site_b])
    random.seed(99)
    n_draws = 40_000
    for ia in range(na):
        for ib in range(nb):
            site_a.currentState, site_b.currentState = ia, ib
            counts = Counter()
            for _ in range(n_draws):
                p = PairTransferMove.propose(data, (0, 1))
                ja = p.newStates[p.sites.index(0)]
                jb = p.newStates[p.sites.index(1)]
                counts[ja * nb + jb] += 1
            empirical = np.array([counts[k] / n_draws for k in range(na * nb)])
            analytic = q[ia * nb + ib].copy()
            analytic[ia * nb + ib] += 1.0 - analytic.sum()          # null -> stay on diagonal
            assert np.allclose(empirical, analytic, atol=0.02), f"from ({ia},{ib})"


# --- 1. per-move detailed balance across the whole energy landscape ---

@pytest.mark.parametrize("residueName", AMINO_ACIDS)
def test_single_site_kernel_is_reversible_for_random_energies(residueName, ff):
    """
    The full single-site MH kernel (proposal + min(1, e^{-dE}) acceptance, log_q = 0) is in
    detailed balance AND stationary w.r.t. the degeneracy-free target for arbitrary
    macrostate energies -- the exact statement the zero-energy marginal test only sampled.
    """
    states = _site_from_forcefield(residueName, ff).protonationStates
    macros = sorted(set(_macros(states)))
    q = np.tile(_single_site_q_row(states), (len(states), 1))
    rng = np.random.default_rng(20260707)
    for _ in range(25):
        macro_energy = _random_macro_energies(macros, rng)
        pi = _degeneracy_free_pi(states, macro_energy)
        t = _kernel_from_q(q, _micro_energies(states, macro_energy))
        _assert_stationary(pi, t)
        _assert_reversible(pi, t)


@pytest.mark.parametrize("res_a,res_b", [
    ("AS4", "CYS"),   # asymmetric 4 vs 1 -- the discriminating case
    ("AS4", "AS4"),   # symmetric 4 vs 4
    ("AS4", "HIP"),   # 4 vs {1 (pc2), 2 (pc1)}
    ("HIP", "CYS"),   # 2 vs 1
    ("GL4", "LYS"),   # 4 vs 1
])
def test_pair_transfer_kernel_is_reversible_for_random_energies(res_a, res_b, ff):
    """
    The two-site PairTransferMove kernel is in detailed balance with the (product)
    degeneracy-free target for arbitrary per-site macrostate energies. The microstate
    degeneracy g cancels exactly with log_q = 0 -- the nearly-shipped -ln(g) formula would
    break this for the asymmetric AS4<->CYS pair.
    """
    states_a = _site_from_forcefield(res_a, ff, 0).protonationStates
    states_b = _site_from_forcefield(res_b, ff, 1).protonationStates
    na, nb = len(states_a), len(states_b)
    macros_a, macros_b = _macros(states_a), _macros(states_b)
    q = _pair_q_matrix(states_a, states_b)
    rng = np.random.default_rng(4242)
    for _ in range(25):
        ea = _random_macro_energies(sorted(set(macros_a)), rng)
        eb = _random_macro_energies(sorted(set(macros_b)), rng)
        energies = np.array([ea[macros_a[ia]] + eb[macros_b[ib]]
                             for ia in range(na) for ib in range(nb)])
        pi = np.outer(_degeneracy_free_pi(states_a, ea),
                      _degeneracy_free_pi(states_b, eb)).flatten()
        t = _kernel_from_q(q, energies)
        _assert_stationary(pi, t)
        _assert_reversible(pi, t)


# --- 2. negative control: the kernel is NOT balanced with the wrong (uniform) target ---

def test_kernel_is_not_balanced_with_uniform_microstate_target(ff):
    """
    Teeth for log_q = 0: the same kernel is NOT stationary/reversible for the
    uniform-over-microstates target -- the distribution the nearly-shipped -ln(g) formula
    would sample. So the degeneracy-free result is a real constraint, not a tautology.
    Uses AS4 (macrostate degeneracies 1 and 4); with equal degeneracies the two targets
    coincide and there would be nothing to distinguish.
    """
    states = _site_from_forcefield("AS4", ff).protonationStates
    macros = sorted(set(_macros(states)))
    q = np.tile(_single_site_q_row(states), (len(states), 1))
    rng = np.random.default_rng(7)
    macro_energy = _random_macro_energies(macros, rng, scale=2.0)
    t = _kernel_from_q(q, _micro_energies(states, macro_energy))

    pi_uniform = np.full(len(states), 1.0 / len(states))
    assert not np.allclose(pi_uniform @ t, pi_uniform, atol=1e-6)     # uniform NOT stationary
    flux = pi_uniform[:, None] * t
    assert not np.allclose(flux, flux.T, atol=1e-6)                   # and DB violated

    # ...while the degeneracy-free target IS balanced for the very same kernel.
    _assert_reversible(_degeneracy_free_pi(states, macro_energy), t)


# --- 4. tautomer-resolved: HID != HIE inside a pair transfer (macrostate grouping + log_q) ---

def test_macrostates_by_proton_count_buckets_labeled_tautomers_separately(ff):
    # A transfer builds its candidate sets from here: {protonCount: [macrostate_group, ...]}.
    # Labeled histidine must give pc1 -> TWO macrostates (HID, HIE) against pc2 -> ONE (HIP), and
    # that 2-vs-1 asymmetry is precisely what the log_q below reports. Pinned separately from the
    # arithmetic that consumes it, because an unlabeled site takes the proton-count fallback in
    # _macrostate_groups, lumps HID/HIE, and would zero log_q SILENTLY rather than fail loudly.
    his = _site_from_forcefield("HIP", ff, 0)
    assignMacrostates([his], {"residues": {"HIP": {"HD1": 6.5, "HE2": 7.1}}})
    assert {pc: len(g) for pc, g in _macrostates_by_proton_count(his).items()} == {1: 2, 2: 1}

    # The fallback: an unlabeled site keys on proton count, lumping HID/HIE into one pc1
    # macrostate and zeroing the transfer's log_q SILENTLY rather than failing loudly. A site
    # built after the labeling above is unlabeled only because getResidueStates deep-copies, so
    # this doubles as a guard on that (pinned directly in test_cphforcefield.py).
    unlabeled = _site_from_forcefield("HIP", ff, 0)
    assert {pc: len(g) for pc, g in _macrostates_by_proton_count(unlabeled).items()} == {1: 1, 2: 1}

    # Contrast: a carboxylate's four syn/anti placements are ONE macrostate at pc1, not four, so
    # its counts stay at 1 and a transfer between carboxylates keeps log_q = 0.
    car = _site_from_forcefield("AS4", ff, 1)
    assignMacrostates([car], {"residues": {"AS4": {"default": 3.9}}})
    by_pc = _macrostates_by_proton_count(car)
    assert {pc: len(g) for pc, g in by_pc.items()} == {0: 1, 1: 1}
    assert len(by_pc[1][0]) == 4                             # ...and that one macrostate holds all 4


def test_pair_transfer_reports_macrostate_selection_log_q_for_histidine(ff):
    # With HID and HIE labeled as DISTINCT macrostates (pKa 6.5 vs 7.1), a histidine donor going HIP
    # (pc2) -> pc1 has TWO target macrostates but only ONE source macrostate (HIP), so log_q carries
    # that ln 2 selection asymmetry. (For a single-macrostate-per-proton-count residue it is 0.)
    his = _site_from_forcefield("HIP", ff, 0)
    cys = _site_from_forcefield("CYS", ff, 1)
    assignMacrostates([his, cys], {"residues": {"HIP": {"HD1": 6.5, "HE2": 7.1},
                                                 "CYS": {"default": 8.3}}})
    his.currentState = next(k for k, s in enumerate(his.protonationStates) if s.protonCount == 2)
    cys.currentState = next(k for k, s in enumerate(cys.protonationStates) if s.protonCount == 0)
    data = TitrationData([his, cys])
    random.seed(3)
    transfers = [p for p in (PairTransferMove.propose(data, (0, 1)) for _ in range(300))
                 if not p.isNull]
    assert transfers, "expected some non-null His->CYS transfers"
    for p in transfers:
        # His (donor): 2 target macrostates at pc1 (HID, HIE), 1 source at pc2 (HIP).
        # CYS (acceptor): 1 target at pc1, 1 source at pc0.
        assert p.logQFwd == pytest.approx(-(math.log(2) + math.log(1)))
        assert p.logQRev == pytest.approx(-(math.log(1) + math.log(1)))


@pytest.mark.stochastic
def test_pair_transfer_detailed_balance_for_distinct_histidine_tautomers(ff):
    # The two-site kernel is reversible w.r.t. the degeneracy-free target even when HID != HIE
    # (distinct pKa) AND the partner (AS4) carries a real microstate degeneracy (proto g=4) that must
    # divide out at the same time. Grouping by proton count (lumping HID/HIE) with log_q=0 would fail.
    his = _site_from_forcefield("HIP", ff, 0)
    car = _site_from_forcefield("AS4", ff, 1)
    assignMacrostates([his, car], {"residues": {"HIP": {"HD1": 6.5, "HE2": 7.1},
                                                 "AS4": {"default": 3.9}}})
    na, nb = len(his.protonationStates), len(car.protonationStates)

    def macro(site, k):
        return site.protonationStates[k].macrostate

    rng = np.random.default_rng(20260709)
    all_macros = {macro(his, k) for k in range(na)} | {macro(car, k) for k in range(nb)}
    energy = {m: float(rng.uniform(-4.0, 4.0)) for m in all_macros}   # distinct per macrostate

    def site_pi(site, n):
        macros = [macro(site, k) for k in range(n)]
        g = Counter(macros)
        w = np.array([math.exp(-energy[m]) / g[m] for m in macros])   # degeneracy-free
        return w / w.sum()

    pi = np.outer(site_pi(his, na), site_pi(car, nb)).flatten()
    joint_e = np.array([energy[macro(his, ia)] + energy[macro(car, ib)]
                        for ia in range(na) for ib in range(nb)])

    data = TitrationData([his, car])
    random.seed(11)
    n_draws = 40_000
    q = np.zeros((na * nb, na * nb))
    dlogq = np.zeros((na * nb, na * nb))                              # logQRev - logQFwd per (i,j)
    for ia in range(na):
        for ib in range(nb):
            his.currentState, car.currentState = ia, ib
            i = ia * nb + ib
            for _ in range(n_draws):
                p = PairTransferMove.propose(data, (0, 1))
                j = p.newStates[p.sites.index(0)] * nb + p.newStates[p.sites.index(1)]
                q[i, j] += 1
                dlogq[i, j] = p.logQRev - p.logQFwd              # deterministic for a given (i,j)
            q[i] /= n_draws

    t = np.zeros((na * nb, na * nb))
    for i in range(na * nb):
        for j in range(na * nb):
            if j != i and q[i, j] > 0.0:
                t[i, j] = q[i, j] * min(1.0, math.exp(-(joint_e[j] - joint_e[i]) + dlogq[i, j]))
        t[i, i] = 1.0 - t[i].sum()
    flux = pi[:, None] * t
    assert np.allclose(flux, flux.T, atol=0.01), "detailed balance violated for HID != HIE"


# --- 3. the combination: single + pair moves in one sweep ---

def test_combined_sweep_kernel_is_reversible_and_stationary(ff):
    """
    THE COMBINATION. A stage that pairs (A,B) into a PairTransferMove and runs C as a
    SingleSiteMove. Because the sweep covers each site exactly once, the group kernels act
    on DISJOINT sites, so they commute and the stage kernel is both stationary AND
    reversible w.r.t. the joint degeneracy-free target -- i.e. the single-site and pair
    moves are mutually consistent (they target the same distribution). Random per-site
    energies. (This is why Kolmogorov/DB is a valid check on the sweep: a single-cover
    sweep of disjoint updates is reversible, unlike a systematic multi-touch scan.)
    """
    sa = _site_from_forcefield("AS4", ff, 0).protonationStates
    sb = _site_from_forcefield("CYS", ff, 1).protonationStates
    sc = _site_from_forcefield("HIP", ff, 2).protonationStates
    na, nb, nc = len(sa), len(sb), len(sc)
    ma, mb, mc = _macros(sa), _macros(sb), _macros(sc)
    q_ab = _pair_q_matrix(sa, sb)
    q_c = np.tile(_single_site_q_row(sc), (nc, 1))
    rng = np.random.default_rng(20260708)
    for _ in range(15):
        ea = _random_macro_energies(sorted(set(ma)), rng)
        eb = _random_macro_energies(sorted(set(mb)), rng)
        ec = _random_macro_energies(sorted(set(mc)), rng)
        e_ab = np.array([ea[ma[ia]] + eb[mb[ib]] for ia in range(na) for ib in range(nb)])
        k_ab = _kernel_from_q(q_ab, e_ab)
        k_c = _kernel_from_q(q_c, _micro_energies(sc, ec))
        # embed each group's kernel into the joint (A,B,C) space; disjoint sites -> commute
        t_stage = np.kron(k_ab, np.eye(nc)) @ np.kron(np.eye(na * nb), k_c)
        pi = np.kron(
            np.outer(_degeneracy_free_pi(sa, ea), _degeneracy_free_pi(sb, eb)).flatten(),
            _degeneracy_free_pi(sc, ec),
        )
        _assert_stationary(pi, t_stage)
        _assert_reversible(pi, t_stage)


def test_partition_mixture_kernel_is_reversible(ff):
    """
    Move SELECTION preserves detailed balance. The MoveSet mixes move types by a
    state-independent pair probability: for two neighbors, with prob p a PairTransferMove on
    (A,B), else a SingleSiteMove on each. That state-independent convex mixture of
    individually reversible kernels is itself reversible w.r.t. the joint degeneracy-free
    target -- across p and random energies.
    """
    sa = _site_from_forcefield("AS4", ff, 0).protonationStates
    sb = _site_from_forcefield("GL4", ff, 1).protonationStates
    na, nb = len(sa), len(sb)
    ma, mb = _macros(sa), _macros(sb)
    q_ab = _pair_q_matrix(sa, sb)
    q_a = np.tile(_single_site_q_row(sa), (na, 1))
    q_b = np.tile(_single_site_q_row(sb), (nb, 1))
    rng = np.random.default_rng(1)
    for p in (0.0, 0.25, 0.5, 1.0):
        for _ in range(8):
            ea = _random_macro_energies(sorted(set(ma)), rng)
            eb = _random_macro_energies(sorted(set(mb)), rng)
            e_ab = np.array([ea[ma[ia]] + eb[mb[ib]] for ia in range(na) for ib in range(nb)])
            k_a = _kernel_from_q(q_a, _micro_energies(sa, ea))
            k_b = _kernel_from_q(q_b, _micro_energies(sb, eb))
            k_pair = _kernel_from_q(q_ab, e_ab)
            singles = np.kron(k_a, np.eye(nb)) @ np.kron(np.eye(na), k_b)   # disjoint -> commute
            t_stage = (1.0 - p) * singles + p * k_pair
            pi = np.outer(_degeneracy_free_pi(sa, ea), _degeneracy_free_pi(sb, eb)).flatten()
            _assert_stationary(pi, t_stage)
            _assert_reversible(pi, t_stage)


# =========================================================
# Macrostate identity -- histidine tautomers as SEPARATE macrostates
#
# assignMacrostates() (tested in test_titration.py) labels each microstate with its channel
# signature. A carboxylate's syn/anti microstates share one signature and stay collapsed;
# histidine's HID and HIE have a pKa entry EACH, so they carry distinct labels and must be
# sampled as two separate macrostates -- not lumped into one degenerate pc=1 macrostate the
# way grouping by proton count alone would. SingleSiteMove groups by that label (falling
# back to proton count when unlabeled, which is what every test above relies on). These
# tests pin the labeled behavior and show the fix has teeth: lumping would force
# HID == HIE and halve the neutral population relative to the HIP cation.
# =========================================================

def _labeled_his_site(e_hip=0.0, e_hid=0.0, e_hie=0.0):
    """A minimal histidine site with channel-signature macrostate labels already assigned.

    Three macrostates, each a single microstate: the HIP cation (both protons, pc=2) and
    the two neutral tautomers HID / HIE (pc=1) carrying DISTINCT labels, so SingleSiteMove
    sees three separate macrostates rather than one degenerate pc=1 pair.
    """
    return TitrationSite(
        residueIndex=0, residueName="HIP",
        protonationStates=[
            ProtonationState(protonCount=2, macrostate=("HD1", "HE2")),   # HIP
            ProtonationState(protonCount=1, macrostate=("HD1",)),         # HID
            ProtonationState(protonCount=1, macrostate=("HE2",)),         # HIE
        ],
        currentState=0,
    )


def _single_site_q_row_by_macrostate(states):
    """SingleSiteMove independence-sampler row grouping by macrostate label (pc fallback)."""
    keys = [s.macrostate if getattr(s, "macrostate", None) is not None else int(s.protonCount)
            for s in states]
    g = Counter(keys)
    n_macros = len(g)
    return np.array([1.0 / (n_macros * g[k]) for k in keys])


def test_macrostate_groups_split_labeled_tautomers_but_fall_back_without_labels():
    """_macrostate_groups keys on the channel-signature label; unlabeled states fall back to pc."""
    groups = _macrostate_groups(_labeled_his_site())
    assert len(groups) == 3                                    # HIP, HID, HIE all distinct
    assert all(len(members) == 1 for members in groups.values())

    # The same three states WITHOUT labels -> the two neutral tautomers collapse by pc.
    unlabeled = TitrationSite(
        residueIndex=0, residueName="HIP",
        protonationStates=[ProtonationState(protonCount=2), ProtonationState(protonCount=1),
                            ProtonationState(protonCount=1)],
        currentState=0,
    )
    fallback = _macrostate_groups(unlabeled)
    assert len(fallback) == 2                                  # {pc=2} alone, {pc=1} lumped
    assert sorted(len(m) for m in fallback.values()) == [1, 2]


@pytest.mark.stochastic
def test_single_site_move_proposes_labeled_histidine_macrostates_uniformly():
    """With labels the three His macrostates are proposed 1/3 each -- not HIP 1/2, HID 1/4,
    HIE 1/4 as the proton-count lumping (HID+HIE as one degenerate pc=1 macrostate) gives."""
    data = TitrationData([_labeled_his_site()])
    random.seed(2026)
    n = 60_000
    counts = Counter(SingleSiteMove.propose(data, 0).newStates[0] for _ in range(n))
    empirical = np.array([counts[k] / n for k in range(3)])
    assert np.allclose(empirical, [1 / 3, 1 / 3, 1 / 3], atol=0.01)
    assert abs(empirical[0] - 0.5) > 0.1                       # NOT the lumped HIP=1/2


def test_labeled_histidine_kernel_targets_true_populations_not_lumped():
    """
    The single-site kernel over LABELED histidine is reversible AND stationary w.r.t. the
    true per-microstate Boltzmann target (each macrostate g=1) for arbitrary energies, so the
    tautomer preference is kept -- and with equal energies the neutral form is 2/3, not the
    1/2 the old proton-count lumping (which forces HID == HIE) would give.
    """
    states = _labeled_his_site().protonationStates
    n = len(states)
    q_row = _single_site_q_row_by_macrostate(states)
    assert np.allclose(q_row, [1 / 3, 1 / 3, 1 / 3])          # 3 macrostates, g=1 each
    q = np.tile(q_row, (n, 1))                                # independence sampler: rows equal

    rng = np.random.default_rng(31415)
    for _ in range(25):
        energies = rng.uniform(-5.0, 5.0, size=n)             # HIP, HID, HIE all independent
        pi = np.exp(-energies)
        pi /= pi.sum()                                        # true Boltzmann, no degeneracy division
        t = _kernel_from_q(q, energies)
        _assert_stationary(pi, t)
        _assert_reversible(pi, t)
        # tautomer preference preserved, not forced equal the way lumping would:
        assert np.isclose(pi[1] / pi[2], math.exp(-(energies[1] - energies[2])))

    # Neutral form NOT under-counted: equal energies -> 1/3 each, so neutral (HID+HIE) = 2/3.
    _assert_stationary(np.full(n, 1 / 3), _kernel_from_q(q, np.zeros(n)))

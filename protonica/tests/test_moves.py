"""
Unit tests for protonica.moves, the Monte Carlo proposal layer.

The tests cover the proposal distribution, log_q, the MoveSet sweep and its configuration.
Transition-matrix checks show that each move, the move selection and their combination satisfy
detailed balance. The target is the degeneracy-free distribution, and the energies are arbitrary.
The NCMC tests cover the physical switching work. The titration tests cover the full accept/reject
cycle with the real acceptance from pKa, pH and work.

Moves:

* SingleSiteMove changes the protonation of one given site. It picks a macrostate uniformly,
  including the current one, and then a microstate uniformly. It is degeneracy-free and ergodic,
  with log_q = 0.
* PairTransferMove moves a proton between two given sites and conserves the total number of protons.
  The donor direction is random. The proposal is asymmetric and deliberately not corrected, which
  divides out the microstate degeneracy, so the two exchanged configurations are equally probable.
  log_q = 0 only where every proton count has exactly one macrostate. This holds for every shipped
  residue except histidine. Its pc=1 has the two tautomers HID and HIE, so a transfer that involves
  it reports the ln 2 asymmetry of the macrostate selection.

The MoveSet generates the proposals of each stage. It divides the sites into single sites and, with
a configurable probability, neighbor pairs for proton transfer. Single sites go to SingleSiteMove
and pairs go to PairTransferMove, so every site is covered exactly once.

The tests that draw proposals compare a frequency with its expectation, within about five standard
deviations for that number of draws. They draw the same proposals each time (conftest.py).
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
    """Return the target for each state index: 1/K for each macrostate, split evenly within it (zero
    energy)."""
    macro_sizes = Counter(s.protonCount for s in states)
    n_macros = len(macro_sizes)
    return {k: (1.0 / n_macros) / macro_sizes[states[k].protonCount] for k in range(len(states))}


def _macro_extremes(site):
    """Return (high_state_index, low_state_index, high_pc, low_pc) for a site."""
    pcs = [s.protonCount for s in site.protonationStates]
    hi, lo = max(pcs), min(pcs)
    return pcs.index(hi), pcs.index(lo), hi, lo


def _run_single_site_chain(site, n_trials, energies=None):
    """Run a single-site chain of proposals with MH acceptance and zero NCMC work, and count each
    state."""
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
    """Run a chain of full single-site MoveSet sweeps without acceptance and count the states of
    each site."""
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
# SingleSiteMove: distribution and ergodicity
#
# The transition-matrix tests at the end of this file check the degeneracy-free proposal
# distribution exactly, for all energies. The matrix tests do not check ergodicity, so the test here
# does.
# =========================================================

@pytest.mark.parametrize("residueName", TAUTOMER_RESIDUES)
def test_single_site_move_mixes_tautomers_when_other_macrostates_locked(residueName, ff):
    """The two tautomers are proposed equally often when every other macrostate is locked out."""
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
        assert counts[k] / n_trials == pytest.approx(1.0 / len(tautomers), abs=0.02)


# =========================================================
# PairTransferMove
# =========================================================

def _transfer_pair(ff, res_i, res_j):
    """Return two sites set up for a transfer: site 0 can donate (high macrostate), site 1 can
    accept (low)."""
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
        assert new_total == old_total  # donor -1 and acceptor +1, so protons are conserved
    assert reals > 0  # at least one real transfer occurred


def test_pair_transfer_is_null_without_proton_to_move(ff):
    # Both sites are in their low (deprotonated) macrostate, so neither direction can transfer a
    # proton.
    site_i = _site_from_forcefield("AS4", ff, 0)
    site_j = _site_from_forcefield("CYS", ff, 1)
    _, lo_i, _, _ = _macro_extremes(site_i)
    _, lo_j, _, _ = _macro_extremes(site_j)
    site_i.currentState, site_j.currentState = lo_i, lo_j
    data = TitrationData([site_i, site_j])
    assert all(PairTransferMove.propose(data, (0, 1)).isNull for _ in range(50))


def test_pair_transfer_is_null_when_acceptor_is_full():
    # Both sites already have their maximum proton count (pc=1, there is no pc=2 state). Neither can
    # receive a proton, so the move is null in either direction.
    def _maxed(idx):
        return TitrationSite(residueIndex=idx, residueName="X", currentState=1,
                             protonationStates=[ProtonationState(protonCount=0),
                                                 ProtonationState(protonCount=1)])
    data = TitrationData([_maxed(0), _maxed(1)])
    assert all(PairTransferMove.propose(data, (0, 1)).isNull for _ in range(50))


def test_single_state_site_move_is_always_null():
    # A site with one state has one macrostate and one microstate, so only the current state can be
    # proposed. The move is then always null.
    site = TitrationSite(residueIndex=0, residueName="X", currentState=0,
                         protonationStates=[ProtonationState(protonCount=1)])
    data = TitrationData([site])
    assert all(SingleSiteMove.propose(data, 0).isNull for _ in range(50))


def test_moves_report_zero_log_q(ff):
    # Both moves have log_q = 0. The structure of the proposal divides out the microstate
    # degeneracy, by drawing the macrostate uniformly and then the state within it. No correction of
    # the proposal density is made. Reporting the true density ratio, with a +ln(g) term, would
    # bring the degeneracy back into the sampled populations. This test guards against adding that
    # term.
    #
    # The test uses residues in which every proton count has exactly one macrostate, so the
    # macrostate selection term of a transfer vanishes. Histidine is the exception, and
    # test_pair_transfer_reports_macrostate_selection_log_q_for_histidine covers it.
    single = TitrationData([_site_from_forcefield("HIP", ff)])
    for _ in range(50):
        p = SingleSiteMove.propose(single, 0)
        assert p.logQFwd == 0.0 and p.logQRev == 0.0

    site_i, site_j = _transfer_pair(ff, "AS4", "CYS")
    pair = TitrationData([site_i, site_j])
    for _ in range(50):
        p = PairTransferMove.propose(pair, (0, 1))
        assert p.logQFwd == 0.0 and p.logQRev == 0.0


def test_reference_convention_gives_half_protonation_at_pka(ff):
    """Test the combination of the calibration and the moves end to end.

    Synthetic dG_ref_i values are given for each microstate, with different values for syn and anti.
    They are combined by the shipped boltzmannCombineReferenceEnergies. The SingleSiteMove kernel is
    then run with the semi-grand acceptance, using the work of a perfect switch and the reference
    bias at pH = pKa. The protonated macrostate must be populated 50/50, and its microstates must
    have their own Boltzmann ratio.

    The moves divide out the degeneracy, so the combined reference energy must not include the
    entropy of the microstates. Otherwise the carboxylates get a bias of kT ln 4. Each part can be
    consistent on its own, so only a test of both together can detect this disagreement. It fails if
    either side changes how it counts degeneracy.
    """
    from protonica.calibration import boltzmannCombineReferenceEnergies

    kt = 8.31446261815324e-3 * 298.15
    site = _site_from_forcefield("AS4", ff)
    dgi = [-2.0, -10.0, -2.0, -10.0]                 # two different pairs of values, like syn and anti, in kJ/mol
    R, _std, _w = boltzmannCombineReferenceEnergies(dgi, [0.0] * 4, temperature=298.15)
    G = [0.0] + [-d for d in dgi]                    # G_deprot = 0 and dG_i = G_deprot - G_i

    data = TitrationData([site])
    counts = Counter()
    for _ in range(400_000):
        p = SingleSiteMove.propose(data, 0)
        old, new = p.oldStates[0], p.newStates[0]
        nu = (1 if new != 0 else 0) - (1 if old != 0 else 0)
        work = G[new] - G[old]                       # NCMC work of a perfect switch
        la = -(work + nu * R) / kt + (p.logQRev - p.logQFwd)
        if la >= 0.0 or math.log(random.random()) < la:
            site.currentState = new
        counts[site.currentState] += 1

    n = sum(counts.values())
    protonated = sum(counts[k] for k in (1, 2, 3, 4)) / n
    assert protonated == pytest.approx(0.5, abs=0.007)
    # Within the macrostate, the ratio of syn to anti must stay Boltzmann in dG_i.
    ratio = (counts[2] + counts[4]) / max(1, counts[1] + counts[3])
    assert ratio == pytest.approx(math.exp((dgi[1] - dgi[0]) / kt), rel=0.08)


def test_pair_transfer_direction_is_randomized(ff):
    # From a state with one proton in total, only the protonated site can donate. The direction is
    # random with probability 1/2, so half of the draws pick the other site as donor and are null.
    site_i, site_j = _transfer_pair(ff, "AS4", "CYS")
    data = TitrationData([site_i, site_j])
    n = 20_000
    nulls = sum(PairTransferMove.propose(data, (0, 1)).isNull for _ in range(n))
    assert nulls / n == pytest.approx(0.5, abs=0.017)


def test_transfer_preserves_single_site_marginals(ff):
    """
    Check that adding PairTransferMove to a single-site sweep does not distort the marginals of the
    sites.

    This works at the proposal level. Every proposal is applied without an acceptance step and
    without log_q. The transition-matrix tests and
    test_titration.py::test_acceptMove_uses_log_q_terms prove the exact degeneracy-free marginals
    and the use of log_q. This is only a short check, with a generous tolerance, of the real code
    that proposes and applies the moves.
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
# MoveSet sweep and configuration
# =========================================================

def test_move_set_without_pairing_covers_each_site_once(ff):
    proposals = MoveSet(pairProbability=0.0).proposeSweep(TitrationData(_three_sites(ff)))
    covered = sorted(p.sites[0] for p in proposals)
    assert covered == [0, 1, 2]                        # every site once, without overlap
    assert all(len(p.sites) == 1 for p in proposals)   # only single sites here


def test_move_set_empty_system():
    assert MoveSet(pairProbability=0.0).proposeSweep(TitrationData([])) == []


def test_move_set_reaches_all_titration_orders_uniformly(ff):
    """For 3 sites, all 3! = 6 titration orders appear, each with probability 1/6.

    The same sweeps also check that each site is in each position with probability 1/N. Both checks
    test the shuffling of the move set."""
    moveSet = MoveSet(pairProbability=0.0)
    data = TitrationData(_three_sites(ff))
    perms = set(itertools.permutations(range(3)))
    n_sweeps = 60_000
    counts = Counter(
        tuple(p.sites[0] for p in moveSet.proposeSweep(data)) for _ in range(n_sweeps)
    )
    assert set(counts) == perms
    for perm in perms:
        assert counts[perm] / n_sweeps == pytest.approx(1.0 / 6, abs=0.008)
    # From the same sweeps, each site must be in each position with probability 1/N.
    n = 3
    for site in range(n):
        for position in range(n):
            hits = sum(c for perm, c in counts.items() if perm[position] == site)
            assert hits / n_sweeps == pytest.approx(1.0 / n, abs=0.011)


def test_sweep_gives_correct_per_site_marginals(ff):
    """Check that a chain of full sweeps over different residues gives the marginal of each site.

    The transition-matrix tests prove the exact marginals. This is a light end-to-end check of the
    real code that proposes and applies the moves, so it uses a short chain and a generous
    tolerance."""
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
# MoveSet: pairing of neighbors by distance
# =========================================================

def _groups_of(proposals):
    """Return the groups of sites that a sweep produced, as sorted tuples (singletons and pairs)."""
    return sorted(tuple(sorted(p.sites)) for p in proposals)


def test_move_set_default_moves_single_sites():
    # The default engine holds no positions fixed, so the default MoveSet works with it. It does not
    # ask for positions.
    moveSet = MoveSet()
    assert moveSet.pairProbability == 0.0 and moveSet.cutoff == pytest.approx(0.2)
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1)])
    pos = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])  # neighbors, 1 Angstrom apart
    for positions in (pos, None):
        assert all(_groups_of(moveSet.proposeSweep(data, positions=positions)) == [(0,), (1,)] for _ in range(20))


def test_pair_probability_gives_both_pairs_and_singles():
    # With 0 < p < 1, neighbors are paired some of the time and stay single the rest of the time.
    moveSet = MoveSet(pairProbability=0.25)
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1)])
    pos = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])  # neighbors, 1 Angstrom apart
    grouped = [_groups_of(moveSet.proposeSweep(data, positions=pos)) for _ in range(400)]
    assert [(0, 1)] in grouped                          # paired sometimes, so pair moves are active
    assert [(0,), (1,)] in grouped                      # single sometimes, so not always paired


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
    Return a minimal titratable site with its titrating protons at the given topology indices.

    The site has two states, deprotonated and protonated. Each listed hydrogen changes its charge
    between 0 and +0.4, so ``getTitratableHydrogens`` returns exactly these atoms. Several indices
    model a residue with more than one titrating proton, which tests the minimum-distance rule for
    neighbors. No force field is needed, because the pairing only reads names, indices and
    positions.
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
    # Sites 0 and 1 are neighbors, 1.5 Angstrom apart. Site 2 is far from both.
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1), _proton_site(2, 2)])
    pos = np.array([[0.0, 0.0, 0.0],
                    [0.15, 0.0, 0.0],   # 0.15 nm from site 0, within the 0.2 nm cutoff
                    [1.0, 0.0, 0.0]])    # far from both
    moveSet = MoveSet(pairProbability=1.0, cutoff=0.2)
    for _ in range(50):
        groups = _groups_of(moveSet.proposeSweep(data, positions=pos))
        assert groups == [(0, 1), (2,)]   # only the close pair is formed, and the far site stays single


def test_move_set_respects_cutoff():
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1)])
    moveSet = MoveSet(pairProbability=1.0, cutoff=0.2)
    far = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])   # 2.5 Angstrom, beyond the cutoff
    assert all(_groups_of(moveSet.proposeSweep(data, positions=far)) == [(0,), (1,)]
               for _ in range(50))
    near = np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]])  # 1.5 Angstrom, within the cutoff
    assert all(_groups_of(moveSet.proposeSweep(data, positions=near)) == [(0, 1)]
               for _ in range(50))


def test_move_set_pairing_changes_at_the_cutoff():
    # A separation just inside the cutoff pairs the sites and one just outside does not. A distance
    # exactly equal to the cutoff is not tested, because the result of sqrt(0.2**2) <= 0.2 depends
    # on rounding. The epsilon used here is about 1e11 ULPs away from that.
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
    # Site 0 has two protons (idx 0, 1) and site 1 has one (idx 2). Only the second proton of site 0
    # is close to that of site 1. The minimum H-H distance makes them neighbors.
    data = TitrationData([_proton_site(0, [0, 1]), _proton_site(1, 2)])
    moveSet = MoveSet(pairProbability=1.0, cutoff=0.2)
    near = np.array([[0.0, 0.0, 0.0],    # site 0, H0, far from site 1
                     [0.90, 0.0, 0.0],   # site 0, H1
                     [0.95, 0.0, 0.0]])   # site 1, H, 0.05 nm from H1 of site 0
    assert all(_groups_of(moveSet.proposeSweep(data, positions=near)) == [(0, 1)]
               for _ in range(30))
    # Move the proton of site 1 away from both protons of site 0, so the minimum distance exceeds
    # the cutoff.
    far = np.array([[0.0, 0.0, 0.0], [0.90, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert all(_groups_of(moveSet.proposeSweep(data, positions=far)) == [(0,), (1,)]
               for _ in range(30))


def test_move_set_honors_pair_probability():
    """Two neighbors with pairProbability=0.25 titrate together about 1/4 of the time."""
    data = TitrationData([_proton_site(0, 0), _proton_site(1, 1)])
    pos = np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]])   # neighbors
    moveSet = MoveSet(pairProbability=0.25, cutoff=0.2)
    n = 40_000
    paired = sum(_groups_of(moveSet.proposeSweep(data, positions=pos)) == [(0, 1)]
                 for _ in range(n))
    assert paired / n == pytest.approx(0.25, abs=0.012)


def test_move_set_pairing_always_covers_every_site_once():
    """With random dense geometries, every sweep covers each site exactly once with singles and
    pairs."""
    n_sites = 6
    data = TitrationData([_proton_site(i, i) for i in range(n_sites)])
    moveSet = MoveSet(pairProbability=0.5, cutoff=0.2)
    rng = np.random.default_rng(0)
    for _ in range(6000):
        pos = rng.uniform(0.0, 0.3, size=(n_sites, 3))   # many pairs land within cutoff
        proposals = moveSet.proposeSweep(data, positions=pos)
        assert sorted(i for p in proposals for i in p.sites) == list(range(n_sites))
        assert all(len(p.sites) in (1, 2) for p in proposals)


def test_move_set_pairing_is_state_independent():
    """
    The pairing depends only on the geometry, never on the protonation state.

    Detailed balance requires this. With the same seed and geometry, the grouping of a sweep is the
    same whatever the currentState of each site. A pair is then formed with the same probability
    forward and in reverse. The probability cancels in the acceptance, and log_q of the pair
    transfer stays 0. The test fails if the pairing reads currentState.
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


def test_sweep_uses_only_the_given_random_generator():
    # A simulation passes its own generator to the sweep, so its seed fixes the pairing, the order
    # and every proposal. The module-level generator of Python is not used.
    pos = np.zeros((4, 3))
    pos[:, 0] = [0.0, 0.1, 0.2, 0.3]                          # a chain of neighbors
    sites = [_proton_site(i, i) for i in range(4)]
    sites[0].currentState = sites[2].currentState = 1         # there are protons to move, so the transfers are real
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
    # Some of them are transfers in which a proton moves, so their target states are drawn too.
    assert any(len(group) == 2 and old != new for sweep in first for group, old, new in sweep)
    # The moves use the generator in the same way when they are called directly.
    assert (SingleSiteMove.propose(data, 0, random.Random(8)).newStates
            == SingleSiteMove.propose(data, 0, random.Random(8)).newStates)
    assert (PairTransferMove.propose(data, (0, 1), random.Random(8)).newStates
            == PairTransferMove.propose(data, (0, 1), random.Random(8)).newStates)
    assert random.getstate() == untouched
    # Without a generator, the module-level one is used, as when the moves are called directly.
    random.seed(5)
    default = sweeps(None)
    random.seed(5)
    assert sweeps(None) == default and random.getstate() != untouched


def test_move_set_dispatches_pair_transfers():
    # With two neighbors and full pairing, the MoveSet creates a PairTransferMove for both sites.
    sites = [_proton_site(0, 0), _proton_site(1, 1)]
    sites[0].currentState = 1   # protonated, so a proton can be transferred
    data = TitrationData(sites)
    pos = np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]])
    proposals = MoveSet(pairProbability=1.0, cutoff=0.2).proposeSweep(data, positions=pos)
    assert len(proposals) == 1
    assert len(proposals[0].sites) == 2               # a pair goes to PairTransferMove
    assert sorted(proposals[0].sites) == [0, 1]       # every site is still covered once


# =========================================================
# Proposal and SingleSiteMove contracts
# =========================================================

def _two_state_site():
    return TitrationSite(
        residueIndex=0,
        residueName="LYS",
        protonationStates=[ProtonationState(protonCount=0), ProtonationState(protonCount=1)],
        currentState=0,
    )


def test_single_site_move_returns_structurally_valid_proposal():
    # Over many draws, the move acts only on the given site and reports the current state as old
    # state. Every proposed new state is a valid state index of the site.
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


def test_single_site_move_proposes_both_change_and_stay():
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
# Detailed balance: transition-matrix and Kolmogorov checks
#
# The tests above check the proposal distribution of each move. These tests check the stronger
# property with the acceptance included. The full Metropolis-Hastings kernel uses the proposal, the
# acceptance min(1, e^{-dE}) and the log_q = 0 that the move reports. It must satisfy detailed
# balance with the degeneracy-free target for arbitrary macrostate energies. The marginal tests with
# zero energy only check one point of this.
#
# The energies here are reduced free energies of the macrostates, in units of kT. They represent the
# g_k + ln(10)*(pH - pKa)*dn term of titration._acceptMove. All dummy microstates of a macrostate
# have its energy, because dummies do not interact. The degeneracy-free microstate target is
# therefore pi(i) ∝ exp(-E_macro(i)) / g_macro(i).
#
# The analytic proposal matrices below describe the documented rule of each move. The two tests
# named *_matches_analytic_q confirm with a fixed seed that the real moves reproduce them. The
# detailed balance checks at 1e-12 are therefore tied to the code.
# =========================================================

def _macros(states):
    return [int(s.protonCount) for s in states]


def _micro_energies(states, macro_energy):
    """Return the reduced energy of each microstate, which is that of its macrostate."""
    return np.array([macro_energy[m] for m in _macros(states)])


def _degeneracy_free_pi(states, macro_energy):
    """Return the degeneracy-free target: macrostate population ∝ exp(-E_macro), split evenly
    within."""
    macros = _macros(states)
    g = Counter(macros)
    w = np.array([math.exp(-macro_energy[m]) / g[m] for m in macros])
    return w / w.sum()


def _single_site_q_row(states):
    """Return a row of SingleSiteMove, an independence sampler: q(i->j) = (1/M)(1/g_{macro(j)}) for
    any i."""
    macros = _macros(states)
    g = Counter(macros)
    n_macros = len(g)
    return np.array([1.0 / (n_macros * g[m]) for m in macros])


def _pair_q_matrix(states_a, states_b):
    """
    Return the joint PairTransferMove proposal matrix on the two-site microstate space.

    The flat index is ia*nb + ib. What is missing from 1 in a row is the probability to stay, when
    the chosen donor direction cannot transfer. It is added to the diagonal when the kernel is
    built.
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
            # direction A donates to B (probability 1/2): a goes from ca to ca-1 and b from cb to
            # cb+1
            if (ca - 1) in by_macro_a and (cb + 1) in by_macro_b:
                for ja in by_macro_a[ca - 1]:
                    for jb in by_macro_b[cb + 1]:
                        q[i, ja * nb + jb] += 0.5 / (g_a[ca - 1] * g_b[cb + 1])
            # direction B donates to A (probability 1/2): b goes from cb to cb-1 and a from ca to
            # ca+1
            if (cb - 1) in by_macro_b and (ca + 1) in by_macro_a:
                for ja in by_macro_a[ca + 1]:
                    for jb in by_macro_b[cb - 1]:
                        q[i, ja * nb + jb] += 0.5 / (g_a[ca + 1] * g_b[cb - 1])
    return q


def _kernel_from_q(q, energies):
    """
    Build the Metropolis-Hastings kernel from a proposal matrix q with log_q = 0.

    q[i,j] = P(propose j | at i), and the acceptance is A(i->j) = min(1, exp(-(E_j - E_i))).
    Rejected moves and null proposals both go to the diagonal.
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


# The real moves reproduce the analytic proposal matrices

@pytest.mark.parametrize("residueName", AMINO_ACIDS)
def test_single_site_proposal_matches_analytic_q(residueName, ff):
    """The real SingleSiteMove proposes with the analytic q of the balance tests (fixed seed)."""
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
    """The real PairTransferMove reproduces the analytic joint q, including the null probability."""
    site_a = _site_from_forcefield("AS4", ff, 0)   # asymmetric 4 against 1, the most demanding case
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
            analytic[ia * nb + ib] += 1.0 - analytic.sum()          # null proposals stay on the diagonal
            assert np.allclose(empirical, analytic, atol=0.02), f"from ({ia},{ib})"


# Detailed balance of each move for arbitrary energies

@pytest.mark.parametrize("residueName", AMINO_ACIDS)
def test_single_site_kernel_is_reversible_for_random_energies(residueName, ff):
    """
    The single-site MH kernel is reversible for arbitrary macrostate energies.

    The kernel uses the proposal, the acceptance min(1, e^{-dE}) and log_q = 0. It must satisfy
    detailed balance and be stationary for the degeneracy-free target.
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
    ("AS4", "CYS"),   # asymmetric 4 against 1, which distinguishes the targets
    ("AS4", "AS4"),   # symmetric, 4 against 4
    ("AS4", "HIP"),   # 4 against {1 (pc2), 2 (pc1)}
    ("HIP", "CYS"),   # 2 against 1
    ("GL4", "LYS"),   # 4 against 1
])
def test_pair_transfer_kernel_is_reversible_for_random_energies(res_a, res_b, ff):
    """
    The two-site PairTransferMove kernel is reversible for arbitrary macrostate energies.

    The target is the product of the degeneracy-free targets of the two sites. The microstate
    degeneracy g cancels exactly with log_q = 0. A -ln(g) term would break this for the asymmetric
    AS4 and CYS pair.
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


# Negative control: the kernel is not balanced with a uniform target

def test_kernel_is_not_balanced_with_uniform_microstate_target(ff):
    """
    The same kernel is neither stationary nor reversible for a uniform target over microstates.

    This is the distribution that a -ln(g) term would sample, so the degeneracy-free result is a
    real constraint on log_q = 0. AS4 is used because its macrostates have degeneracies 1 and 4.
    With equal degeneracies the two targets are the same.
    """
    states = _site_from_forcefield("AS4", ff).protonationStates
    macros = sorted(set(_macros(states)))
    q = np.tile(_single_site_q_row(states), (len(states), 1))
    rng = np.random.default_rng(7)
    macro_energy = _random_macro_energies(macros, rng, scale=2.0)
    t = _kernel_from_q(q, _micro_energies(states, macro_energy))

    pi_uniform = np.full(len(states), 1.0 / len(states))
    assert not np.allclose(pi_uniform @ t, pi_uniform, atol=1e-6)     # the uniform target is not stationary
    flux = pi_uniform[:, None] * t
    assert not np.allclose(flux, flux.T, atol=1e-6)                   # and detailed balance is violated

    # The degeneracy-free target is balanced for the same kernel.
    _assert_reversible(_degeneracy_free_pi(states, macro_energy), t)


# Tautomers in a pair transfer: grouping of macrostates and log_q

def test_macrostates_by_proton_count_buckets_labeled_tautomers_separately(ff):
    # A transfer builds its candidate sets from {protonCount: [macrostate_group, ...]}. A labeled
    # histidine must give two macrostates at pc1 (HID, HIE) against one at pc2 (HIP). This asymmetry
    # is what log_q reports below. It is tested separately, because an unlabeled site falls back to
    # the proton count in _macrostate_groups. That fallback merges HID and HIE and sets log_q to
    # zero without any error.
    his = _site_from_forcefield("HIP", ff, 0)
    assignMacrostates([his], {"residues": {"HIP": {"HD1": 6.5, "HE2": 7.1}}})
    assert {pc: len(g) for pc, g in _macrostates_by_proton_count(his).items()} == {1: 2, 2: 1}

    # An unlabeled site is grouped by proton count. HID and HIE then form one pc1 macrostate, and
    # log_q of the transfer is zero without any error. This site is only unlabeled because
    # getResidueStates makes deep copies, so the test also checks this. test_cphforcefield.py tests
    # it directly.
    unlabeled = _site_from_forcefield("HIP", ff, 0)
    assert {pc: len(g) for pc, g in _macrostates_by_proton_count(unlabeled).items()} == {1: 1, 2: 1}

    # In contrast, the four syn and anti placements of a carboxylate are one macrostate at pc1. Its
    # count stays at 1, so a transfer between carboxylates has log_q = 0.
    car = _site_from_forcefield("AS4", ff, 1)
    assignMacrostates([car], {"residues": {"AS4": {"default": 3.9}}})
    by_pc = _macrostates_by_proton_count(car)
    assert {pc: len(g) for pc, g in by_pc.items()} == {0: 1, 1: 1}
    assert len(by_pc[1][0]) == 4                             # this one macrostate contains all four


def test_pair_transfer_reports_macrostate_selection_log_q_for_histidine(ff):
    # HID and HIE are labeled as distinct macrostates, with pKa 6.5 and 7.1. A histidine that
    # donates goes from HIP (pc2) to pc1. It has two target macrostates but only one source
    # macrostate (HIP), so log_q contains the ln 2 asymmetry of this selection. It is 0 for residues
    # with one macrostate per proton count.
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
        # His (donor) has 2 target macrostates at pc1 (HID, HIE) and 1 source at pc2 (HIP). CYS
        # (acceptor) has 1 target at pc1 and 1 source at pc0.
        assert p.logQFwd == pytest.approx(-(math.log(2) + math.log(1)))
        assert p.logQRev == pytest.approx(-(math.log(1) + math.log(1)))


def test_pair_transfer_detailed_balance_for_distinct_histidine_tautomers(ff):
    # The two-site kernel is reversible for the degeneracy-free target in a hard case. HID and HIE
    # have different pKa values, and the partner AS4 has a real microstate degeneracy (proto g=4)
    # that must be divided out at the same time. Grouping by proton count with log_q=0 would fail
    # here.
    his = _site_from_forcefield("HIP", ff, 0)
    car = _site_from_forcefield("AS4", ff, 1)
    assignMacrostates([his, car], {"residues": {"HIP": {"HD1": 6.5, "HE2": 7.1},
                                                 "AS4": {"default": 3.9}}})
    na, nb = len(his.protonationStates), len(car.protonationStates)

    def macro(site, k):
        return site.protonationStates[k].macrostate

    rng = np.random.default_rng(20260709)
    all_macros = {macro(his, k) for k in range(na)} | {macro(car, k) for k in range(nb)}
    energy = {m: float(rng.uniform(-4.0, 4.0)) for m in all_macros}   # a different value for each macrostate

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
                dlogq[i, j] = p.logQRev - p.logQFwd              # the same for a given (i,j) every time
            q[i] /= n_draws

    t = np.zeros((na * nb, na * nb))
    for i in range(na * nb):
        for j in range(na * nb):
            if j != i and q[i, j] > 0.0:
                t[i, j] = q[i, j] * min(1.0, math.exp(-(joint_e[j] - joint_e[i]) + dlogq[i, j]))
        t[i, i] = 1.0 - t[i].sum()
    flux = pi[:, None] * t
    assert np.allclose(flux, flux.T, atol=0.01), "detailed balance violated for HID != HIE"


# Single and pair moves combined in one sweep

def test_combined_sweep_kernel_is_reversible_and_stationary(ff):
    """
    The combined sweep of single and pair moves is reversible and stationary.

    A stage pairs A and B in a PairTransferMove and moves C with a SingleSiteMove. The sweep covers
    each site exactly once, so the kernels of the groups act on different sites and commute. The
    kernel of the stage is therefore stationary and reversible for the joint degeneracy-free target.
    Both kinds of move sample the same distribution. The energies of the sites are random.

    This is why a detailed balance check is valid for the sweep. A sweep of updates on different
    sites is reversible, unlike a systematic scan that changes a site more than once.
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
        # embed the kernel of each group in the joint (A,B,C) space, where they commute as the sites
        # differ
        t_stage = np.kron(k_ab, np.eye(nc)) @ np.kron(np.eye(na * nb), k_c)
        pi = np.kron(
            np.outer(_degeneracy_free_pi(sa, ea), _degeneracy_free_pi(sb, eb)).flatten(),
            _degeneracy_free_pi(sc, ec),
        )
        _assert_stationary(pi, t_stage)
        _assert_reversible(pi, t_stage)


def test_partition_mixture_kernel_is_reversible(ff):
    """
    The selection of the move preserves detailed balance.

    The MoveSet chooses the move type with a pair probability that does not depend on the state. For
    two neighbors, it makes a PairTransferMove with probability p and otherwise a SingleSiteMove on
    each. Such a mixture of reversible kernels is reversible for the joint degeneracy-free target.
    This is checked for several p and random energies.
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
            singles = np.kron(k_a, np.eye(nb)) @ np.kron(np.eye(na), k_b)   # they act on different sites, so they commute
            t_stage = (1.0 - p) * singles + p * k_pair
            pi = np.outer(_degeneracy_free_pi(sa, ea), _degeneracy_free_pi(sb, eb)).flatten()
            _assert_stationary(pi, t_stage)
            _assert_reversible(pi, t_stage)


# =========================================================
# Histidine tautomers as separate macrostates
#
# assignMacrostates(), tested in test_titration.py, labels each microstate with its channel
# signature. The syn and anti microstates of a carboxylate have the same signature and form one
# macrostate. HID and HIE each have their own pKa entry, so they get different labels and are
# sampled as two macrostates. SingleSiteMove groups by the label. Without labels it uses the proton
# count, as in all tests above. Merging HID and HIE would force them to be equal and would halve the
# neutral population relative to the HIP cation. These tests check the behavior with labels.
# =========================================================

def _labeled_his_site(e_hip=0.0, e_hid=0.0, e_hie=0.0):
    """Return a minimal histidine site with its macrostate labels already assigned.

    There are three macrostates with one microstate each: the HIP cation (both protons, pc=2) and
    the neutral tautomers HID and HIE (pc=1). The tautomers have different labels, so SingleSiteMove
    sees three macrostates.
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
    """Return a row of the SingleSiteMove sampler, grouped by macrostate label (proton count if
    none)."""
    keys = [s.macrostate if getattr(s, "macrostate", None) is not None else int(s.protonCount)
            for s in states]
    g = Counter(keys)
    n_macros = len(g)
    return np.array([1.0 / (n_macros * g[k]) for k in keys])


def test_macrostate_groups_use_labels_else_proton_count():
    """_macrostate_groups groups by the macrostate label, and unlabeled states by proton count."""
    groups = _macrostate_groups(_labeled_his_site())
    assert len(groups) == 3                                    # HIP, HID, HIE all distinct
    assert all(len(members) == 1 for members in groups.values())

    # The same three states without labels, so the two neutral tautomers are merged by pc.
    unlabeled = TitrationSite(
        residueIndex=0, residueName="HIP",
        protonationStates=[ProtonationState(protonCount=2), ProtonationState(protonCount=1),
                            ProtonationState(protonCount=1)],
        currentState=0,
    )
    fallback = _macrostate_groups(unlabeled)
    assert len(fallback) == 2                                  # {pc=2} alone and {pc=1} merged
    assert sorted(len(m) for m in fallback.values()) == [1, 2]


def test_single_site_move_proposes_labeled_histidine_macrostates_uniformly():
    """With labels, each of the three macrostates of histidine is proposed 1/3 of the time.

    Grouping by proton count would merge HID and HIE at pc=1. It would give HIP 1/2, HID 1/4 and HIE
    1/4."""
    data = TitrationData([_labeled_his_site()])
    random.seed(2026)
    n = 60_000
    counts = Counter(SingleSiteMove.propose(data, 0).newStates[0] for _ in range(n))
    empirical = np.array([counts[k] / n for k in range(3)])
    assert np.allclose(empirical, [1 / 3, 1 / 3, 1 / 3], atol=0.01)
    assert abs(empirical[0] - 0.5) > 0.1                       # not the HIP = 1/2 of the merged grouping


def test_labeled_histidine_kernel_keeps_tautomer_populations():
    """
    The kernel of a labeled histidine targets the Boltzmann population of every microstate.

    The single-site kernel must be reversible and stationary for that target with arbitrary
    energies. Each macrostate has g=1, so the preference between the tautomers is kept. With equal
    energies the neutral form has 2/3. Grouping by proton count would force HID and HIE to be equal
    and give 1/2.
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
        pi /= pi.sum()                                        # true Boltzmann weights, without division by a degeneracy
        t = _kernel_from_q(q, energies)
        _assert_stationary(pi, t)
        _assert_reversible(pi, t)
        # The preference between the tautomers is kept and they are not forced to be equal.
        assert np.isclose(pi[1] / pi[2], math.exp(-(energies[1] - energies[2])))

    # With equal energies each state has 1/3, so the neutral form (HID and HIE) has 2/3.
    _assert_stationary(np.full(n, 1 / 3), _kernel_from_q(q, np.zeros(n)))

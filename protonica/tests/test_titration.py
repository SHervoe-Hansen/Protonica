"""
Unit tests for protonica.titration (the MC driver / integration layer): macrostate labeling,
the per-proton protonationBias, the assembled _acceptMove criterion (work sign, log_q terms,
deterministic vs stochastic branch), the _run_proposal accept/reject bookkeeping, and the
null-move guard and sweep structure.
"""
import json
import math
import os
import random
import types

import numpy as np
import pytest
import openmm as mm
import openmm.app as app
from openmm import Platform
from openmm import unit as u

from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.referenceenergies import ReferenceEnergies
from protonica.tests._offset_reads import effective_charge
from protonica.titration import TitrationStatistics, assignMacrostates, protonationBias, _toggling_protons
from protonica.titration_data import ProtonationState, TitrationSite, Atom, NonBondedParams
from protonica.moves import Proposal, MoveSet
from protonica.ncmc import NCMCEngine


@pytest.fixture
def dummy_simulation():
    # 4 particles = 1 titratable site x 2 atoms, 2 protonation states.
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(4):
        system.addParticle(1.0)
        nonbonded.addParticle(0.0, 1.0, 0.0)
    system.addForce(nonbonded)

    site = TitrationSite(
        residueIndex=0,
        residueName="ASP",
        protonationStates=[
            ProtonationState(
                atoms=[Atom("N", 0, NonBondedParams(-0.5, 1.0, 0.0)),
                       Atom("CA", 1, NonBondedParams(0.5, 1.0, 0.0))],
                protonCount=0,
            ),
            ProtonationState(
                atoms=[Atom("N", 0, NonBondedParams(0.3, 1.0, 0.0)),
                       Atom("CA", 1, NonBondedParams(-0.3, 1.0, 0.0))],
                protonCount=1,
            ),
        ],
        currentState=0,
    )
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(None, system, integrator, [site], platform=platform, referenceEnergies=ReferenceEnergies())
    # runNCMCStage reads positions from the context (for geometry-based pairing), so the
    # context needs coordinates even though this fixture's default sweep ignores them.
    sim.context.setPositions([mm.Vec3(0.0, 0.0, 0.0), mm.Vec3(0.1, 0.0, 0.0),
                              mm.Vec3(0.2, 0.0, 0.0), mm.Vec3(0.3, 0.0, 0.0)] * u.nanometer)
    return sim


def test_run_proposal_treats_null_as_stay(dummy_simulation):
    sim = dummy_simulation
    tm = sim.titration

    # A null "stay" proposal (new == old). With the guard it is a no-op returning False;
    # without the guard the null would run a pointless zero-work NCMC switch and then be
    # spuriously accepted (protonationBias skips the unchanged site -> log_accept 0 -> True).
    # We pin the False so removing the guard fails here.
    before = sim.protonation.getStateVector()
    assert tm._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[0])) is False
    assert sim.protonation.getStateVector() == before


def _stub_sim(n_sites):
    """A topology-less CpHSimulation with n_sites non-titrating-name sites (for sweep plumbing)."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2 * n_sites):
        system.addParticle(1.0)
        nb.addParticle(0.0, 1.0, 0.0)
    system.addForce(nb)
    sites = [
        TitrationSite(residueIndex=k, residueName="X", currentState=0, protonationStates=[
            ProtonationState(atoms=[Atom("A", 2 * k, NonBondedParams(0.5, 1.0, 0.0)),
                                    Atom("B", 2 * k + 1, NonBondedParams(-0.5, 1.0, 0.0))], protonCount=0),
            ProtonationState(atoms=[Atom("A", 2 * k, NonBondedParams(-0.5, 1.0, 0.0)),
                                    Atom("B", 2 * k + 1, NonBondedParams(0.5, 1.0, 0.0))], protonCount=1),
        ])
        for k in range(n_sites)
    ]
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), sites,
                        platform=Platform.getPlatformByName("Reference"), moveSet=MoveSet(pairProbability=0.0),
                        referenceEnergies=ReferenceEnergies())
    sim.context.setPositions([mm.Vec3(i, 0, 0) for i in range(2 * n_sites)] * u.nanometer)
    return sim


def test_run_ncmc_stage_sweeps_every_site_once_and_returns_result(monkeypatch):
    # Three sites; the stub forces each swept site to state 1, so the returned vector must be
    # [1, 1, 1] -- a KNOWN target, not a tautological re-read. A missed site would leave a 0.
    sim = _stub_sim(3)
    tm = sim.titration
    ran = []

    def stub(proposal):
        for si in proposal.sites:
            sim.protonation.setState(si, 1)
        ran.append(proposal.sites[0])

    monkeypatch.setattr(tm, "_run_proposal", stub)
    vector = tm.runNCMCStage()

    assert sorted(ran) == [0, 1, 2]                 # every site swept exactly once
    assert vector == [1, 1, 1]                      # the sweep's result reflects all three flips


# ---------------------------------------------------------------------------
# What became of the moves: the counts, and TitrationStatistics
# ---------------------------------------------------------------------------

def test_null_proposal_is_not_counted_as_an_attempt(dummy_simulation):
    # A null "stay" short-circuits before the acceptance test, so it must not count toward
    # the acceptance statistics (else the rate would be diluted by every no-op stay).
    tm = dummy_simulation.titration
    assert (tm.numAttempts, tm.numAccepted) == (0, 0)
    tm._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[0]))
    assert (tm.numAttempts, tm.numAccepted) == (0, 0)


def test_attempt_counters_track_accept_and_reject_and_reset(dummy_simulation, monkeypatch):
    # Force the acceptance decision so the counter bookkeeping is what is under test: an
    # accepted move bumps both counters, a rejected move only numAttempts.
    tm = dummy_simulation.titration

    monkeypatch.setattr(tm, "_acceptMove", lambda proposal, work, log_correction=0.0: True)
    tm._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[1]))   # accept 0 -> 1
    assert (tm.numAttempts, tm.numAccepted) == (1, 1)

    monkeypatch.setattr(tm, "_acceptMove", lambda proposal, work, log_correction=0.0: False)
    tm._run_proposal(Proposal(sites=[0], oldStates=[1], newStates=[0]))   # reject 1 -> 0
    assert (tm.numAttempts, tm.numAccepted) == (2, 1)
    assert tm.getTitrationStatistics() == TitrationStatistics(numAttempts=2, numSwitches=2, numAccepted=1)

    tm.resetTitrationStatistics()
    assert tm.getTitrationStatistics() == TitrationStatistics()


def test_the_moves_of_two_sites_are_counted_apart(monkeypatch):
    sim = _stub_sim(2)
    tm = sim.titration
    there, back = Proposal(sites=[0, 1], oldStates=[0, 0], newStates=[1, 1]), Proposal(sites=[0, 1], oldStates=[1, 1], newStates=[0, 0])
    for proposal, accepted, counts in ((there, True, (1, 1, 1, 1, 1)), (back, False, (2, 2, 1, 2, 1)),
                                       (Proposal(sites=[0], oldStates=[1], newStates=[0]), True, (3, 3, 2, 2, 1))):
        monkeypatch.setattr(tm, "_acceptMove", lambda proposal, work, log_correction=0.0: accepted)
        assert tm._run_proposal(proposal) is accepted
        assert tm.getTitrationStatistics() == TitrationStatistics(*counts)
    # One that a pre-screen stops before its switch.
    sim.pH = 7.0
    monkeypatch.setattr(tm, "prescreen", types.SimpleNamespace(inherentBiasKT=lambda *_: 0.0, logStage1=lambda _: (-1e9, 0.0)))
    assert tm._run_proposal(there) is False
    assert tm.getTitrationStatistics() == TitrationStatistics(4, 3, 2, 3, 1)
    tm.resetTitrationStatistics()
    assert tm.getTitrationStatistics() == TitrationStatistics()


def test_the_rates_of_the_moves():
    statistics = TitrationStatistics(numAttempts=40, numSwitches=10, numAccepted=4)
    assert statistics.acceptanceRate == pytest.approx(0.1)
    assert statistics.switchAcceptanceRate == pytest.approx(0.4)
    assert statistics.prescreenRate == pytest.approx(0.75)
    # A pre-screen that stopped every move: no switch was run whose acceptance could be told.
    stopped = TitrationStatistics(numAttempts=3)
    assert (stopped.acceptanceRate, stopped.prescreenRate) == (0.0, 1.0)
    assert math.isnan(stopped.switchAcceptanceRate)
    none = TitrationStatistics()
    assert all(math.isnan(rate) for rate in (none.acceptanceRate, none.switchAcceptanceRate, none.prescreenRate))


@pytest.mark.parametrize("counts, line", [
    ((0, 0, 0), "no titration move attempted"),
    ((2000, 2000, 412), "412 of 2000 titration moves accepted (20.6 %)"),
    ((2000, 500, 412), "412 of 2000 titration moves accepted (20.6 %); 500 switches run, 82.4 % of them accepted"),
    ((20, 0, 0), "0 of 20 titration moves accepted (0.0 %); 0 switches run"),
    ((2000, 2000, 412, 40, 3), "412 of 2000 titration moves accepted (20.6 %), 3 of 40 proton transfers"),
    ((2000, 500, 412, 40, 3), "412 of 2000 titration moves accepted (20.6 %), 3 of 40 proton transfers; 500 switches run, 82.4 % of them accepted"),
])
def test_the_statistics_print_as_one_line(counts, line):
    assert str(TitrationStatistics(*counts)) == line


# ---------------------------------------------------------------------------
# assignMacrostates: channel-signature macrostate labels
#
# A microstate's macrostate is the sorted tuple of the channels of the titratable protons it
# carries, a proton's channel being the entry its pKa is read from (its own name, or "default").
# States sharing a signature are representationally degenerate and are collapsed by
# SingleSiteMove; distinct tautomers get distinct signatures. The entries of a residue's pKa,
# not the values they hold, say which states are one form.
# ---------------------------------------------------------------------------

_PKA_MAP = {"residues": {"AS4": {"default": 3.9}, "HIP": {"HD1": 6.5, "HE2": 7.1}}}


def _proton(name, charge):
    return Atom(name, None, NonBondedParams(charge, 1.0, 0.0))


def test_assign_macrostates_collapses_carboxylate_placements():
    # AS4: deprotonated, plus two protonated placements (OD1 / OD2) sharing one pKa.
    site = TitrationSite(
        residueIndex=0, residueName="AS4",
        protonationStates=[
            ProtonationState(atoms=[_proton("HD11", 0.0), _proton("HD21", 0.0)], protonCount=0),
            ProtonationState(atoms=[_proton("HD11", 0.4), _proton("HD21", 0.0)], protonCount=1),
            ProtonationState(atoms=[_proton("HD11", 0.0), _proton("HD21", 0.4)], protonCount=1),
        ],
        currentState=0,
    )
    assignMacrostates([site], _PKA_MAP)
    labels = [s.macrostate for s in site.protonationStates]
    assert labels[0] == ()                        # deprotonated: no titratable proton present
    assert labels[1] == labels[2] == ("default",)  # both placements collapse to one macrostate


def test_assign_macrostates_splits_histidine_tautomers():
    site = TitrationSite(
        residueIndex=0, residueName="HIP",
        protonationStates=[
            ProtonationState(atoms=[_proton("HD1", 0.4), _proton("HE2", 0.4)], protonCount=2),  # HIP
            ProtonationState(atoms=[_proton("HD1", 0.4), _proton("HE2", 0.0)], protonCount=1),  # HID
            ProtonationState(atoms=[_proton("HD1", 0.0), _proton("HE2", 0.4)], protonCount=1),  # HIE
        ],
        currentState=0,
    )
    assignMacrostates([site], _PKA_MAP)
    labels = [s.macrostate for s in site.protonationStates]
    assert labels[0] == ("HD1", "HE2")            # HIP carries both protons
    assert labels[1] == ("HD1",)                  # HID and HIE are DISTINCT macrostates,
    assert labels[2] == ("HE2",)                  # each named by the proton it keeps
    assert len(set(labels)) == 3


def _histidine():
    return TitrationSite(
        residueIndex=0, residueName="HIP",
        protonationStates=[
            ProtonationState(atoms=[_proton("HD1", 0.4), _proton("HE2", 0.4)], protonCount=2),  # HIP
            ProtonationState(atoms=[_proton("HD1", 0.4), _proton("HE2", 0.0)], protonCount=1),  # HID
            ProtonationState(atoms=[_proton("HD1", 0.0), _proton("HE2", 0.4)], protonCount=1),  # HIE
        ],
        currentState=0,
    )


@pytest.mark.parametrize("hd1, he2", [(6.5, 7.1), (7.1, 6.5), (6.8, 6.8), (6.8, 6.8 + 1e-9), (0.0, 0.0)])
def test_the_grouping_follows_the_entries_of_the_pka_and_not_their_values(hd1, he2):
    # Two channels that hold the same pKa are two tautomers still. Grouped by the values, HID and
    # HIE would be one macrostate at equal values, and each would lose a factor of two against HIP,
    # since the moves leave the degeneracy inside a macrostate uncorrected: what a pKa means would
    # turn from the channel's own into the residue's at the equality of two numbers.
    from protonica.moves import _macrostate_groups
    site = _histidine()
    assignMacrostates([site], {"residues": {"HIP": {"HD1": hd1, "HE2": he2}}})
    assert [s.macrostate for s in site.protonationStates] == [("HD1", "HE2"), ("HD1",), ("HE2",)]
    assert sorted(_macrostate_groups(site).values()) == [[0], [1], [2]]


def test_a_proton_without_an_entry_of_its_own_is_in_the_channel_of_the_default():
    # ... and one that has an entry is a channel of its own beside the default's: the entries make
    # the grouping, whatever they hold
    site = _histidine()
    assignMacrostates([site], {"residues": {"HIP": {"default": 6.8}}})
    assert [s.macrostate for s in site.protonationStates] == [("default", "default"), ("default",), ("default",)]
    assignMacrostates([site], {"residues": {"HIP": {"default": 6.8, "HE2": 6.8}}})
    assert [s.macrostate for s in site.protonationStates] == [("HE2", "default"), ("default",), ("HE2",)]


def test_every_bundled_residue_is_grouped_as_its_pka_values_grouped_it():
    # The grouping was keyed on the values once (a state's macrostate was the tuple of the pKa of
    # the protons it carries). For every residue template of the two bundled force fields the
    # entries give the partition that the values gave: no residue of pKa.json has two entries with
    # one value, and no sampling of a shipped residue changed with the key.
    import copy
    import json
    from protonica import DATA_DIR
    from protonica.cphforcefield import CpHForceField
    from protonica.moves import _macrostate_groups

    with open(DATA_DIR / "pKa.json", encoding="utf-8") as handle:
        table = json.load(handle)

    def by_value(site):
        entry = table["residues"].get(site.referenceKey)
        titratable = set(site.getTitratableHydrogens())
        groups = {}
        for k, state in enumerate(site.protonationStates):
            carried = [a.name for a in state.atoms if a.name in titratable and a.nonbondedParams.charge != 0]
            values = None if entry is None or not titratable else [entry.get(n, entry.get("default")) for n in carried]
            key = int(state.protonCount or 0) if values is None or None in values else tuple(sorted(values))
            groups.setdefault(key, []).append(k)
        return sorted(groups.values())

    seen, annotated = 0, 0
    for name in ("amber10-constph.xml", "ff19SB-constph.xml"):
        forcefield = CpHForceField(name)
        for template, states in forcefield.protonationStates.items():
            site = TitrationSite(0, template, copy.deepcopy(states), family=forcefield.getResidueFamily(template))
            assignMacrostates([site], table)
            assert sorted(_macrostate_groups(site).values()) == by_value(site), (name, template)
            seen += 1
            annotated += site.protonationStates[0].macrostate is not None
    assert seen == 65 and annotated == 57                   # the eight without a pKa are nucleic residues
    # ... and the three shapes there are, spelt out
    shipped = CpHForceField("amber10-constph.xml")
    partitions = {}
    for template in ("AS4", "HIP", "LYS"):
        site = TitrationSite(0, template, copy.deepcopy(shipped.protonationStates[template]))
        assignMacrostates([site], table)
        partitions[template] = [s.macrostate for s in site.protonationStates]
    assert partitions["AS4"] == [(), ("default",), ("default",), ("default",), ("default",)]
    assert partitions["HIP"] == [("HD1", "HE2"), ("HD1",), ("HE2",)]
    assert sorted(partitions["LYS"]) == [(), ("default",)]  # one of the amine's protons is the one that goes


def test_assign_macrostates_leaves_unknown_residue_unlabeled():
    # A residue absent from the pKa map stays unlabeled -> the move base falls back to pc.
    site = TitrationSite(
        residueIndex=0, residueName="ZZZ",
        protonationStates=[
            ProtonationState(atoms=[_proton("HX", 0.0)], protonCount=0),
            ProtonationState(atoms=[_proton("HX", 0.4)], protonCount=1),
        ],
        currentState=0,
    )
    assignMacrostates([site], _PKA_MAP)
    assert all(s.macrostate is None for s in site.protonationStates)


# ---------------------------------------------------------------------------
# protonationBias: the per-proton semi-grand-canonical acceptance term
#
#   bias = sum_i nu_i [ kT ln10 (pH - pKa_i) + Delta G_ref_i ]  over toggling protons.
#
# Written per titratable proton (the CpHMD acceptance criterion), so a HID<->HIE
# tautomerization (net Delta n = 0) keeps the pKa/reference DIFFERENCE between its two
# channels, while a degenerate carboxylate syn<->anti swap (same pKa) cancels to zero.
# ---------------------------------------------------------------------------

_RT = u.MOLAR_GAS_CONSTANT_R * (298.15 * u.kelvin)


def _pstate(charges, protonCount):
    """A ProtonationState from a {atom_name: charge} mapping."""
    return ProtonationState(
        atoms=[Atom(name, 0, NonBondedParams(charge, 1.0, 0.0)) for name, charge in charges.items()],
        protonCount=protonCount,
    )


def test_toggling_protons_identifies_added_and_removed():
    hid = _pstate({"HD1": 0.4, "HE2": 0.0}, 1)
    hie = _pstate({"HD1": 0.0, "HE2": 0.4}, 1)
    assert _toggling_protons(hid, hie) == [("HD1", -1), ("HE2", 1)]   # HD1 removed, HE2 added


def test_a_heavy_atom_without_charge_in_one_state_is_no_proton():
    # A force field may give a carbon a charge of exactly zero in one of the states. Taken for a
    # proton, it was asked a pKa and a reference energy for, and doubled the bias of the move.
    from protonica.calibration import identifyTransformations
    from protonica.titration_data import _toggling_names
    without = _pstate({"OD1": -0.8, "CG": 0.0, "HD11": 0.0}, 0)
    with_one = _pstate({"OD1": -0.6, "CG": 0.3, "HD11": 0.3}, 1)
    site = TitrationSite(residueIndex=0, residueName="AS4", protonationStates=[without, with_one], currentState=0)
    assert _toggling_protons(without, with_one) == [("HD11", 1)]
    assert _toggling_names(site) == site.getTitratableHydrogens() == ["HD11"]
    assert identifyTransformations(site, ["default"])[0].toggling == ("HD11",)


def test_protonation_bias_single_deprotonation():
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0,
                         protonationStates=[_pstate({"HD11": 0.4}, 1), _pstate({"HD11": 0.0}, 0)])
    pka = {"residues": {"AS4": {"default": 3.9}}}
    gref = {"residues": {"AS4": {"default": 0.0}}}
    bias = protonationBias(Proposal(sites=[0], oldStates=[0], newStates=[1]),
                            [site], pka, gref, pH=7.0, rtEnergy=_RT)
    # nu = -1 (proton removed): bias = -kT ln10 (pH - pKa)
    assert float(bias / _RT) == pytest.approx(-math.log(10) * (7.0 - 3.9))


def test_protonation_bias_histidine_tautomerization_keeps_pka_difference():
    site = TitrationSite(residueIndex=0, residueName="HIP", currentState=1, protonationStates=[
        _pstate({"HD1": 0.4, "HE2": 0.4}, 2),   # HIP
        _pstate({"HD1": 0.4, "HE2": 0.0}, 1),   # HID
        _pstate({"HD1": 0.0, "HE2": 0.4}, 1),   # HIE
    ])
    pka = {"residues": {"HIP": {"HD1": 6.5, "HE2": 7.1}}}
    gref = {"residues": {"HIP": {"HD1": 0.0, "HE2": 0.0}}}
    bias = protonationBias(Proposal(sites=[0], oldStates=[1], newStates=[2]),   # HID -> HIE
                            [site], pka, gref, pH=7.0, rtEnergy=_RT)
    # nu_HD1 = -1, nu_HE2 = +1  ->  -(pH-6.5) + (pH-7.1) = 6.5 - 7.1  (pH cancels)
    assert float(bias / _RT) == pytest.approx(math.log(10) * (6.5 - 7.1))
    assert abs(float(bias / _RT)) > 1e-6      # NOT zero -- the fix over the old total-Delta-n code


def test_protonation_bias_degenerate_tautomer_cancels():
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0, protonationStates=[
        _pstate({"HD11": 0.4, "HD21": 0.0}, 1),   # proton on OD1
        _pstate({"HD11": 0.0, "HD21": 0.4}, 1),   # proton on OD2 (same pKa)
    ])
    pka = {"residues": {"AS4": {"default": 3.9}}}
    gref = {"residues": {"AS4": {"default": 0.0}}}
    bias = protonationBias(Proposal(sites=[0], oldStates=[0], newStates=[1]),
                            [site], pka, gref, pH=7.0, rtEnergy=_RT)
    assert float(bias / _RT) == pytest.approx(0.0, abs=1e-12)


def test_protonation_bias_reference_energy_isolated_at_pH_equals_pKa():
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0,
                         protonationStates=[_pstate({"HD11": 0.4}, 1), _pstate({"HD11": 0.0}, 0)])
    pka = {"residues": {"AS4": {"default": 3.9}}}
    gref = {"residues": {"AS4": {"default": 5.0}}}       # kJ/mol
    # At pH = pKa the pKa term vanishes, isolating the reference term: nu * Delta G_ref = -5.0.
    bias = protonationBias(Proposal(sites=[0], oldStates=[0], newStates=[1]),
                            [site], pka, gref, pH=3.9, rtEnergy=_RT)
    assert bias.value_in_unit(u.kilojoule_per_mole) == pytest.approx(-5.0)


def test_protonation_bias_takes_the_protons_own_value_before_the_default_of_its_residue():
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0, protonationStates=[
        _pstate({"HD11": 0.0, "HD21": 0.0}, 0), _pstate({"HD11": 0.4, "HD21": 0.0}, 1),
        _pstate({"HD11": 0.0, "HD21": 0.4}, 1)])
    pka = {"residues": {"AS4": {"default": 3.9, "HD21": 5.2}}}
    gref = {"residues": {"AS4": {"default": 5.0, "HD21": -2.0}}}         # kJ/mol
    rt = _RT.value_in_unit(u.kilojoule_per_mole)
    for state, own_pka, energy in ((1, 3.9, 5.0), (2, 5.2, -2.0)):
        bias = protonationBias(Proposal(sites=[0], oldStates=[0], newStates=[state]),
                                [site], pka, gref, pH=7.0, rtEnergy=_RT)
        assert bias.value_in_unit(u.kilojoule_per_mole) == pytest.approx(
            math.log(10) * rt * (7.0 - own_pka) + energy)


def test_protonation_bias_raises_without_reference_energy():
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0,
                         protonationStates=[_pstate({"HD11": 0.4}, 1), _pstate({"HD11": 0.0}, 0)])
    pka = {"residues": {"AS4": {"default": 3.9}}}
    gref = {"residues": {}}                               # AS4 missing
    with pytest.raises(ValueError):
        protonationBias(Proposal(sites=[0], oldStates=[0], newStates=[1]),
                         [site], pka, gref, pH=7.0, rtEnergy=_RT)


def test_protonation_bias_skips_unchanged_site_in_pair():
    # A 2-site proposal where the second site does NOT change (old == new): its `continue`
    # branch must contribute nothing, so the bias equals the single changed-site (AS4) term
    # alone. Teeth: without the guard, the unchanged site would fall through to _toggling_protons
    # on identical states (empty) and spuriously raise "No titratable proton toggles".
    as4 = TitrationSite(residueIndex=0, residueName="AS4", currentState=0,
                        protonationStates=[_pstate({"HD11": 0.4}, 1), _pstate({"HD11": 0.0}, 0)])
    lys = TitrationSite(residueIndex=1, residueName="LYS", currentState=1,
                        protonationStates=[_pstate({"HZ1": 0.0}, 0), _pstate({"HZ1": 0.4}, 1)])
    pka = {"residues": {"AS4": {"default": 3.9}, "LYS": {"default": 10.5}}}
    gref = {"residues": {"AS4": {"default": 0.0}, "LYS": {"default": 0.0}}}
    prop = Proposal(sites=[0, 1], oldStates=[0, 1], newStates=[1, 1])   # AS4 0->1; LYS 1->1 (stay)
    bias = protonationBias(prop, [as4, lys], pka, gref, pH=7.0, rtEnergy=_RT)
    # Only AS4 contributes: proton removed (nu = -1) -> -kT ln10 (pH - pKa).
    assert float(bias / _RT) == pytest.approx(-math.log(10) * (7.0 - 3.9))


def test_protonation_bias_raises_when_changed_site_has_no_toggling_proton():
    # A state change (old != new) between two microstates with IDENTICAL proton charges has no
    # toggling proton: the semi-grand term is undefined and must raise, not silently add zero.
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0,
                         protonationStates=[_pstate({"HD11": 0.4}, 1), _pstate({"HD11": 0.4}, 1)])
    pka = {"residues": {"AS4": {"default": 3.9}}}
    gref = {"residues": {"AS4": {"default": 0.0}}}
    with pytest.raises(ValueError, match="No titratable proton toggles"):
        protonationBias(Proposal(sites=[0], oldStates=[0], newStates=[1]),
                         [site], pka, gref, pH=7.0, rtEnergy=_RT)


def test_protonation_bias_raises_without_pka():
    # A toggling proton whose residue has no pKa (and no default) must raise -- the pKa carries
    # the proton's standard chemical potential, so the criterion cannot be assembled without it.
    # (Complements test_protonation_bias_raises_without_reference_energy, the gref-missing branch.)
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0,
                         protonationStates=[_pstate({"HD11": 0.4}, 1), _pstate({"HD11": 0.0}, 0)])
    pka = {"residues": {}}                               # AS4 missing -> no pKa, no default
    gref = {"residues": {"AS4": {"default": 0.0}}}
    with pytest.raises(ValueError, match="No pKa defined"):
        protonationBias(Proposal(sites=[0], oldStates=[0], newStates=[1]),
                         [site], pka, gref, pH=7.0, rtEnergy=_RT)


def test_the_manager_takes_a_table_and_nothing_else_for_one(dummy_simulation):
    # CpHSimulation makes a table of a path; the manager, constructed directly, takes the table.
    from protonica.titration import TitrationManager
    with pytest.raises(TypeError, match="referenceEnergies must be a ReferenceEnergies or None, got dict"):
        TitrationManager(dummy_simulation,
                         referenceEnergies={"metadata": {"units": "kJ/mol"}, "residues": {}})
    table = ReferenceEnergies({"ASP": 2.5})
    manager = TitrationManager(dummy_simulation, referenceEnergies=table)
    assert manager.referenceEnergies == table and manager.referenceEnergies is not table


def test_the_manager_finds_the_table_of_a_simulation_that_gives_it_none(dummy_simulation):
    # The simulation finds its table before it touches its System and hands it over. A manager
    # that is made directly and given none finds it the same way, from the simulation's sites,
    # its water and its engine, and there is none for sites made by hand.
    from protonica.titration import TitrationManager
    from protonica.tests._one_water import underALatticeSum
    from protonica.tests.test_hybrid import _compound_beside_a_water
    system, topology, _positions, sites = _compound_beside_a_water("CYS")
    sim = CpHSimulation(topology, underALatticeSum(system), createCpHMDIntegrator(), sites,
                        platform=Platform.getPlatformByName("Reference"))
    bundled = ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json")
    assert sim.titration.referenceEnergies == bundled
    manager = TitrationManager(sim)
    assert manager.referenceEnergies == bundled
    assert manager.referenceEnergies is not sim.titration.referenceEnergies
    assert not hasattr(manager, "referenceModel") and not hasattr(manager, "forcefieldWater")
    with pytest.raises(ValueError, match=r"No table of reference energies was found for this simulation: the "
                                         r"force field of its titration sites is not one that a table is bundled "
                                         r"for \(states made by hand"):
        TitrationManager(dummy_simulation)


def test_assign_macrostates_partial_resolution_leaves_none():
    # HIP with both HD1 and HE2 toggling, but the pKa map defines only HD1 (no HE2, no default):
    # any state carrying HE2 is unresolved -> macrostate None; the HD1-only tautomer resolves.
    site = TitrationSite(residueIndex=0, residueName="HIP", currentState=0, protonationStates=[
        ProtonationState(atoms=[_proton("HD1", 0.4), _proton("HE2", 0.4)], protonCount=2),   # HIP
        ProtonationState(atoms=[_proton("HD1", 0.4), _proton("HE2", 0.0)], protonCount=1),   # HID
        ProtonationState(atoms=[_proton("HD1", 0.0), _proton("HE2", 0.4)], protonCount=1),   # HIE
    ])
    assignMacrostates([site], {"residues": {"HIP": {"HD1": 6.5}}})
    labels = [s.macrostate for s in site.protonationStates]
    assert labels[0] is None          # HIP carries HE2 (no pKa) -> unresolved
    assert labels[1] == ("HD1",)      # HID carries only HD1 -> resolved
    assert labels[2] is None          # HIE carries HE2 -> unresolved
    # an entry without a value is no pKa either
    assignMacrostates([site], {"residues": {"HIP": {"HD1": 6.5, "HE2": None}}})
    assert [s.macrostate for s in site.protonationStates] == [None, ("HD1",), None]


# ---------------------------------------------------------------------------
# _acceptMove: the assembled criterion  log P = -W/RT - bias/RT + (logQRev - logQFwd)
#
# The transition-matrix DB tests validate a test-LOCAL kernel; these exercise the SHIPPING
# _acceptMove, giving the work sign and the log_q terms real teeth (a dropped/flipped sign
# would otherwise pass the whole suite).
# ---------------------------------------------------------------------------

def _accept_sim(pH):
    """Topology-less CpHSimulation with one AS4 site (HD11 toggles); enough for _acceptMove."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0, protonationStates=[
        _pstate({"OD1": -0.8, "HD11": 0.0}, 0),
        _pstate({"OD1": -0.5, "HD11": 0.4}, 1),
    ])
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                        platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    sim.pH = pH
    # Pin dG_ref = 0 for the site so these acceptance-mechanics tests isolate the work sign and the
    # log_q terms: the site's dG_ref is otherwise a constant bias, and the shipped calibrated default
    # (AS4 ~ -155 kJ/mol) would swamp the terms under test. (protonationBias itself is exercised
    # against real dG_ref elsewhere.)
    sim.setReferenceEnergy("AS4", 0.0)
    return sim


def test_acceptMove_accepts_deterministically_when_favorable():
    sim = _accept_sim(pH=7.0)
    # Deprotonation at pH 7 >> pKa 3.9 is favorable; a strongly negative work makes log_accept >> 0.
    proposal = Proposal(sites=[0], oldStates=[1], newStates=[0])
    assert sim.titration._acceptMove(proposal, -100.0 * u.kilojoule_per_mole) is True


def test_acceptMove_work_sign_controls_acceptance():
    sim = _accept_sim(pH=3.9)                             # pH = pKa -> deprotonation bias = 0
    proposal = Proposal(sites=[0], oldStates=[1], newStates=[0])
    sim.random.seed(0)
    assert sim.titration._acceptMove(proposal, +50.0 * u.kilojoule_per_mole) is False   # dissipative
    assert sim.titration._acceptMove(proposal, -50.0 * u.kilojoule_per_mole) is True    # favorable


def test_acceptMove_matches_independent_log_accept():
    sim = _accept_sim(pH=5.0)
    proposal = Proposal(sites=[0], oldStates=[0], newStates=[1])
    work = 8.0 * u.kilojoule_per_mole
    rt = sim._RT()
    bias = protonationBias(proposal, sim._titration_data.titrationSites,
                            sim.titration.pKaMap, sim.getReferenceEnergies().asDict(), 5.0, rt)
    expected = float(-(work / rt) - (bias / rt))         # log_q = 0
    sim.random.seed(777)                                  # the simulation's own generator decides
    draw = math.log(sim.random.random())
    sim.random.seed(777)
    result = sim.titration._acceptMove(proposal, work)
    assert result == (expected >= 0.0 or draw < expected)


def test_acceptMove_uses_log_q_terms():
    sim = _accept_sim(pH=3.9)                             # deprotonation bias = 0 at pH = pKa
    base = dict(sites=[0], oldStates=[1], newStates=[0])
    sim.random.seed(0)
    # logQRev - logQFwd = +10 lifts a work=15 move (log_accept ~ -6 without it) to acceptance;
    # dropping the term would reject -> teeth.
    assert sim.titration._acceptMove(
        Proposal(**base, logQFwd=0.0, logQRev=10.0), 15.0 * u.kilojoule_per_mole) is True
    # logQRev - logQFwd = -10 rejects a work=0 move; dropping the term would accept -> teeth.
    assert sim.titration._acceptMove(
        Proposal(**base, logQFwd=10.0, logQRev=0.0), 0.0 * u.kilojoule_per_mole) is False


def test_protonation_bias_pair_transfer_across_two_residues():
    # A 2-site transfer: AS4 donates (nu=-1), LYS accepts (nu=+1). The pH cancels (net Delta n = 0),
    # leaving the pKa difference -- verifies the per-site summation in protonationBias.
    as4 = TitrationSite(residueIndex=0, residueName="AS4", currentState=1, protonationStates=[
        _pstate({"OD1": -0.8, "HD11": 0.0}, 0), _pstate({"OD1": -0.5, "HD11": 0.4}, 1)])
    lys = TitrationSite(residueIndex=1, residueName="LYS", currentState=0, protonationStates=[
        _pstate({"NZ": -0.3, "HZ1": 0.0}, 0), _pstate({"NZ": -0.1, "HZ1": 0.4}, 1)])
    pka = {"residues": {"AS4": {"default": 3.9}, "LYS": {"default": 10.5}}}
    gref = {"residues": {"AS4": {"default": 0.0}, "LYS": {"default": 0.0}}}
    prop = Proposal(sites=[0, 1], oldStates=[1, 0], newStates=[0, 1])   # AS4 1->0, LYS 0->1
    bias = protonationBias(prop, [as4, lys], pka, gref, pH=7.0, rtEnergy=_RT)
    assert float(bias / _RT) == pytest.approx(math.log(10) * (3.9 - 10.5))   # pH cancels


# ---------------------------------------------------------------------------
# _run_proposal: accept advances / reject restores (charges AND positions), over LIVE NCMC
# ---------------------------------------------------------------------------

def _live_sim(pH):
    """A real AS4 site (indices 0,1) + water, with a Context, for driving _run_proposal live."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(3):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)
    top = app.Topology()
    chain = top.addChain()
    res = top.addResidue("AS4", chain)
    top.addAtom("OD1", app.element.oxygen, res)
    top.addAtom("HD11", app.element.hydrogen, res)
    hoh = top.addResidue("HOH", chain)
    top.addAtom("O", app.element.oxygen, hoh)
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0, protonationStates=[
        ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.8, 0.3, 0.5)),
                                Atom("HD11", 1, NonBondedParams(0.0, 0.3, 0.5))], protonCount=0),
        ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.5, 0.3, 0.5)),
                                Atom("HD11", 1, NonBondedParams(0.4, 0.3, 0.5))], protonCount=1),
    ])
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site],
                        platform=Platform.getPlatformByName("Reference"), moveSet=MoveSet(pairProbability=0.0),
                        referenceEnergies=ReferenceEnergies())
    sim.pH = pH
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 3)
    return sim


def _hd11_charge(sim):
    """
    HD11's *effective* charge in the context now (base + offsets).

    Under parameter offsets the live protonation state lives in the global parameters, not in the
    force's base parameters (``getParticleParameters`` stays at the reference state), so a switch
    is observed through the effective charge rather than by reading the base charge back.
    """
    return effective_charge(sim.nonbondedForce, sim.context, 1)


def test_run_proposal_accept_advances_state_and_charges(monkeypatch):
    sim = _live_sim(pH=7.0)
    tm = sim.titration
    monkeypatch.setattr(tm, "_acceptMove", lambda proposal, work, log_correction=0.0: True)
    assert sim.protonation.getStateVector() == [0]
    tm._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    assert sim.protonation.getStateVector() == [1]                  # bookkeeping advanced
    assert _hd11_charge(sim) == pytest.approx(0.4)                  # Context holds protonated charge


def test_run_proposal_reject_restores_state_and_charges(monkeypatch):
    sim = _live_sim(pH=7.0)
    tm = sim.titration
    monkeypatch.setattr(tm, "_acceptMove", lambda proposal, work, log_correction=0.0: False)
    tm._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    assert sim.protonation.getStateVector() == [0]                  # reverted
    # NCMC set HD11 to 0.4 mid-switch; the authoritative reject must restore the 0.0 dummy charge.
    assert _hd11_charge(sim) == pytest.approx(0.0)


def test_run_proposal_reject_reverses_velocities_through_driver(monkeypatch):
    # The reject path must apply the Nilmeier-Chodera momentum flip through the full TitrationManager
    # driver -- not only the isolated NCMCMove (covered in test_ncmc.py). The structural integrator is
    # a leapfrog one (v0 half a step behind x0), so the flip is its time reversal -(v0 + dt F(x0)/m),
    # with the forces of the old state. Capture v0 and F(x0), force a reject, and compare.
    sim = _live_sim(pH=7.0)
    tm = sim.titration
    assert tm.ncmcMove.rejectionVelocities == "reverse"           # the default protocol under test
    state = sim.context.getState(getVelocities=True, getForces=True)
    v0 = state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    f0 = state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    system = sim.context.getSystem()
    mass = np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles())])
    dt = sim.integrator.getIntegrator(0).getStepSize().value_in_unit(u.picosecond)
    monkeypatch.setattr(tm, "_acceptMove", lambda proposal, work, log_correction=0.0: False)
    tm._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    v1 = sim.context.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
        u.nanometer / u.picosecond)
    np.testing.assert_allclose(v1, -(np.asarray(v0) + dt * f0 / mass[:, None]), rtol=1e-6, atol=1e-9)
    assert not np.allclose(v1, -np.asarray(v0))


def test_ncmc_driver_threads_through_to_the_move():
    """A custom NCMCDriver passed to CpHSimulation reaches the NCMCMove; None keeps the default."""
    from protonica.ncmc import NCMCDriver, PropagationKernel

    def _sim(**kwargs):
        system = mm.System()
        nb = mm.NonbondedForce()
        for _ in range(2):
            system.addParticle(12.0)
            nb.addParticle(0.0, 0.3, 0.5)
        system.addForce(nb)
        site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0, protonationStates=[
            _pstate({"OD1": -0.8, "HD11": 0.0}, 0),
            _pstate({"OD1": -0.5, "HD11": 0.4}, 1),
        ])
        return CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                             platform=Platform.getPlatformByName("Reference"),
                             referenceEnergies=ReferenceEnergies(), **kwargs)

    # Default (no driver) uses NCMCDriver() defaults: 400 perturbation steps x 50 propagation steps.
    default_driver = _sim().titration.ncmcMove.driver
    assert default_driver.numSegments == 400
    assert default_driver.propagationKernel.stepsPerSegment == 50

    # A configured driver threads CpHSimulation -> TitrationManager -> NCMCMove unchanged.
    driver = NCMCDriver(numSegments=7, propagationKernel=PropagationKernel(stepsPerSegment=4))
    assert _sim(engine=NCMCEngine(driver=driver)).titration.ncmcMove.driver is driver

    # The scalar shortcuts build the driver: perturbationSteps -> numSegments and
    # propagationSteps -> stepsPerSegment, each overriding only its own field.
    scaled = _sim(engine=NCMCEngine(perturbationSteps=7, propagationSteps=4)).titration.ncmcMove.driver
    assert (scaled.numSegments, scaled.propagationKernel.stepsPerSegment) == (7, 4)
    one_count = _sim(engine=NCMCEngine(perturbationSteps=7)).titration.ncmcMove.driver
    assert one_count.propagationKernel.stepsPerSegment == 50
    assert _sim(engine=NCMCEngine(propagationSteps=4)).titration.ncmcMove.driver.numSegments == 400

    # A full driver and the scalar shortcuts are mutually exclusive.
    with pytest.raises(ValueError):
        _sim(engine=NCMCEngine(driver=driver, perturbationSteps=7))

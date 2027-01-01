"""
Unit tests for protonica.titration, the layer that drives the Monte Carlo moves.

They cover the labeling of macrostates, the per-proton protonationBias and the full _acceptMove
criterion, including the sign of the work, the log_q terms and the deterministic and stochastic
branches. They also cover the accept/reject bookkeeping of _run_proposal, the guard against null
moves and the structure of the sweep.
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
    # 4 particles: 1 titratable site x 2 atoms, with 2 protonation states.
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
    # runNCMCStage reads the positions from the context for the pairing by geometry. The context
    # therefore needs coordinates, although the default sweep of this fixture ignores them.
    sim.context.setPositions([mm.Vec3(0.0, 0.0, 0.0), mm.Vec3(0.1, 0.0, 0.0),
                              mm.Vec3(0.2, 0.0, 0.0), mm.Vec3(0.3, 0.0, 0.0)] * u.nanometer)
    return sim


def test_null_proposal_keeps_state(dummy_simulation):
    sim = dummy_simulation
    tm = sim.titration

    # A null proposal (new == old) does nothing and returns False. Without the guard, it would run
    # an NCMC switch with zero work and then be accepted, because protonationBias skips an unchanged
    # site and log_accept is 0. The test expects False, so it fails if the guard is removed.
    before = sim.protonation.getStateVector()
    assert tm._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[0])) is False
    assert sim.protonation.getStateVector() == before


def _stub_sim(n_sites):
    """Return a CpHSimulation without a topology, with n_sites sites of non-titrating names, to test
    the sweep."""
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


def test_ncmc_stage_visits_every_site_once(monkeypatch):
    # Three sites, and the stub moves each swept site to state 1. The returned vector must then be
    # [1, 1, 1], which is a known target and not just a second reading. A missed site would leave a
    # 0.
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
    assert vector == [1, 1, 1]                      # the result of the sweep contains all three changes


# ---------------------------------------------------------------------------
# Counting of moves and TitrationStatistics
# ---------------------------------------------------------------------------

def test_null_proposal_is_not_counted_as_an_attempt(dummy_simulation):
    # A null proposal returns before the acceptance test. It must not count in the acceptance
    # statistics, or every such move would lower the rate.
    tm = dummy_simulation.titration
    assert (tm.numAttempts, tm.numAccepted) == (0, 0)
    tm._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[0]))
    assert (tm.numAttempts, tm.numAccepted) == (0, 0)


def test_attempt_counters_track_accept_and_reject_and_reset(dummy_simulation, monkeypatch):
    # The acceptance decision is forced, so only the counting is tested. An accepted move increases
    # both counters and a rejected move only numAttempts.
    tm = dummy_simulation.titration

    monkeypatch.setattr(tm, "_acceptMove", lambda proposal, work, log_correction=0.0: True)
    tm._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[1]))   # accept, state 0 to 1
    assert (tm.numAttempts, tm.numAccepted) == (1, 1)

    monkeypatch.setattr(tm, "_acceptMove", lambda proposal, work, log_correction=0.0: False)
    tm._run_proposal(Proposal(sites=[0], oldStates=[1], newStates=[0]))   # reject, state 1 to 0
    assert (tm.numAttempts, tm.numAccepted) == (2, 1)
    assert tm.getTitrationStatistics() == TitrationStatistics(numAttempts=2, numSwitches=2, numAccepted=1)

    tm.resetTitrationStatistics()
    assert tm.getTitrationStatistics() == TitrationStatistics()


def test_two_site_moves_are_counted_separately(monkeypatch):
    sim = _stub_sim(2)
    tm = sim.titration
    there, back = Proposal(sites=[0, 1], oldStates=[0, 0], newStates=[1, 1]), Proposal(sites=[0, 1], oldStates=[1, 1], newStates=[0, 0])
    for proposal, accepted, counts in ((there, True, (1, 1, 1, 1, 1)), (back, False, (2, 2, 1, 2, 1)),
                                       (Proposal(sites=[0], oldStates=[1], newStates=[0]), True, (3, 3, 2, 2, 1))):
        monkeypatch.setattr(tm, "_acceptMove", lambda proposal, work, log_correction=0.0: accepted)
        assert tm._run_proposal(proposal) is accepted
        assert tm.getTitrationStatistics() == TitrationStatistics(*counts)
    # A move that the pre-screen stops before its switch.
    sim.pH = 7.0
    monkeypatch.setattr(tm, "prescreen", types.SimpleNamespace(inherentBiasKT=lambda *_: 0.0, logStage1=lambda _: (-1e9, 0.0)))
    assert tm._run_proposal(there) is False
    assert tm.getTitrationStatistics() == TitrationStatistics(4, 3, 2, 3, 1)
    tm.resetTitrationStatistics()
    assert tm.getTitrationStatistics() == TitrationStatistics()


def test_statistics_rates_match_counts():
    statistics = TitrationStatistics(numAttempts=40, numSwitches=10, numAccepted=4)
    assert statistics.acceptanceRate == pytest.approx(0.1)
    assert statistics.switchAcceptanceRate == pytest.approx(0.4)
    assert statistics.prescreenRate == pytest.approx(0.75)
    # The pre-screen stopped every move, so no switch was run and there is no acceptance rate to
    # report.
    stopped = TitrationStatistics(numAttempts=3)
    assert (stopped.acceptanceRate, stopped.prescreenRate) == (0.0, 1.0)
    assert math.isnan(stopped.switchAcceptanceRate)
    none = TitrationStatistics()
    assert all(math.isnan(rate) for rate in (none.acceptanceRate, none.switchAcceptanceRate, none.prescreenRate))


@pytest.mark.parametrize("counts, line", [
    ((0, 0, 0), "no titration move attempted"),
    ((2000, 2000, 412), "412 of 2000 titration moves accepted (20.6 %)"),
    ((2000, 500, 412), "412 of 2000 titration moves accepted (20.6 %), 500 switches run, 82.4 % of them accepted"),
    ((20, 0, 0), "0 of 20 titration moves accepted (0.0 %), 0 switches run"),
    ((2000, 2000, 412, 40, 3), "412 of 2000 titration moves accepted (20.6 %), 3 of 40 proton transfers"),
    ((2000, 500, 412, 40, 3), "412 of 2000 titration moves accepted (20.6 %), 3 of 40 proton transfers, 500 switches run, 82.4 % of them accepted"),
])
def test_statistics_print_as_one_line(counts, line):
    assert str(TitrationStatistics(*counts)) == line


# ---------------------------------------------------------------------------
# assignMacrostates: labels for macrostates from the channel signature
#
# The macrostate of a microstate is the sorted tuple of the channels of its titratable protons. The
# channel of a proton is the entry that its pKa is read from, which is its own name or "default".
# SingleSiteMove merges states with the same signature, because their representation is degenerate.
# Distinct tautomers get distinct signatures. Only the entries in the pKa data of a residue decide
# which states are one form, not the values in them.
# ---------------------------------------------------------------------------

_PKA_MAP = {"residues": {"AS4": {"default": 3.9}, "HIP": {"HD1": 6.5, "HE2": 7.1}}}


def _proton(name, charge):
    return Atom(name, None, NonBondedParams(charge, 1.0, 0.0))


def test_assign_macrostates_collapses_carboxylate_placements():
    # AS4: deprotonated, and two protonated placements (OD1 / OD2) with the same pKa.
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
    assert labels[1] == labels[2] == ("default",)  # both placements are one macrostate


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
    assert labels[0] == ("HD1", "HE2")            # HIP has both protons
    assert labels[1] == ("HD1",)                  # HID and HIE are distinct macrostates,
    assert labels[2] == ("HE2",)                  # each named by the proton that it keeps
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
def test_grouping_depends_on_pka_entries_not_values(hd1, he2):
    # Two channels with the same pKa are still two tautomers. If states were grouped by the pKa
    # values, HID and HIE would be one macrostate when their values are equal. Each would then lose
    # a factor of two against HIP, because the moves do not correct the degeneracy inside a
    # macrostate. A pKa would then change its meaning, from that of a single channel to that of the
    # whole residue, just because two numbers are equal.
    from protonica.moves import _macrostate_groups
    site = _histidine()
    assignMacrostates([site], {"residues": {"HIP": {"HD1": hd1, "HE2": he2}}})
    assert [s.macrostate for s in site.protonationStates] == [("HD1", "HE2"), ("HD1",), ("HE2",)]
    assert sorted(_macrostate_groups(site).values()) == [[0], [1], [2]]


def test_proton_without_own_pka_joins_default_channel():
    # A proton with its own entry forms a channel that is separate from the default one. The entries
    # decide the grouping, whatever their values are.
    site = _histidine()
    assignMacrostates([site], {"residues": {"HIP": {"default": 6.8}}})
    assert [s.macrostate for s in site.protonationStates] == [("default", "default"), ("default",), ("default",)]
    assignMacrostates([site], {"residues": {"HIP": {"default": 6.8, "HE2": 6.8}}})
    assert [s.macrostate for s in site.protonationStates] == [("HE2", "default"), ("default",), ("HE2",)]


def test_bundled_residues_keep_expected_grouping():
    # Grouping by the pKa entries and grouping by the pKa values give the same result for every
    # residue template of the two bundled force fields. No residue in pKa.json has two entries with
    # the same value.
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
    assert seen == 65 and annotated == 57                   # the eight without a pKa are nucleic acid residues
    # The three kinds of partition, written out.
    shipped = CpHForceField("amber10-constph.xml")
    partitions = {}
    for template in ("AS4", "HIP", "LYS"):
        site = TitrationSite(0, template, copy.deepcopy(shipped.protonationStates[template]))
        assignMacrostates([site], table)
        partitions[template] = [s.macrostate for s in site.protonationStates]
    assert partitions["AS4"] == [(), ("default",), ("default",), ("default",), ("default",)]
    assert partitions["HIP"] == [("HD1", "HE2"), ("HD1",), ("HE2",)]
    assert sorted(partitions["LYS"]) == [(), ("default",)]  # only one of the protons of the amine is removed


def test_assign_macrostates_leaves_unknown_residue_unlabeled():
    # A residue that is not in the pKa data gets no label, and the moves then group it by proton
    # count.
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
# protonationBias: the acceptance term of each proton in the semi-grand-canonical ensemble
#
#   bias = sum_i nu_i [ kT ln10 (pH - pKa_i) + Delta G_ref_i ]  over toggling protons.
#
# The bias is a sum over titratable protons, as in the CpHMD acceptance criterion. A tautomerization
# between HID and HIE (net Delta n = 0) therefore keeps the pKa and reference differences between
# the two channels. A swap between the syn and anti forms of a degenerate carboxylate has the same
# pKa, so it cancels to zero.
# ---------------------------------------------------------------------------

_RT = u.MOLAR_GAS_CONSTANT_R * (298.15 * u.kelvin)


def _pstate(charges, protonCount):
    """Return a ProtonationState from a {atom_name: charge} mapping."""
    return ProtonationState(
        atoms=[Atom(name, 0, NonBondedParams(charge, 1.0, 0.0)) for name, charge in charges.items()],
        protonCount=protonCount,
    )


def test_toggling_protons_identifies_added_and_removed():
    hid = _pstate({"HD1": 0.4, "HE2": 0.0}, 1)
    hie = _pstate({"HD1": 0.0, "HE2": 0.4}, 1)
    assert _toggling_protons(hid, hie) == [("HD1", -1), ("HE2", 1)]   # HD1 removed, HE2 added


def test_uncharged_heavy_atom_is_not_treated_as_proton():
    # A force field may give a carbon a charge of exactly zero in one of the states. The carbon must
    # not be taken for a proton. That would require a pKa and a reference energy for it and would
    # double the bias of the move.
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
    # the proton is removed (nu = -1), so bias = -kT ln10 (pH - pKa)
    assert float(bias / _RT) == pytest.approx(-math.log(10) * (7.0 - 3.9))


def test_protonation_bias_histidine_tautomerization_keeps_pka_difference():
    site = TitrationSite(residueIndex=0, residueName="HIP", currentState=1, protonationStates=[
        _pstate({"HD1": 0.4, "HE2": 0.4}, 2),   # HIP
        _pstate({"HD1": 0.4, "HE2": 0.0}, 1),   # HID
        _pstate({"HD1": 0.0, "HE2": 0.4}, 1),   # HIE
    ])
    pka = {"residues": {"HIP": {"HD1": 6.5, "HE2": 7.1}}}
    gref = {"residues": {"HIP": {"HD1": 0.0, "HE2": 0.0}}}
    bias = protonationBias(Proposal(sites=[0], oldStates=[1], newStates=[2]),   # from HID to HIE
                            [site], pka, gref, pH=7.0, rtEnergy=_RT)
    # nu_HD1 = -1 and nu_HE2 = +1, so -(pH-6.5) + (pH-7.1) = 6.5 - 7.1 and the pH cancels
    assert float(bias / _RT) == pytest.approx(math.log(10) * (6.5 - 7.1))
    assert abs(float(bias / _RT)) > 1e-6      # not zero, although the total Delta n is zero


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
    # At pH = pKa the pKa term vanishes, which leaves the reference term nu * Delta G_ref = -5.0.
    bias = protonationBias(Proposal(sites=[0], oldStates=[0], newStates=[1]),
                            [site], pka, gref, pH=3.9, rtEnergy=_RT)
    assert bias.value_in_unit(u.kilojoule_per_mole) == pytest.approx(-5.0)


def test_protonation_bias_prefers_proton_value_over_default():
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
    # A two-site proposal in which the second site does not change (old == new). It must contribute
    # nothing, so the bias is the term of the changed AS4 site alone. Without the ``continue`` for
    # unchanged sites, _toggling_protons would get identical states and raise "No titratable proton
    # toggles".
    as4 = TitrationSite(residueIndex=0, residueName="AS4", currentState=0,
                        protonationStates=[_pstate({"HD11": 0.4}, 1), _pstate({"HD11": 0.0}, 0)])
    lys = TitrationSite(residueIndex=1, residueName="LYS", currentState=1,
                        protonationStates=[_pstate({"HZ1": 0.0}, 0), _pstate({"HZ1": 0.4}, 1)])
    pka = {"residues": {"AS4": {"default": 3.9}, "LYS": {"default": 10.5}}}
    gref = {"residues": {"AS4": {"default": 0.0}, "LYS": {"default": 0.0}}}
    prop = Proposal(sites=[0, 1], oldStates=[0, 1], newStates=[1, 1])   # AS4 goes from 0 to 1, and LYS stays at 1
    bias = protonationBias(prop, [as4, lys], pka, gref, pH=7.0, rtEnergy=_RT)
    # Only AS4 contributes. A proton is removed (nu = -1), so the bias is -kT ln10 (pH - pKa).
    assert float(bias / _RT) == pytest.approx(-math.log(10) * (7.0 - 3.9))


def test_protonation_bias_raises_when_changed_site_has_no_toggling_proton():
    # A change between two microstates with identical proton charges toggles no titratable proton.
    # The semi-grand term is then undefined, so an error must be raised instead of adding zero.
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0,
                         protonationStates=[_pstate({"HD11": 0.4}, 1), _pstate({"HD11": 0.4}, 1)])
    pka = {"residues": {"AS4": {"default": 3.9}}}
    gref = {"residues": {"AS4": {"default": 0.0}}}
    with pytest.raises(ValueError, match="No titratable proton toggles"):
        protonationBias(Proposal(sites=[0], oldStates=[0], newStates=[1]),
                         [site], pka, gref, pH=7.0, rtEnergy=_RT)


def test_protonation_bias_raises_without_pka():
    # A toggling proton whose residue has no pKa and no default must raise an error. The pKa gives
    # the standard chemical potential of the proton, so the criterion cannot be computed without it.
    # This complements test_protonation_bias_raises_without_reference_energy, which covers a missing
    # gref.
    site = TitrationSite(residueIndex=0, residueName="AS4", currentState=0,
                         protonationStates=[_pstate({"HD11": 0.4}, 1), _pstate({"HD11": 0.0}, 0)])
    pka = {"residues": {}}                               # AS4 is missing, with neither pKa nor default
    gref = {"residues": {"AS4": {"default": 0.0}}}
    with pytest.raises(ValueError, match="There is no pKa for"):
        protonationBias(Proposal(sites=[0], oldStates=[0], newStates=[1]),
                         [site], pka, gref, pH=7.0, rtEnergy=_RT)


def test_manager_accepts_only_reference_energy_table(dummy_simulation):
    # CpHSimulation loads a table from a path, but a manager that is constructed directly takes the
    # table itself.
    from protonica.titration import TitrationManager
    with pytest.raises(TypeError, match="referenceEnergies must be a ReferenceEnergies or None, got dict"):
        TitrationManager(dummy_simulation,
                         referenceEnergies={"metadata": {"units": "kJ/mol"}, "residues": {}})
    table = ReferenceEnergies({"ASP": 2.5})
    manager = TitrationManager(dummy_simulation, referenceEnergies=table)
    assert manager.referenceEnergies == table and manager.referenceEnergies is not table


def test_manager_finds_table_when_given_none(dummy_simulation):
    # The simulation finds its table before it changes its System and passes it on. A manager that
    # is constructed directly without a table finds it in the same way, from the sites, water and
    # engine of the simulation. No table is found for sites made by hand.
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
    with pytest.raises(ValueError, match=r"No table of reference energies was found for this simulation, because no table is bundled for the "
                                         r"force field of its titration sites \(states without a"):
        TitrationManager(dummy_simulation)


def test_assign_macrostates_partial_resolution_leaves_none():
    # HIP toggles HD1 and HE2, but the pKa data define only HD1, with no HE2 and no default. Every
    # state with HE2 is therefore unresolved (macrostate None). The tautomer with only HD1 is
    # resolved.
    site = TitrationSite(residueIndex=0, residueName="HIP", currentState=0, protonationStates=[
        ProtonationState(atoms=[_proton("HD1", 0.4), _proton("HE2", 0.4)], protonCount=2),   # HIP
        ProtonationState(atoms=[_proton("HD1", 0.4), _proton("HE2", 0.0)], protonCount=1),   # HID
        ProtonationState(atoms=[_proton("HD1", 0.0), _proton("HE2", 0.4)], protonCount=1),   # HIE
    ])
    assignMacrostates([site], {"residues": {"HIP": {"HD1": 6.5}}})
    labels = [s.macrostate for s in site.protonationStates]
    assert labels[0] is None          # HIP has HE2, which has no pKa, so it is unresolved
    assert labels[1] == ("HD1",)      # HID has only HD1, so it is resolved
    assert labels[2] is None          # HIE has HE2, so it is unresolved
    # an entry without a value does not count as a pKa
    assignMacrostates([site], {"residues": {"HIP": {"HD1": 6.5, "HE2": None}}})
    assert [s.macrostate for s in site.protonationStates] == [None, ("HD1",), None]


# ---------------------------------------------------------------------------
# _acceptMove: the full criterion log P = -W/RT - bias/RT + (logQRev - logQFwd)
#
# The transition-matrix balance tests check a kernel that is defined in the tests. These tests check
# the _acceptMove of the package. A dropped or flipped sign of the work or of the log_q terms would
# otherwise pass the whole test suite.
# ---------------------------------------------------------------------------

def _accept_sim(pH):
    """Return a CpHSimulation without a topology and with one AS4 site (HD11 toggles), for
    _acceptMove."""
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
    # dG_ref of the site is set to 0, so these tests isolate the sign of the work and the log_q
    # terms. Otherwise dG_ref is a constant bias, and the shipped calibrated default (AS4 about -155
    # kJ/mol) would hide the terms under test. Other tests check protonationBias with real values of
    # dG_ref.
    sim.setReferenceEnergy("AS4", 0.0)
    return sim


def test_accept_move_always_accepts_favorable_move():
    sim = _accept_sim(pH=7.0)
    # Deprotonation at pH 7, far above the pKa of 3.9, is favorable. A strongly negative work makes
    # log_accept much larger than 0.
    proposal = Proposal(sites=[0], oldStates=[1], newStates=[0])
    assert sim.titration._acceptMove(proposal, -100.0 * u.kilojoule_per_mole) is True


def test_accept_move_depends_on_sign_of_work():
    sim = _accept_sim(pH=3.9)                             # at pH = pKa the deprotonation bias is 0
    proposal = Proposal(sites=[0], oldStates=[1], newStates=[0])
    sim.random.seed(0)
    assert sim.titration._acceptMove(proposal, +50.0 * u.kilojoule_per_mole) is False   # dissipative
    assert sim.titration._acceptMove(proposal, -50.0 * u.kilojoule_per_mole) is True    # favorable


def test_accept_move_matches_independent_calculation():
    sim = _accept_sim(pH=5.0)
    proposal = Proposal(sites=[0], oldStates=[0], newStates=[1])
    work = 8.0 * u.kilojoule_per_mole
    rt = sim._RT()
    bias = protonationBias(proposal, sim._titration_data.titrationSites,
                            sim.titration.pKaMap, sim.getReferenceEnergies().asDict(), 5.0, rt)
    expected = float(-(work / rt) - (bias / rt))         # log_q = 0
    sim.random.seed(777)                                  # the generator of the simulation decides
    draw = math.log(sim.random.random())
    sim.random.seed(777)
    result = sim.titration._acceptMove(proposal, work)
    assert result == (expected >= 0.0 or draw < expected)


def test_accept_move_uses_log_q_terms():
    sim = _accept_sim(pH=3.9)                             # at pH = pKa the deprotonation bias is 0
    base = dict(sites=[0], oldStates=[1], newStates=[0])
    sim.random.seed(0)
    # logQRev - logQFwd = +10 makes a move with work=15 pass, which has log_accept of about -6
    # without it. Without this term the move would be rejected.
    assert sim.titration._acceptMove(
        Proposal(**base, logQFwd=0.0, logQRev=10.0), 15.0 * u.kilojoule_per_mole) is True
    # logQRev - logQFwd = -10 rejects a move with work=0, which would be accepted without this term.
    assert sim.titration._acceptMove(
        Proposal(**base, logQFwd=10.0, logQRev=0.0), 0.0 * u.kilojoule_per_mole) is False


def test_protonation_bias_pair_transfer_across_two_residues():
    # A transfer between two sites: AS4 donates (nu=-1) and LYS accepts (nu=+1). The net Delta n is
    # 0, so the pH cancels and the pKa difference remains. This checks the sum over sites in
    # protonationBias.
    as4 = TitrationSite(residueIndex=0, residueName="AS4", currentState=1, protonationStates=[
        _pstate({"OD1": -0.8, "HD11": 0.0}, 0), _pstate({"OD1": -0.5, "HD11": 0.4}, 1)])
    lys = TitrationSite(residueIndex=1, residueName="LYS", currentState=0, protonationStates=[
        _pstate({"NZ": -0.3, "HZ1": 0.0}, 0), _pstate({"NZ": -0.1, "HZ1": 0.4}, 1)])
    pka = {"residues": {"AS4": {"default": 3.9}, "LYS": {"default": 10.5}}}
    gref = {"residues": {"AS4": {"default": 0.0}, "LYS": {"default": 0.0}}}
    prop = Proposal(sites=[0, 1], oldStates=[1, 0], newStates=[0, 1])   # AS4 goes from 1 to 0 and LYS from 0 to 1
    bias = protonationBias(prop, [as4, lys], pka, gref, pH=7.0, rtEnergy=_RT)
    assert float(bias / _RT) == pytest.approx(math.log(10) * (3.9 - 10.5))   # pH cancels


# ---------------------------------------------------------------------------
# _run_proposal with a live NCMC switch: acceptance advances, rejection restores charges and
# positions
# ---------------------------------------------------------------------------

def _live_sim(pH):
    """Return a simulation with a real AS4 site (indices 0, 1), water and a Context, to run
    _run_proposal."""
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
    Return the effective charge of HD11 in the context (base charge plus offsets).

    With parameter offsets, the current protonation state is stored in global parameters. The base
    parameters of the force (``getParticleParameters``) stay at the reference state. A switch is
    therefore seen in the effective charge and not in the base charge.
    """
    return effective_charge(sim.nonbondedForce, sim.context, 1)


def test_run_proposal_accept_advances_state_and_charges(monkeypatch):
    sim = _live_sim(pH=7.0)
    tm = sim.titration
    monkeypatch.setattr(tm, "_acceptMove", lambda proposal, work, log_correction=0.0: True)
    assert sim.protonation.getStateVector() == [0]
    tm._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    assert sim.protonation.getStateVector() == [1]                  # the bookkeeping is updated
    assert _hd11_charge(sim) == pytest.approx(0.4)                  # the Context has the protonated charge


def test_run_proposal_reject_restores_state_and_charges(monkeypatch):
    sim = _live_sim(pH=7.0)
    tm = sim.titration
    monkeypatch.setattr(tm, "_acceptMove", lambda proposal, work, log_correction=0.0: False)
    tm._run_proposal(Proposal(sites=[0], oldStates=[0], newStates=[1]))
    assert sim.protonation.getStateVector() == [0]                  # reverted
    # NCMC set HD11 to 0.4 during the switch. The rejection must restore the dummy charge of 0.0.
    assert _hd11_charge(sim) == pytest.approx(0.0)


def test_run_proposal_reject_reverses_velocities_through_driver(monkeypatch):
    # A rejection must apply the Nilmeier-Chodera momentum flip through the whole TitrationManager,
    # not only in NCMCMove alone, which test_ncmc.py covers. The structural integrator is a leapfrog
    # integrator, with v0 half a step behind x0. The flip is its time reversal -(v0 + dt F(x0)/m),
    # with the forces of the old state. The test records v0 and F(x0), forces a rejection and
    # compares.
    sim = _live_sim(pH=7.0)
    tm = sim.titration
    assert tm.ncmcMove.rejectionVelocities == "reverse"           # the default protocol is tested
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


def test_custom_ncmc_driver_reaches_the_move():
    """A custom NCMCDriver given to CpHSimulation reaches the NCMCMove, and None keeps the default."""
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

    # Without a driver, the NCMCDriver() defaults are used: 400 perturbation steps with 50
    # propagation steps.
    default_driver = _sim().titration.ncmcMove.driver
    assert default_driver.numSegments == 400
    assert default_driver.propagationKernel.stepsPerSegment == 50

    # A configured driver is passed unchanged from CpHSimulation through TitrationManager to
    # NCMCMove.
    driver = NCMCDriver(numSegments=7, propagationKernel=PropagationKernel(stepsPerSegment=4))
    assert _sim(engine=NCMCEngine(driver=driver)).titration.ncmcMove.driver is driver

    # The scalar arguments build the driver: perturbationSteps sets numSegments and propagationSteps
    # sets stepsPerSegment. Each one changes only its own field.
    scaled = _sim(engine=NCMCEngine(perturbationSteps=7, propagationSteps=4)).titration.ncmcMove.driver
    assert (scaled.numSegments, scaled.propagationKernel.stepsPerSegment) == (7, 4)
    one_count = _sim(engine=NCMCEngine(perturbationSteps=7)).titration.ncmcMove.driver
    assert one_count.propagationKernel.stepsPerSegment == 50
    assert _sim(engine=NCMCEngine(propagationSteps=4)).titration.ncmcMove.driver.numSegments == 400

    # A full driver cannot be combined with the scalar arguments.
    with pytest.raises(ValueError):
        _sim(engine=NCMCEngine(driver=driver, perturbationSteps=7))

"""
Tests for protonica.calibration -- the reference-energy calibration machinery.

The deterministic pieces are exercised here: the Bennett acceptance-ratio estimator (against
analytic offset-Gaussian work), the channel/state-pair identification (single-pKa sites and
histidine's two channels referenced to the fully protonated form), the finite-size
correction, the self-consistent refine step, the table a calibration returns and its labels, and
the charging-free-energy plumbing end-to-end on a fixed configuration (where the free energy is exactly the energy
difference). The actual solvated-residue Delta G_ref values need converged explicit-solvent
MD and are not computed here.
"""
import math
import os
import re
import types
import warnings

import numpy as np
import pytest
import openmm as mm
from openmm import Platform, app, unit as u

from protonica.cphforcefield import CpHForceField
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.hybrid import HybridGBEngine
from protonica.ncmc import NCMCEngine
from protonica.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite, modelPKas
from protonica.calibration import (
    CalibrationProtocol,
    ChannelCalibration,
    MacrostateReference,
    MbarChargingResult,
    bar,
    boltzmannCombineReferenceEnergies,
    boxOffset,
    buildSolvatedModelCompound,
    calibrateReferenceEnergies,
    calibrateSite,
    carboxylateSymmetryReport,
    channelChargingFreeEnergy,
    channelEdges,
    channelMicrostates,
    chargingFreeEnergy,
    chargingFreeEnergyMBAR,
    combineChannel,
    discoverModelCompounds,
    identifyTransformations,
    macrostateChargingFreeEnergy,
    mbar,
    mbarOverlaps,
    mbarWeights,
    refineReferenceEnergy,
    titratableProtonName,
    titrationFraction,
)
from protonica.calibration._box import _boxOfRun
from protonica.calibration._compounds import _adviceOnWater, _equilibrateAndPin
from protonica.calibration._estimators import (_blockResample, _changeToSolution, _integrated_autocorr_time, _logmeanexp,
                                               _window_delta)
from protonica.calibration._validation import _validate_and_refine
from protonica.analysis import TitrationCurves
from protonica.io import loadLog
from protonica.moves import Proposal
from protonica.referenceenergies import WATER_DENSITIES, ReferenceEnergies
from protonica.reporters import FrameLogReporter, ProtonationReporter
from protonica.titration import assignMacrostates, protonationBias
from ._amber_inputs import amber_input
from ._site_changes import changeStates

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_XML = os.path.join(_ROOT, "protonica", "data", "amber10-constph.xml")


# ---------------------------------------------------------------------------
# BAR estimator
# ---------------------------------------------------------------------------

def test_bar_recovers_known_delta_f_from_gaussian_work():
    # Crooks-consistent Gaussian work: forward ~ N(dF + s^2/2, s^2), reverse ~ N(-dF + s^2/2,
    # s^2). BAR must recover dF (in reduced units) -- this also pins the sign convention.
    rng = np.random.default_rng(20260713)
    dF, s = 2.0, 1.0
    w_f = rng.normal(dF + 0.5 * s * s, s, size=8000)
    w_r = rng.normal(-dF + 0.5 * s * s, s, size=8000)

    estimate, std = bar(w_f, w_r, numBootstrap=100, rng=rng)
    assert estimate == pytest.approx(dF, abs=0.1)
    assert 0.0 < std < 0.1


def test_bar_symmetric_distributions_give_zero():
    rng = np.random.default_rng(1)
    w = rng.normal(0.5, 1.0, size=4000)         # identical forward/reverse -> dF = 0
    estimate, _ = bar(w, w, numBootstrap=0)
    assert estimate == pytest.approx(0.0, abs=0.05)


def test_bar_deterministic_work_returns_the_work_value():
    # Zero-variance work (single deterministic sample each way): dF is exactly the work.
    estimate, _ = bar([3.5], [-3.5], numBootstrap=0)
    assert estimate == pytest.approx(3.5, abs=1e-6)


def test_bar_forward_only_falls_back_to_zwanzig():
    # A window sampled on only one side (no reverse work) must fall back to Zwanzig FEP from A:
    # dF = -ln <exp(-w_f)>. Realistic when a lambda endpoint yields no reverse samples.
    w = np.array([1.0, 2.0, 0.5, 1.5])
    estimate, std = bar(w, [], numBootstrap=0)
    assert math.isnan(std)
    assert estimate == pytest.approx(-math.log(float(np.mean(np.exp(-w)))))


def test_bar_weighs_the_two_sides_by_their_numbers_of_samples():
    # Every sample of one side against a few of the other: the equation has ln(n_f/n_r) in it, and
    # without that the estimate would be off by half of it, 2.3 here.
    rng = np.random.default_rng(11)
    dF, s = 2.0, 1.0
    w_f = rng.normal(dF + 0.5 * s * s, s, size=100000)
    w_r = rng.normal(-dF + 0.5 * s * s, s, size=1000)
    assert bar(w_f, w_r)[0] == pytest.approx(dF, abs=0.03)
    assert bar(w_r, w_f)[0] == pytest.approx(-dF, abs=0.03)


def test_bar_of_work_that_is_not_a_number_is_not_a_number(recwarn):
    # (It was -1000, the edge of the bracket of the search.)
    for forward, reverse in (([1.0, math.nan], [0.5]), ([1.0], [math.nan, 0.5])):
        assert all(math.isnan(value) for value in bar(forward, reverse, numBootstrap=5))
    assert not recwarn.list


def test_bar_tells_of_states_that_do_not_overlap(recwarn):
    # Every work 60 to 80 kT either way: each value between solves the equation, for the samples as
    # for every resample of them, so what comes out is 0.0 +/- 0.0.
    rng = np.random.default_rng(3)
    apart = rng.uniform(60.0, 80.0, 40)
    assert bar(apart, apart, numBootstrap=10, rng=rng) == (0.0, 0.0)
    (told,) = recwarn.list
    assert told.category is RuntimeWarning and told.filename == __file__
    assert re.search(r"The two states hardly overlap \([\d.e-]+, on a scale from 0 to 1\)", str(told.message))
    recwarn.clear()
    bar(rng.normal(0.5, 1.0, 50), rng.normal(0.5, 1.0, 50), numBootstrap=10, rng=rng)
    assert not recwarn.list


def test_bar_has_no_error_for_one_sample_a_side():
    # Every resample of one sample is that sample, and the spread of their estimates is zero.
    assert math.isnan(bar([1.0], [0.0], numBootstrap=20)[1])
    assert bar([1.0, 2.0], [0.0], numBootstrap=20, rng=np.random.default_rng(1))[1] > 0.0


def test_bar_reverse_only_falls_back_to_zwanzig():
    # Only reverse work available: dF = +ln <exp(-w_r)> (Zwanzig from B).
    w = np.array([1.0, 2.0, 0.5, 1.5])
    estimate, _ = bar([], w, numBootstrap=0)
    assert estimate == pytest.approx(math.log(float(np.mean(np.exp(-w)))))


def test_bar_no_samples_returns_nan():
    estimate, std = bar([], [], numBootstrap=0)
    assert math.isnan(estimate) and math.isnan(std)


def test_logmeanexp_matches_definition_and_is_shift_stable():
    assert _logmeanexp(np.array([])) == float("-inf")            # empty -> -inf
    vals = np.array([0.0, math.log(3.0)])                        # mean(exp) = (1 + 3)/2 = 2
    assert _logmeanexp(vals) == pytest.approx(math.log(2.0))
    # the max-subtraction keeps it finite/accurate under a large additive shift
    assert _logmeanexp(vals + 1000.0) == pytest.approx(1000.0 + math.log(2.0))


# ---------------------------------------------------------------------------
# Transformation identification
# ---------------------------------------------------------------------------

def _atom(name, index, charge):
    return Atom(name, index, NonBondedParams(charge, 0.1, 0.0))


def _single_proton_site():
    # LYS-like: state 0 protonated (HZ1 on), state 1 deprotonated (HZ1 off).
    return TitrationSite(
        residueIndex=0, residueName="LYS", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[_atom("NZ", 0, -0.3), _atom("HZ1", 1, 0.34)], protonCount=1),
            ProtonationState(atoms=[_atom("NZ", 0, -0.8), _atom("HZ1", 1, 0.0)], protonCount=0),
        ],
    )


def _histidine_site():
    # HIP (both on) / HID (HD1 on, HE2 off) / HIE (HD1 off, HE2 on).
    return TitrationSite(
        residueIndex=0, residueName="HIP", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[_atom("ND1", 0, -0.4), _atom("HD1", 1, 0.39),
                                    _atom("NE2", 2, -0.4), _atom("HE2", 3, 0.39)], protonCount=2),
            ProtonationState(atoms=[_atom("ND1", 0, -0.4), _atom("HD1", 1, 0.36),
                                    _atom("NE2", 2, -0.5), _atom("HE2", 3, 0.0)], protonCount=1),
            ProtonationState(atoms=[_atom("ND1", 0, -0.5), _atom("HD1", 1, 0.0),
                                    _atom("NE2", 2, -0.4), _atom("HE2", 3, 0.33)], protonCount=1),
        ],
    )


def test_identify_transformations_single_pka_channel():
    site = _single_proton_site()
    (transform,) = identifyTransformations(site, ["default"])
    assert transform.key == "default"
    assert transform.protonatedState == 0        # HZ1 on
    assert transform.deprotonatedState == 1       # HZ1 off
    assert transform.toggling == ("HZ1",)


def test_identify_transformations_histidine_references_fully_protonated():
    site = _histidine_site()
    transforms = {t.key: t for t in identifyTransformations(site, ["HD1", "HE2"])}
    # Every channel is referenced to HIP (state 0), removing exactly one proton.
    assert transforms["HD1"].protonatedState == 0
    assert transforms["HD1"].deprotonatedState == 2      # HIP -> HIE removes HD1
    assert transforms["HD1"].toggling == ("HD1",)
    assert transforms["HE2"].protonatedState == 0
    assert transforms["HE2"].deprotonatedState == 1      # HIP -> HID removes HE2
    assert transforms["HE2"].toggling == ("HE2",)


def test_identify_transformations_unresolvable_channel_raises():
    site = _single_proton_site()
    with pytest.raises(ValueError):
        identifyTransformations(site, ["HZ9"])   # no state removes a proton named HZ9


def test_a_key_that_stands_for_no_one_proton_is_refused_before_anything_is_sampled(monkeypatch):
    import types
    import protonica.calibration._charging as calibration
    for name in ("channelChargingFreeEnergy", "hybridMacrostateFreeEnergy"):
        monkeypatch.setattr(calibration, name, lambda *_arguments, **_settings: pytest.fail("sampled"))
    protons = ("HA1", "HA2")
    diprotic = TitrationSite(residueIndex=0, residueName="DIP", currentState=0, protonationStates=[
        ProtonationState(atoms=[_atom(n, i, 0.4 if n in on else 0.0) for i, n in enumerate(protons)],
                         protonCount=len(on)) for on in (protons, protons[:1], protons[1:], ())])
    for site, keys, message in (
            # one placement of a carboxylic acid's proton, where the acid is counted in another: from
            # that state to itself, which is a free energy of zero and a fraction of one half
            (_carboxylate_site(), ["HD12"], r"The fully protonated state of residue AS4 \(state 1\) does not hold "
                                            r"'HD12'.*one channel \('default'\)"),
            # a value for the rest beside one by name: the rest is not what the states with the fewest
            # protons lack
            (_histidine_site(), ["HE2", "default"], r"HIP has values by name beside it \('HE2'\)\. Give each"),
            # a good key before a wrong one
            (_histidine_site(), ["HE2", "HZ9"], r"'HZ9' is not a titratable proton of residue HIP"),
            # one value for two protons that leave one after the other
            (diprotic, ["default"], r"residue that loses one proton; DIP loses 2\. Give each of its protons")):
        with pytest.raises(ValueError, match=message):
            identifyTransformations(site, keys)
        with pytest.raises(ValueError, match=message):
            calibrateSite(types.SimpleNamespace(titrationSites=[site], engine=None), CalibrationProtocol(), keys=keys)
    assert [t.deprotonatedState for t in identifyTransformations(diprotic, protons)] == [2, 1]
    assert identifyTransformations(_carboxylate_site(), ["HD11"])[0].deprotonatedState == 0


# ---------------------------------------------------------------------------
# Refine, JSON output
# ---------------------------------------------------------------------------

def test_refine_reference_energy_direction_and_fixed_point():
    T = 298.15 * u.kelvin
    rt = (u.MOLAR_GAS_CONSTANT_R * T).value_in_unit(u.kilojoule_per_mole)
    # Already balanced -> no change.
    assert refineReferenceEnergy(5.0, 0.5, T) == pytest.approx(5.0)
    # Over-protonated (f > 0.5) -> increase Delta G_ref (disfavor A- more).
    up = refineReferenceEnergy(5.0, 0.6, T)
    assert up > 5.0
    assert up == pytest.approx(5.0 + rt * math.log(0.6 / 0.4), rel=1e-12)
    # Under-protonated -> decrease.
    assert refineReferenceEnergy(5.0, 0.4, T) < 5.0
    with pytest.raises(ValueError):
        refineReferenceEnergy(5.0, 0.0, T)


def test_discover_model_compounds_finds_the_six(tmp_path):
    compounds = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    assert set(compounds) == {"ASP", "CYS", "GLU", "HIS", "LYS", "TYR"}
    assert all(path.endswith("-NME.pdb") for path in compounds.values())

    # Custom directory + no matches -> empty (does not raise).
    (tmp_path / "ACE-XYZ-NME.pdb").write_text("")
    assert set(discoverModelCompounds(str(tmp_path))) == {"XYZ"}


# ---------------------------------------------------------------------------
# Charging free energy end-to-end on a fixed configuration
# ---------------------------------------------------------------------------

def _toy_charge_sim(q_prot=(0.5, -0.5), q_deprot=(0.0, 0.0), r=0.3, currentState=0):
    """Two point charges (NoCutoff Coulomb, no LJ), one titratable site with a charged
    (protonated) and a discharged (deprotonated) state, on the Reference platform."""
    system = mm.System()
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.1, 0.0)                       # epsilon 0 -> pure Coulomb
    system.addForce(nb)

    site = TitrationSite(
        residueIndex=0, residueName="AS4", currentState=currentState,
        protonationStates=[
            ProtonationState(atoms=[_atom("A", 0, q_prot[0]), _atom("B", 1, q_prot[1])], protonCount=1),
            ProtonationState(atoms=[_atom("A", 0, q_deprot[0]), _atom("B", 1, q_deprot[1])], protonCount=0),
        ],
    )
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                        platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(r, 0, 0)] * u.nanometer)
    return sim, nb


def _direct_energy_difference(sim, nb):
    """U(state 1) - U(state 0) of the first site at the current fixed configuration, via its globals."""
    lambdas = sim._lambdas
    saved = {name: sim.context.getParameter(name) for name in lambdas.siteNames(0)}

    def energy(state):
        lambdas.setState(sim.context, 0, state)
        return sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    diff = energy(1) - energy(0)
    for name, value in saved.items():                        # put the site back as it was found
        sim.context.setParameter(name, value)
    return diff


def _fixed_config_protocol():
    # No MD: sample the fixed initial configuration once per window, so the charging free
    # energy is exactly the (telescoping) energy difference between the endpoints.
    return CalibrationProtocol(numWindows=6, equilibrationSteps=0, productionSteps=1,
                               sampleInterval=0, numBootstrap=0)


def _result_delta_g(result):
    """Delta G from either estimator: chargingFreeEnergy returns a tuple, the MBAR one a result."""
    return result[0] if isinstance(result, tuple) else result.deltaG


def test_charging_free_energy_recovers_energy_difference_on_fixed_config():
    sim, nb = _toy_charge_sim(q_prot=(0.5, -0.5), q_deprot=(0.0, 0.0), r=0.3)
    expected = _direct_energy_difference(sim, nb)          # +0.25 * k / r > 0
    assert expected > 0.0

    deltaG, _ = chargingFreeEnergy(sim, 0, 1, _fixed_config_protocol())
    assert deltaG == pytest.approx(expected, abs=1e-3)


def test_charging_free_energy_restores_context_charges():
    sim, nb = _toy_charge_sim()
    q_before = nb.getParticleParameters(0)[0].value_in_unit(u.elementary_charge)
    chargingFreeEnergy(sim, 0, 1, _fixed_config_protocol())
    q_after = nb.getParticleParameters(0)[0].value_in_unit(u.elementary_charge)
    assert q_after == pytest.approx(q_before)              # snapshot/restore left it untouched


@pytest.mark.parametrize("estimator", [chargingFreeEnergy, chargingFreeEnergyMBAR])
def test_charging_windows_correct_from_a_non_reference_state(estimator):
    # The windows drive the charging path through the site's globals, every one of which is
    # written per call, so a simulation sitting in any state other than the reference -- what
    # a run or a preset state vector leaves behind -- must give the same free energy and be
    # handed back as it arrived.
    reference, _ = _toy_charge_sim(q_prot=(0.5, -0.5), q_deprot=(0.0, 0.0), r=0.3)
    expected = _result_delta_g(estimator(reference, 0, 1, _fixed_config_protocol()))

    sim, _ = _toy_charge_sim(q_prot=(0.5, -0.5), q_deprot=(0.0, 0.0), r=0.3, currentState=1)
    globalName = sim._lambdas.globalName(0, 1)
    assert sim.context.getParameter(globalName) == pytest.approx(1.0)   # genuinely non-reference

    got = _result_delta_g(estimator(sim, 0, 1, _fixed_config_protocol()))

    assert got == pytest.approx(expected, abs=1e-3)
    # ...and the site is left exactly as it was found.
    assert sim.context.getParameter(globalName) == pytest.approx(1.0)


def test_calibrate_site_orchestrates_default_channel():
    sim, nb = _toy_charge_sim(q_prot=(0.6, -0.6), q_deprot=(0.0, 0.0), r=0.35)
    expected = _direct_energy_difference(sim, nb)

    result = calibrateSite(sim, _fixed_config_protocol(), keys=["default"])
    assert set(result) == {"default"}
    deltaG, _ = result["default"]
    assert deltaG == pytest.approx(expected, abs=1e-3)


def test_calibrate_site_default_channel_combines_microstates_not_single_rotamer():
    # Guards the multi-microstate routing: calibrateSite must send a multi-microstate "default"
    # channel through the macrostate combiner (channelMicrostates + macrostateChargingFreeEnergy).
    # Under the degeneracy-free (log-MEAN-exp) convention two identical protonated microstates
    # combine to exactly the single-microstate value -- the check here is that the combiner ran
    # over BOTH states (their two independent estimates average, so the combined value matches
    # either one within its noise) rather than any +kT ln 2 appearing.
    sim, _nb = _degenerate_microstate_sim(r=0.3)
    protocol = _fixed_config_protocol()
    single = macrostateChargingFreeEnergy(sim, [0], 2, protocol).deltaG

    dg, _std = calibrateSite(sim, protocol, keys=["default"])["default"]
    assert dg == pytest.approx(single, abs=1e-2)   # degeneracy-free: equals the microstate value


# ---------------------------------------------------------------------------
# End-to-end: build a real solvated model compound and run the estimator
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_build_solvated_model_compound_and_calibrate():
    # The whole runnable pipeline on a real explicit-solvent box (Reference platform, tiny
    # unconverged protocol): build ACE-CYS-NME -> solvate (PME) -> minimize -> charging FE.
    cphFF = CpHForceField(_XML)
    sim = buildSolvatedModelCompound(
        amber_input("CYS"), cphFF,
        extraForcefieldFiles=["tip3p.xml"],
        padding=1.2, nonbondedCutoff=1.0, minimizeIterations=25,
    )
    assert sim.titrationSites[0].residueName == "CYS"
    assert sim.system.getNumParticles() > 100          # actually solvated

    protocol = CalibrationProtocol(numWindows=3, equilibrationSteps=2, productionSteps=4,
                                   sampleInterval=2, numBootstrap=0)
    result = calibrateSite(sim, protocol)
    assert set(result) == {"default"}
    deltaG, _ = result["default"]
    assert math.isfinite(deltaG)
    volume = sim.context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3)
    assert result["default"].volumeMean == pytest.approx(volume)                 # (there is no barostat)


@pytest.mark.slow
def test_calibrate_reference_energies_driver_end_to_end(tmp_path):
    # The top-level driver: from a data/pdbs structure straight to the table a simulation takes, by
    # the key of the built site. One residue (CYS) with a tiny protocol.
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    protocol = CalibrationProtocol(numWindows=3, equilibrationSteps=2, productionSteps=4,
                                   sampleInterval=2, numBootstrap=0)
    solvation = {"padding": 1.0, "nonbondedCutoff": 1.0, "minimizeIterations": 15}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)        # every label is found in the data
        # (at the density of the built box: this one is too small to shrink around its cutoff)
        table = calibrateReferenceEnergies({"CYS": pdbs["CYS"]}, forcefieldFiles=[_XML, "tip3p.xml"],
                                           protocol=protocol, pressure=None, solvation=solvation, verbose=False)
    assert isinstance(table, ReferenceEnergies)
    assert table.getResidues() == ["CYS"] and table.getChannels("CYS") == ["default"]
    cal = table.getChannelCalibration("CYS")
    assert isinstance(cal, ChannelCalibration)
    assert math.isfinite(cal.deltaG)
    assert cal.deltaGRefined is None                 # estimator-only (validate not set)
    assert table.getReferenceEnergy("CYS") == cal.value == cal.deltaG
    assert (table.forcefield, table.waterModel, table.model) == ("amber10", "tip3p", "charge_accumulation")
    assert (table.temperature, table.ionicStrength) == (298.15, 0.0)
    assert table.waterDensity is None                           # (see the_boxes_of_a_calibration below)

    # It goes to a file and to a simulation, which finds nothing in it to warn of.
    table.save(tmp_path / "mine.json")
    assert ReferenceEnergies.load(tmp_path / "mine.json") == table
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        simulation = buildSolvatedModelCompound(
            amber_input("CYS"), CpHForceField(_XML), extraForcefieldFiles=["tip3p.xml"],
            referenceEnergies=tmp_path / "mine.json", **solvation)
    assert simulation.getReferenceEnergy("CYS") == cal.value
    # Such a table is for boxes as addSolvent packs them, and there is no offset to give.
    with pytest.raises(ValueError, match="do not say how much water the boxes of their calibration held"):
        boxOffset(simulation)


@pytest.mark.slow
def test_calibrate_reference_energies_with_validation():
    # Both steps: the estimate, and the titration that refines it. Tiny protocol -> this checks the
    # wiring populates the table (not convergence).
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    protocol = CalibrationProtocol(numWindows=3, equilibrationSteps=2, productionSteps=4,
                                   sampleInterval=2, numBootstrap=0,
                                   validationIterations=6, validationMDSteps=5)
    table = calibrateReferenceEnergies(
        {"CYS": pdbs["CYS"]},
        forcefieldFiles=[_XML, "tip3p.xml"],
        protocol=protocol, pressure=None,
        validate=True, refineRounds=1,
        # Pin a cheap NCMC switch (the shipped default is the ~40 ps 400x50 protocol) so this
        # wiring test stays fast; it checks the fraction/refine plumbing, not acceptance.
        solvation={"padding": 1.0, "nonbondedCutoff": 1.0, "minimizeIterations": 15,
                   "engine": NCMCEngine(perturbationSteps=14, propagationSteps=10)},
        verbose=False,
    )
    cal = table.getChannelCalibration("CYS")
    assert math.isfinite(cal.deltaG)                                    # B
    assert cal.fractionProtonated is not None and 0.0 <= cal.fractionProtonated <= 1.0  # A
    # refined, unless the six samples were all in one form
    assert (cal.deltaGRefined is None) == (cal.fractionProtonated in (0.0, 1.0))
    assert cal.pKa == pytest.approx(8.5)                                 # CYS pKa
    assert table.getReferenceEnergy("CYS") == cal.value                  # the answer


def test_the_validation_run_is_dynamics_and_then_a_sweep_for_every_sample():
    # At a cadence of its own, whatever titrationInterval the simulation was built with: each
    # sample is validationMDSteps of dynamics and one sweep, and counts where the sweep left the
    # site.
    from protonica.tests.test_verbs import _simulation
    sim = _simulation(titrationInterval=7, pH=None)
    site = sim.titrationSites[0]
    transform = identifyTransformations(site, ["default"])[0]
    sweeps, held, sweep = [], [], sim.titration.runNCMCStage

    def recording(*args, **kwargs):
        sweeps.append(sim.currentStep)
        done = sweep(*args, **kwargs)
        held.append(site.currentState == transform.protonatedState)
        return done

    sim.titration.runNCMCStage = recording
    protocol = CalibrationProtocol(validationIterations=8, validationMDSteps=3)
    fraction = titrationFraction(sim, transform, 1.5, pH=4.0, protocol=protocol)
    assert sweeps == [3, 6, 9, 12, 15, 18, 21, 24] and sim.currentStep == 24
    assert fraction == sum(held) / 8
    assert sim.pH == 4.0 and sim.titrationInterval == 7
    assert sim.getReferenceEnergy("AS4") == 1.5


def test_the_validation_run_gives_the_context_a_state_set_by_hand_before_anything_runs():
    # Its loop is step() and titrate(), and step() alone would run the first dynamics in the state
    # the Context was left in. What every run does first is done here too, and before every sweep.
    from protonica.tests.test_verbs import _simulation
    sim = _simulation(titrationInterval=7, pH=None)
    site = sim.titrationSites[0]
    transform = identifyTransformations(site, ["default"])[0]
    site.currentState = 1                                  # by hand: the Context is not told
    assert sim.protonation.getContextStateVector() == [0]
    seen, step, sweep = [], sim.step, sim.titration.runNCMCStage

    def stepping(steps):
        seen.append(("step", sim.protonation.getContextStateVector(), sim.protonation.getStateVector()))
        return step(steps)

    def sweeping(*args, **kwargs):
        seen.append(("sweep", sim.protonation.getContextStateVector(), sim.protonation.getStateVector()))
        return sweep(*args, **kwargs)

    sim.step, sim.titration.runNCMCStage = stepping, sweeping
    titrationFraction(sim, transform, 1.5, pH=4.0,
                      protocol=CalibrationProtocol(validationIterations=3, validationMDSteps=2))
    assert [what for what, _, _ in seen] == ["step", "sweep"] * 3
    assert seen[0] == ("step", [1], [1])                   # the first dynamics, in the state that was set
    assert all(context == book for _, context, book in seen), seen


class _Titrated:
    """What the validation asks of a simulation. The states that its sweeps leave the site in are those
    that ``states(simulation)`` gives when the run begins."""

    def __init__(self, residue, states):
        forcefield = CpHForceField(_XML)
        self.titrationSites = [TitrationSite(residueIndex=0, residueName=residue, currentState=0,
                                             protonationStates=forcefield.getResidueStates(residue),
                                             family=forcefield.getResidueFamily(residue))]
        assignMacrostates(self.titrationSites, modelPKas())
        self.inForce, self.pH, self._states = {}, None, states

    def setReferenceEnergy(self, residue, value, proton=None):
        assert residue == self.titrationSites[0].referenceKey
        self.inForce[proton] = value

    def run(self, steps):
        assert steps == 0
        self._left = iter(self._states(self))

    def step(self, steps):
        pass

    def titrate(self):
        self.titrationSites[0].currentState = int(next(self._left))


#: what the reference energies of the histidine below are when they are right (kJ/mol)
_RIGHT = {"HD1": -79.9, "HE2": -66.6}


def _exact_histidine(samples):
    """A histidine that is found in each of its three states for the share of the samples that the
    acceptance of a move gives it: the bias with the values in force, and the work of a switch the
    free energy that the right values are."""
    rt = u.MOLAR_GAS_CONSTANT_R * (298.15 * u.kelvin)

    def states(simulation):
        logarithms = [0.0]                                                     # HIP, HID, HIE
        for state, removed in ((1, "HE2"), (2, "HD1")):
            move = Proposal(sites=[0], oldStates=[0], newStates=[state])
            bias = protonationBias(move, simulation.titrationSites, modelPKas(),
                                   {"residues": {"HIP": simulation.inForce}}, pH=simulation.pH, rtEnergy=rt)
            logarithms.append(-(_RIGHT[removed] * u.kilojoule_per_mole + bias) / rt)
        shares = np.exp(logarithms)
        return np.searchsorted(np.cumsum(shares / shares.sum()), (np.arange(samples) + 0.5) / samples)
    return _Titrated("HIP", states)


@pytest.mark.parametrize("order", [("HD1", "HE2"), ("HE2", "HD1")])
@pytest.mark.parametrize("off", [{"HD1": 0.0, "HE2": 0.0}, {"HD1": 3.0, "HE2": -2.0}], ids=["right", "off"])
def test_each_channel_of_a_histidine_is_refined_to_its_right_value(off, order):
    # At the pKa of one of its protons the other leaves as well: with the right values a histidine is
    # doubly protonated for 44 % of a run at pH 6.5 and for 17 % at pH 7.1. The channel is right when
    # its own two forms are found equally often, and a right value is not moved.
    samples = 20000
    simulation = _exact_histidine(samples)
    simulation.inForce.update({key: _RIGHT[key] + off[key] for key in _RIGHT})
    for key in order:
        transform, = identifyTransformations(simulation.titrationSites[0], [key])
        found = _validate_and_refine(
            simulation, transform, _RIGHT[key] + off[key], 0.1, modelPKas()["residues"]["HIP"][key],
            298.15 * u.kelvin, CalibrationProtocol(validationIterations=samples), 0, 2)
        assert found.deltaG == _RIGHT[key] + off[key]
        assert found.fractionProtonated == pytest.approx(0.5, abs=2e-3)
        assert found.value == found.deltaGRefined == pytest.approx(_RIGHT[key], abs=0.02)
        assert simulation.inForce[key] == found.value       # the other channel is titrated beside it
    assert simulation.pH == modelPKas()["residues"]["HIP"][order[1]]


@pytest.mark.parametrize("residue, key, states, fraction", [
    ("AS4", "default", [0, 1, 2, 3, 4], 0.8),              # each placement of the acid's proton
    ("HIP", "HD1", [0, 0, 0, 1, 1, 1, 1, 2], 3 / 4),       # HIP and HIE; HID is neither
    ("HIP", "HE2", [0, 0, 0, 1, 1, 1, 1, 2], 3 / 7),       # HIP and HID; HIE is neither
    ("HIP", "HD1", [1, 1, 1], math.nan),
])
def test_a_channel_is_judged_by_the_samples_in_its_own_two_forms(recwarn, residue, key, states, fraction):
    simulation = _Titrated(residue, lambda _simulation: states)
    transform, = identifyTransformations(simulation.titrationSites[0], [key])
    protocol = CalibrationProtocol(validationIterations=len(states))
    assert titrationFraction(simulation, transform, 2.0, pH=5.0, protocol=protocol) == \
        pytest.approx(fraction, nan_ok=True)
    assert simulation.inForce == {key: 2.0} and simulation.pH == 5.0
    # What was measured in neither form moves nothing, and what was is not moved when it is only asked for.
    # Each round goes on from the value of the one before it, at the temperature it is given.
    for rounds, kelvin in ((2, 298.15), (3, 350.0), (0, 298.15)):
        found = _validate_and_refine(simulation, transform, 2.0, 0.1, 5.0, kelvin * u.kelvin, protocol, 0, rounds)
        assert found.fractionProtonated == pytest.approx(fraction, nan_ok=True)
        rt = (u.MOLAR_GAS_CONSTANT_R * kelvin * u.kelvin).value_in_unit(u.kilojoule_per_mole)
        step = 0.0 if math.isnan(fraction) else rt * math.log(fraction / (1.0 - fraction))
        assert found.value == pytest.approx(2.0 + rounds * step) and simulation.inForce == {key: found.value}
        assert (found.deltaGRefined is None) == (rounds == 0 or math.isnan(fraction))
    assert bool(recwarn.list) == math.isnan(fraction)                         # (what: in the next test)


def test_the_transitions_of_a_titration_are_counted_between_the_two_forms_of_its_channel():
    # A histidine that has lost its other proton is in neither form of the channel: going there and back is no change of it. That of the last round counts.
    rounds = [[0, 2, 0, 2], [0, 1, 0, 2, 2, 1, 2, 0]]
    simulation = _Titrated("HIP", lambda _simulation: rounds.pop(0))
    transform, = identifyTransformations(simulation.titrationSites[0], ["HD1"])
    kept = {0, transform.deprotonatedState}
    expected = [state for state in rounds[1] if state in kept]
    found = _validate_and_refine(simulation, transform, 2.0, 0.1, 6.5, 298.15 * u.kelvin, CalibrationProtocol(validationIterations=4), 0, 1)
    assert found.numTransitions == (3 if transform.deprotonatedState == 2 else 0)
    protocol = CalibrationProtocol(validationIterations=8)
    found = _validate_and_refine(simulation, transform, 2.0, 0.1, 6.5, 298.15 * u.kelvin, protocol, 0, 0)
    assert found.numTransitions == sum(one != other for one, other in zip(expected, expected[1:])) and 0 < found.numTransitions < 8
    assert found.fractionProtonated == expected.count(0) / len(expected) and ChannelCalibration(1.0, 0.1).numTransitions is None


@pytest.mark.parametrize("count, told", [(0, " (UNDER-SAMPLED: 0 transitions)"), (29, " (UNDER-SAMPLED: 29 transitions)"), (30, "")])
def test_a_titration_with_few_transitions_is_told_as_that(monkeypatch, capsys, count, told):
    # The proton of a compound that accepted no move was "protonated 1.000 of the time", as if its reference energy were wrong.
    import protonica.calibration._tables as tables
    monkeypatch.setattr(tables, "_validate_and_refine", lambda *_arguments: ChannelCalibration(2.0, 0.1, 1.0, None, 8.5, count))
    _calibrated(monkeypatch, validate=True, verbose=True)
    assert f"CYS:default = 2.00 +/- 0.10 kJ/mol; 1.000 protonated at pH = pKa{told}\n" in capsys.readouterr().out


@pytest.mark.parametrize("files, box, sites", [((_XML, "tip3p.xml"), "tip3p", 3), (("ff19SB-constph.xml", "amber19/opc.xml"), "tip4pew", 4),
                                               ((_XML, "tip5p.xml"), "tip5p", 5)])
def test_the_box_is_filled_with_the_water_of_the_force_field(monkeypatch, files, box, sites):
    # (OPC was asked for by the name of another water, and without it the message was one of OpenMM's about extra particles.)
    from protonica.modeller import CpHModeller
    asked, fill = [], CpHModeller.addSolvent
    monkeypatch.setattr(CpHModeller, "addSolvent", lambda self, forcefield, model, **settings: asked.append(model) or fill(self, forcefield, model=model, **settings))
    settings = dict(extraForcefieldFiles=files[1:], padding=0.6, nonbondedCutoff=0.6, minimize=False, referenceEnergies=ReferenceEnergies(),
                    platform=Platform.getPlatformByName("Reference"))
    source = app.PDBFile(discoverModelCompounds()["CYS"])
    simulation = buildSolvatedModelCompound(source, CpHForceField(files[0]), **settings)
    water = next(residue for residue in simulation.topology.residues() if residue.name == "HOH")
    assert asked == [box] and len(list(water.atoms())) == sites
    if sites == 3:
        buildSolvatedModelCompound(source, CpHForceField(files[0]), waterModel="spce", **settings)
        assert asked[-1] == "spce"                                   # (one that is named is taken)
        for salt in (0.0, 0.3):
            with pytest.raises(ValueError, match=r'no template for the water that the box was filled with \(tip3p\). Give the file of a water model as well, "tip3p.xml"'):
                buildSolvatedModelCompound(source, CpHForceField(files[0]), ionicStrength=salt, **{**settings, "extraForcefieldFiles": []})
        with pytest.raises(ValueError, match=r"^No template found for residue 1 \(SEP\)$"), _adviceOnWater("tip3p"):      # (what is not about water stays)
            raise ValueError("No template found for residue 1 (SEP)")
    if sites == 4:
        with pytest.raises(ValueError, match="filled with \\(tip3p\\).*leave waterModel= out"):
            buildSolvatedModelCompound(source, CpHForceField(files[0]), waterModel="tip3p", **settings)


@pytest.mark.parametrize("state, form", [(0, "the protonated form alone"), (1, "the deprotonated form alone")])
def test_a_channel_found_in_one_form_only_is_not_called_refined(state, form):
    # All or nothing does not say how far the estimate is off. The value was the estimate and was called
    # refined all the same. A later round that finds both forms goes on from the estimate.
    rounds = [[state] * 4, [0, 0, 0, 1]]
    simulation = _Titrated("LYS", lambda _simulation: rounds.pop(0))
    transform, = identifyTransformations(simulation.titrationSites[0], ["default"])
    protocol = CalibrationProtocol(validationIterations=4)

    def refined(numRounds):
        return _validate_and_refine(simulation, transform, 2.0, 0.1, 5.0, 298.15 * u.kelvin, protocol, 0, numRounds)

    with pytest.warns(RuntimeWarning, match=re.escape(
            f"LYS:default was not refined: its titration at pH = pKa found {form} in 4 samples, which does not "
            f"tell how far 2.00 kJ/mol is off.")):
        found = refined(1)
    assert found.deltaGRefined is None and found.value == 2.0 == simulation.inForce["default"]
    assert found.fractionProtonated == 1.0 - state
    found = refined(1)
    rt = (u.MOLAR_GAS_CONSTANT_R * 298.15 * u.kelvin).value_in_unit(u.kilojoule_per_mole)
    assert found.value == found.deltaGRefined == pytest.approx(2.0 + rt * math.log(3.0))
    # A round that finds one form after one that found both leaves the value of the earlier one.
    rounds[:] = [[0, 0, 0, 1], [state] * 4]
    with pytest.warns(RuntimeWarning, match=re.escape(f"LYS:default was not refined any further: its titration at "
                                                      f"pH = pKa found {form} in 4 samples, which does not tell how "
                                                      f"far {2.0 + rt * math.log(3.0):.2f} kJ/mol is off.")):
        assert refined(2).value == pytest.approx(2.0 + rt * math.log(3.0))


_TINY = dict(numWindows=3, equilibrationSteps=2, productionSteps=4, sampleInterval=2, numBootstrap=0,
             validationIterations=6, validationMDSteps=5)
_CHEAP_SOLVATION = {"padding": 1.0, "nonbondedCutoff": 1.0, "minimizeIterations": 15,
                    "engine": NCMCEngine(perturbationSteps=14, propagationSteps=10)}


@pytest.mark.slow
def test_calibrate_reference_energies_of_another_force_field(tmp_path):
    # Calibrating a force field other than the shipped one is how its reference energies come to
    # exist, so the driver must not ask for a bundled table for its states: it starts every
    # calibration from a blank one. A copy of the shipped file that differs in a comment only is
    # another force field, whose table has the label it is given.
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    other = tmp_path / "other-constph.xml"
    text = open(_XML).read()
    other.write_text(text.replace("</ForceField>", "<!-- not the shipped file -->\n</ForceField>"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        table = calibrateReferenceEnergies(
            {"CYS": pdbs["CYS"]}, forcefieldFiles=[str(other), "tip3p.xml"], forcefield="other",
            protocol=CalibrationProtocol(**_TINY), pressure=None, validate=True, refineRounds=1,
            solvation=dict(_CHEAP_SOLVATION), verbose=False)
    cal = table.getChannelCalibration("CYS")
    assert math.isfinite(cal.deltaG) and cal.fractionProtonated is not None
    assert (table.forcefield, table.waterModel) == ("other", "tip3p")


def test_states_that_another_file_brings_are_not_labelled_as_the_shipped_ones(tmp_path, monkeypatch):
    # Every file's <Protons> are read, so a file after the shipped one can replace a titratable
    # residue with states of its own, and a table of those must not pass for the shipped one's.
    import xml.etree.ElementTree as ET
    import protonica.calibration._tables as calibration
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    root = ET.parse(_XML).getroot()
    residue = next(r for r in root.find("Residues").findall("Residue") if r.get("name") == "CYS")
    residue.set("override", "1")
    overlay = ET.Element("ForceField")
    ET.SubElement(overlay, "Residues").append(residue)
    mine = tmp_path / "my_cys.xml"
    ET.ElementTree(overlay).write(str(mine))

    monkeypatch.setattr(calibration, "calibrateSite", lambda *_arguments, **_settings: {"default": (2.0, 0.1)})
    with pytest.warns(UserWarning, match=r"my_cys\.xml.*Name it with forcefield="):
        table = calibrateReferenceEnergies(
            {"CYS": pdbs["CYS"]}, forcefieldFiles=[_XML, "tip3p.xml", str(mine)],
            protocol=CalibrationProtocol(**_TINY), solvation=dict(_CHEAP_SOLVATION, minimize=False),
            platform=Platform.getPlatformByName("Reference"), verbose=False)
    assert table.forcefield is None


@pytest.mark.parametrize("supplied", [None, 7.0])
def test_a_calibration_gives_a_channel_its_estimate_unless_the_caller_supplied_a_value(monkeypatch, supplied):
    # A validation run proposes moves on every site of a structure, so each has a value by then:
    # its fresh estimate, or the value the caller's own table holds for the channel, which is left
    # alone. The table a calibration starts from is blank and names nothing.
    import protonica.calibration._tables as calibration
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    seen = []

    def estimate(simulation, protocol, siteIndex=0, **_settings):
        seen.append(simulation)
        return {"default": (2.0, 0.1)}

    monkeypatch.setattr(calibration, "calibrateSite", estimate)
    solvation = dict(_CHEAP_SOLVATION, minimize=False)
    if supplied is not None:
        solvation["referenceEnergies"] = ReferenceEnergies({"CYS": supplied})
    table = calibrateReferenceEnergies(
        {"CYS": pdbs["CYS"]}, forcefieldFiles=[_XML, "tip3p.xml"],
        protocol=CalibrationProtocol(**_TINY), validate=False, solvation=solvation,
        platform=Platform.getPlatformByName("Reference"), verbose=False)
    assert table.getReferenceEnergy("CYS") == table.getChannelCalibration("CYS").deltaG == 2.0
    (simulation,) = seen
    assert simulation.getReferenceEnergies() == ReferenceEnergies({"CYS": 2.0 if supplied is None else supplied})


def test_a_calibration_stops_at_an_estimate_that_is_no_number(monkeypatch):
    # Before anything is validated with it, and with the compound and the channel in the message.
    import protonica.calibration._tables as calibration
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    monkeypatch.setattr(calibration, "calibrateSite",
                        lambda *_arguments, **_settings: {"default": (float("nan"), 0.1)})
    with pytest.raises(ValueError, match="CYS: the estimator gave nan for CYS:default"):
        calibrateReferenceEnergies(
            {"CYS": pdbs["CYS"]}, forcefieldFiles=[_XML, "tip3p.xml"],
            protocol=CalibrationProtocol(**_TINY), validate=False,
            solvation=dict(_CHEAP_SOLVATION, minimize=False),
            platform=Platform.getPlatformByName("Reference"), verbose=False)


# --- the table a calibration returns, and what it says of itself ---------------------------

_MINE = "/somewhere/my-constph.xml"


def _calibrated(monkeypatch, compounds=({},), estimates=None, **settings):
    """
    ``calibrateReferenceEnergies`` without its two expensive steps. Each of ``compounds`` is built
    as a cysteine, the next as a lysine and so on (``res`` for another), beside one water molecule
    instead of in a box of it (``test_cphsimulation._in_water`` takes the other arguments;
    ``source`` is the file its states say they were read from, ``family`` the key its site goes
    by), and every channel is estimated at 2.0 +/- 0.1 kJ/mol. A function among ``compounds`` makes
    its simulation itself. Returns the table, the warnings, and those of them that had come when
    each compound was sampled.
    """
    import protonica.calibration._tables as calibration
    from protonica.tests.test_cphsimulation import _in_water, _made
    waiting = [compound if callable(compound) else {"res": res, **compound}
               for compound, res in zip(compounds, ("CYS", "LYS", "TYR", "HIP"))]
    assert len(waiting) == len(compounds)
    before = []

    def build(_source, _forcefield, *, referenceEnergies, engine=None, **_settings):
        compound = waiting.pop(0)
        if callable(compound):
            return compound(referenceEnergies=referenceEnergies, engine=engine)
        source, family = compound.pop("source", None), compound.pop("family", None)
        topology, system, sites = _in_water(**compound)
        for site in sites if source is not None else ():
            changeStates(site, source=source)
        sites[0].family = sites[0].family if family is None else family
        return _made(topology, system, sites, referenceEnergies=referenceEnergies, engine=engine)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        def estimate(simulation, _protocol, siteIndex=0, **_settings):
            before.append([str(warning.message) for warning in caught])
            residue = simulation.titrationSites[siteIndex].referenceKey
            return {key: (2.0, 0.1) for key in simulation.getReferencePKas().get(residue, {"default": None})}

        monkeypatch.setattr(calibration, "buildSolvatedModelCompound", build)
        monkeypatch.setattr(calibration, "calibrateSite", estimates or estimate)
        path = discoverModelCompounds()["CYS"]              # (read, and not built)
        table = calibrateReferenceEnergies({f"compound {i}": path for i in range(len(waiting))},
                                           [_XML, "tip3p.xml"], **{"verbose": False, **settings})
    assert all(warning.filename == __file__ for warning in caught if "SciPy" not in str(warning.message))   # they point at the call (OpenMM loads SciPy)
    return table, [str(warning.message) for warning in caught], before


@pytest.mark.parametrize("engine, water, model", [
    (None, "tip3p", "charge_accumulation"),
    (NCMCEngine(perturbationSteps=4), "opc3", "charge_accumulation"),
    (HybridGBEngine(), "tip3p", "hybrid_obc1"),
    (HybridGBEngine(gbModel="GBn2"), "spce", "hybrid_gbn2"),
])
def test_the_table_of_a_calibration_says_what_it_was_calibrated_for(monkeypatch, engine, water, model):
    table, said, _ = _calibrated(monkeypatch, [{"model": water}, {"res": "HIP", "model": water}],
                                 solvation={} if engine is None else {"engine": engine},
                                 temperature=300.0 * u.kelvin)
    assert said == []
    assert (table.forcefield, table.waterModel, table.model) == ("amber10", water, model)
    assert table.temperature == 300.0
    assert table.asDict()["residues"] == {"CYS": {"default": 2.0}, "HIP": {"HD1": 2.0, "HE2": 2.0}}
    for residue, proton in (("CYS", None), ("HIP", "HD1"), ("HIP", "HE2")):
        assert table.getChannelCalibration(residue, proton) == ChannelCalibration(2.0, 0.1)


@pytest.mark.parametrize("settings, density", [
    ({}, (1 / 20 + 1 / 25 + 1 / 40) / 3), ({"pressure": 2.0 * u.bar}, (1 / 20 + 1 / 25 + 1 / 40) / 3), ({"pressure": None}, None),
    ({"solvation": {"engine": HybridGBEngine()}}, None)])
def test_the_table_says_how_much_of_the_boxes_of_a_calibration_was_water(monkeypatch, capsys, settings, density):
    # One water in each box here: a box of 20 nm^3 for cysteine's one channel, boxes of 25 and 40 for the two of histidine.
    # A box that is not relaxed holds thin water, for which the formula of the offset is not. Each value is given for the density
    # that the table names: the free energy grows by 2.2235 kJ/mol for one more water per nm^3 (TIP3P).
    import protonica.calibration._charging as calibration
    volumes = [20.0, 25.0, 40.0]

    def estimates(simulation, _protocol, siteIndex=0, **_settings):
        residue = simulation.titrationSites[siteIndex].referenceKey
        made = {key: calibration._Estimate((2.0, 0.1)) for key in simulation.getReferencePKas()[residue]}
        for estimate in made.values():
            estimate.volumeMean = volumes.pop(0)
        return made
    table, _, _ = _calibrated(monkeypatch, [{}, {"res": "HIP"}], estimates=estimates, verbose=True, **settings)
    assert volumes == [] and table.waterDensity == (density if density is None else pytest.approx(density))
    if density is not None:                                          # (what is printed at the end are the values of the table)
        printed = capsys.readouterr().out
        assert f"for {density:.2f} water molecules per nm^3" in printed and f"  CYS:default = {table.getReferenceEnergy('CYS'):.2f} kJ/mol" in printed
    for residue, proton, own in (("CYS", None, 1 / 20), ("HIP", "HD1", 1 / 25), ("HIP", "HE2", 1 / 40)):
        energy = 2.0 + (0.0 if density is None else 2.2235 * (own - density))
        assert table.getReferenceEnergy(residue, proton) == table.getChannelCalibration(residue, proton).value == pytest.approx(energy, abs=1e-6)


@pytest.mark.parametrize("wrong", [{"padding": 1.0 * u.kelvin}, {"ionicStrength": 0.1 * u.nanometer}, {"nonbondedCutoff": 1.0 * u.kelvin},
                                   {"pressure": 1.0 * u.kelvin}, {"pinBoxAfterEquilibration": True, "pressure": 1.0}])
def test_what_is_refused_leaves_the_force_field_as_it_was(wrong):
    # The files are loaded into the caller's force field: after a call that was refused they would be there already for the next one.
    forcefield, source = CpHForceField(_XML), app.PDBFile(discoverModelCompounds()["CYS"])
    settings = {"extraForcefieldFiles": ["tip3p.xml"], "padding": 0.8, "nonbondedCutoff": 0.7, "minimize": False,
                "platform": Platform.getPlatformByName("Reference")}
    with pytest.raises((TypeError, ValueError)):
        buildSolvatedModelCompound(source, forcefield, **{**settings, **wrong})
    buildSolvatedModelCompound(source, forcefield, **settings)


def test_a_refined_value_is_given_for_the_density_of_the_table_as_well(monkeypatch):
    import protonica.calibration._charging as calibration
    import protonica.calibration._tables as tables
    volumes = [20.0, 40.0]

    def estimates(simulation, _protocol, siteIndex=0, **_settings):
        estimate = calibration._Estimate((2.0, 0.1))
        estimate.volumeMean = volumes.pop(0)
        return {"default": estimate}
    monkeypatch.setattr(tables, "_validate_and_refine", lambda *_arguments: ChannelCalibration(2.0, 0.1, 0.4, 3.0, 8.5))
    table, _, _ = _calibrated(monkeypatch, [{}, {}], estimates=estimates, validate=True)
    for residue, own in (("CYS", 1 / 20), ("LYS", 1 / 40)):
        found, shift = table.getChannelCalibration(residue), 2.2235 * (own - 3 / 80)
        assert (found.deltaG, found.deltaGRefined) == (pytest.approx(2.0 + shift, abs=1e-6), pytest.approx(3.0 + shift, abs=1e-6))
        assert table.getReferenceEnergy(residue) == found.deltaGRefined


def test_a_residue_is_calibrated_by_the_pka_that_it_is_given(monkeypatch):
    seen = []

    def estimates(simulation, _protocol, siteIndex=0, **_settings):
        seen.append(simulation.getReferencePKas()[simulation.titrationSites[siteIndex].referenceKey])
        return {key: (2.0, 0.1) for key in seen[-1]}
    table, said, _ = _calibrated(monkeypatch, [{"res": "HIP"}, {}], estimates=estimates,
                                 pKas={"HIP": {"HD1": 5.0, "HE2": 5.5}, "LYS": 11.0, "TYR": 9.0})
    assert seen == [{"HD1": 5.0, "HE2": 5.5}, {"default": 11.0}] and table.getResidues() == ["HIP", "LYS"]
    assert said == ["pKas= names TYR, and the sites of the structures go by HIP, LYS."]
    # A name that no site can have is told of before the hours of sampling.
    seen.clear()
    with pytest.raises(ValueError, match="pKas= names LSY, and the sites of this force field go by .*HIP, LYS"):
        _calibrated(monkeypatch, [{"res": "HIP"}, {}], estimates=estimates, pKas={"LYS": 11.0, "LSY": 9.0})
    assert seen == []


@pytest.mark.parametrize("given, bar_", [({}, 1.0), ({"pressure": 2.0 * u.atmosphere}, 2.0265), ({"pressure": 0.5}, 0.5),
                                         ({"pressure": None}, None)])
def test_compounds_are_sampled_at_one_bar_unless_told_otherwise(monkeypatch, given, bar_):
    # The box as addSolvent packs it is 6 to 8 % too loose, which a table that nobody warned of would have
    # in it: 4.6 kJ/mol for cysteine.
    import protonica.calibration._tables as calibration

    class Built(Exception):
        pass

    def build(_source, _forcefield, **settings):
        raise Built(settings["pressure"])

    monkeypatch.setattr(calibration, "buildSolvatedModelCompound", build)
    with pytest.raises(Built) as asked:
        calibrateReferenceEnergies({"CYS": discoverModelCompounds()["CYS"]}, [_XML, "tip3p.xml"], verbose=False,
                                   **given)
    assert asked.value.args == (bar_ if bar_ is None else pytest.approx(bar_),)


@pytest.mark.parametrize("wrong, error, message", [
    ({"solvation": {"pressure": 1.0}}, TypeError, "pressure: not in solvation=, but as an argument of "
                                                  "calibrateReferenceEnergies itself."),
    ({"solvation": {"ionicStrength": 0.1, "padding": 1.2, "neutralize": True, "temperature": 300.0, "platform": None,
                    "platformProperties": {}}}, TypeError,
     "neutralize, temperature, ionicStrength, platform, platformProperties: not in solvation="),
    ({"refineRounds": 2}, ValueError, "refineRounds=2: a value is refined with what its titration finds, so it needs "
                                      "validate=True."),
    ({"refineRounds": -1, "validate": True}, ValueError, "refineRounds=-1: the number of rounds cannot be negative."),
    ({"pressure": 300.0 * u.kelvin}, TypeError, "pressure"),
])
def test_a_calibration_refuses_what_it_would_ignore_before_it_builds_anything(monkeypatch, wrong, error, message):
    import protonica.calibration._tables as calibration
    monkeypatch.setattr(calibration, "buildSolvatedModelCompound", None)
    with pytest.raises(error, match=re.escape(message)):
        calibrateReferenceEnergies({"CYS": discoverModelCompounds()["CYS"]}, [_XML, "tip3p.xml"], verbose=False,
                                   **wrong)


def test_the_table_holds_the_refined_value_of_a_channel_that_was_validated(monkeypatch):
    import protonica.calibration._tables as calibration
    refined = ChannelCalibration(2.0, 0.1, fractionProtonated=0.4, deltaGRefined=3.0, pKa=8.5)
    monkeypatch.setattr(calibration, "_validate_and_refine", lambda *_arguments: refined)
    table, _, _ = _calibrated(monkeypatch, validate=True)
    assert table.getReferenceEnergy("CYS") == 3.0 and table.getChannelCalibration("CYS") == refined


def test_a_compound_is_built_in_the_first_state_of_its_sites(monkeypatch):
    # No pKa is asked for: a force field that is being calibrated may have sites without one.
    from protonica.modeller import CpHModeller

    class Asked(Exception):
        pass

    def asked(_modeller, _forcefield, **settings):
        raise Asked(settings["pH"])

    monkeypatch.setattr(CpHModeller, "addTitratableHydrogens", asked)
    with pytest.raises(Asked, match="^None$"):
        buildSolvatedModelCompound(app.PDBFile(discoverModelCompounds()["HIS"]), CpHForceField(_XML, "tip3p.xml"))


def test_a_validation_moves_no_value_unless_it_is_asked_to(monkeypatch):
    import protonica.calibration._validation as calibration
    titrated = []
    monkeypatch.setattr(calibration, "_heldAt", lambda _simulation, _transform, energy, *_settings: titrated.append(energy) or [True, False, False, True, False])
    table, _, _ = _calibrated(monkeypatch, validate=True)
    assert titrated == [2.0] and table.getReferenceEnergy("CYS") == 2.0
    assert table.getChannelCalibration("CYS") == ChannelCalibration(2.0, 0.1, fractionProtonated=0.4, pKa=8.5, numTransitions=3)
    titrated.clear()
    table, _, _ = _calibrated(monkeypatch, validate=True, refineRounds=2)
    assert len(titrated) == 2 and titrated[0] == 2.0 > titrated[1] > table.getReferenceEnergy("CYS")


def _two_sites(**settings):
    """A simulation of an acid (AS4) and a histidine (HIP) in one structure, both made by hand."""
    from protonica.tests.test_cphsimulation import _acid_and_histidine
    return _acid_and_histidine(settings.pop("referenceEnergies"), **settings)


#: labels for a structure whose data has none, so that nothing is said of them
_LABELLED = {"forcefield": "mine", "waterModel": "mine"}
_ESTIMATES = {"AS4": {"default": (1.0, 0.1)}, "HIP": {"HD1": (2.0, 0.2), "HE2": (3.0, 0.3)}}


def _estimates(simulation, _protocol, siteIndex=0, **_settings):
    return dict(_ESTIMATES[simulation.titrationSites[siteIndex].referenceKey])


@pytest.mark.parametrize("supplied", [None, -79.0])
def test_a_channel_is_validated_at_its_own_pka_beside_the_values_of_the_others(monkeypatch, supplied):
    # Of every site of the structure, each under its own key, at the temperature of the calibration.
    # Beside the channel under test are the estimates, the values that validated channels ended
    # with, and a value of the caller's, which is in force again after its own channel's validation.
    import protonica.calibration._tables as calibration
    seen = []

    def validate(simulation, transform, deltaG, std, pKa, temperature, _protocol, siteIndex, refineRounds):
        residue = simulation.titrationSites[siteIndex].referenceKey
        seen.append((residue, transform.key, deltaG, std, pKa, temperature, refineRounds,
                     simulation.getReferenceEnergies().asDict()["residues"]))
        simulation.setReferenceEnergy(residue, deltaG + 10.0, proton=transform.key)    # (as the real one leaves it)
        return ChannelCalibration(deltaG, std, 0.5, deltaG + 10.0, pKa)

    monkeypatch.setattr(calibration, "_validate_and_refine", validate)
    solvation = {} if supplied is None else {"referenceEnergies": ReferenceEnergies({"HIP": {"HD1": supplied}})}
    table, said, _ = _calibrated(monkeypatch, [_two_sites], estimates=_estimates, validate=True, refineRounds=1,
                                 temperature=350.0 * u.kelvin, solvation=solvation, **_LABELLED)
    assert said == []
    first, after = (2.0, 12.0) if supplied is None else (supplied, supplied)
    assert [one[:7] for one in seen] == [
        ("AS4", "default", 1.0, 0.1, 4.0, 350.0 * u.kelvin, 1),
        ("HIP", "HD1", 2.0, 0.2, 6.5, 350.0 * u.kelvin, 1), ("HIP", "HE2", 3.0, 0.3, 7.1, 350.0 * u.kelvin, 1)]
    assert [one[7] for one in seen] == [
        {"AS4": {"default": 1.0}, "HIP": {"HD1": first, "HE2": 3.0}},
        {"AS4": {"default": 11.0}, "HIP": {"HD1": first, "HE2": 3.0}},
        {"AS4": {"default": 11.0}, "HIP": {"HD1": after, "HE2": 3.0}}]
    assert table.asDict()["residues"] == {"AS4": {"default": 11.0}, "HIP": {"HD1": 12.0, "HE2": 13.0}}


def test_a_result_goes_by_the_key_of_its_site(monkeypatch):
    # Not by the name of its residue, which for a terminus is that of the residue it is on.
    table, said, _ = _calibrated(monkeypatch, [{"res": "CYS"}, {"res": "LYS", "family": "NTERM"}])
    assert said == [] and table.asDict()["residues"] == {"CYS": {"default": 2.0}, "NTERM": {"default": 2.0}}
    assert table.getChannelCalibration("NTERM") == ChannelCalibration(2.0, 0.1)


def test_two_sites_of_one_key_are_told_of_before_the_later_is_sampled(monkeypatch):
    # A table holds one value for a key, so the earlier result would go without a word.
    values = iter((-300.0, 7.0, -310.0))
    seen = []

    def estimates(_simulation, _protocol, siteIndex=0, **_settings):
        seen.append(siteIndex)
        return {"default": (next(values), 0.1)}
    compounds = [{"res": "CYS"}, {"res": "LYS"}, {"res": "CYS"}]
    table, said, _ = _calibrated(monkeypatch, compounds, estimates=estimates)
    assert said == ["compound 2: its site goes by CYS, as one of compound 0 does. The table holds one value for CYS: "
                    "that of the site which is calibrated last. Calibrate them apart to have both."]
    assert table.asDict()["residues"] == {"CYS": {"default": -310.0}, "LYS": {"default": 7.0}} and seen == [0, 0, 0]
    _, said, before = _calibrated(monkeypatch, compounds)
    assert len(said) == 1 and before == [[], [], said]


@pytest.mark.parametrize("compound, settings, message", [
    ({"res": "AS4"}, {"solvation": {"referenceEnergies": ReferenceEnergies(
        {"AS4": {"HD11": -140.0, "HD12": -140.0, "HD21": -140.0, "HD22": -140.0}})}},
     r"compound 0: the referenceEnergies in solvation= hold values for single protons of AS4 \(HD11, HD12, HD21, "
     r"HD22\), which is calibrated as one channel for all of them\. Give AS4 one value there, or none\."),
    ({"res": "AS4"}, {"validate": True, "solvation": {"referenceEnergies": ReferenceEnergies(
        {"AS4": {"default": -140.0, "HD21": -141.0}})}}, r"for single protons of AS4 \(HD21\), which"),
    ({"family": "NOVEL"}, {"validate": True},
     r"compound 0: no pKa for NOVEL:default, so its reference energy cannot be validated \(validate=True\)\."),
], ids=["a value for each placement", "a value for one", "no pKa"])
def test_what_would_stop_the_calibration_after_the_sampling_stops_it_before(monkeypatch, compound, settings, message):
    def sampled(*_arguments, **_settings):
        pytest.fail("sampled")
    with pytest.raises(ValueError, match=message):
        _calibrated(monkeypatch, [compound], estimates=sampled, **settings)


@pytest.mark.parametrize("compound, supplied, settings, residue", [
    ({"res": "HIP"}, {"HIP": {"HD1": -79.0}}, {}, "HIP"),            # a channel of the residue
    ({"res": "HIP"}, {"HIP": -70.0}, {}, "HIP"),                     # one value for both
    ({"res": "AS4"}, {"AS4": -140.0}, {}, "AS4"),
    ({"res": "AS4"}, {"GL4": {"HE21": -60.0}}, {}, "AS4"),           # of a residue that is not calibrated
    ({"family": "NOVEL"}, {}, {"validate": False}, "NOVEL"),         # an estimate needs no pKa
])
def test_a_calibration_starts_from_any_value_that_a_channel_can_have(monkeypatch, compound, supplied, settings, residue):
    table, _, before = _calibrated(monkeypatch, [compound], **settings,
                                   solvation={"referenceEnergies": ReferenceEnergies(supplied)})
    assert len(before) == 1 and table.getResidues() == [residue]


def test_a_table_of_the_hybrid_engine_records_the_settings_its_energies_hold_for(monkeypatch):
    # The simulation compares the GB salt, the dielectric constants and the radius of the
    # carboxylate oxygens with what the table records (the ionic strength of a hybrid table is its
    # GB salt), so a table has to record its engine's: with the salt of the box in that place, the
    # engine it was made for was told of another salt.
    from protonica.tests.test_cphsimulation import _in_water, _made
    engine = HybridGBEngine(saltConcentration=0.15, carboxylateRadius=None, soluteDielectric=2.0,
                            relaxationSteps=30, relaxationThermostat=False)
    table, said, _ = _calibrated(monkeypatch, [{"res": "AS4"}], solvation={"engine": engine},
                                 ionicStrength=50.0 * u.millimolar)
    assert said == [] and table.ionicStrength == 0.15
    record = table.asDict()["metadata"]["gb"]
    assert record == {"model": "OBC1", "saltcon_M": 0.15, "carboxylate_radius_nm": None, "relaxation_steps": 30,
                      "relaxation_thermostat": False, "solute_dielectric": 2.0, "solvent_dielectric": 78.5,
                      "box_salt_M": pytest.approx(0.05)}
    bundled = ReferenceEnergies.load("amber10_tip3p/hybrid_obc1.json").asDict()["metadata"]["gb"]
    assert set(bundled) <= set(record)                       # the same names for the same settings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _made(*_in_water("AS4"), engine=engine, referenceEnergies=table)
    with pytest.warns(UserWarning, match=r"GB salt of 0\.15 M, and this run screens at 0\.1 M.*constant of 2\.0 for "
                                         r"the solute, and this run uses 1\.0.*radius"):
        _made(*_in_water("AS4"), engine=HybridGBEngine(), referenceEnergies=table)
    # The NCMC engine's energies depend on the salt of the box, and that is what is recorded.
    table, said, _ = _calibrated(monkeypatch, ionicStrength=50.0 * u.millimolar)
    assert table.ionicStrength == pytest.approx(0.05) and "gb" not in table.asDict()["metadata"]


@pytest.mark.parametrize("compounds, settings, told, message, labels", [
    ([{"source": _MINE}, {}], {}, 0,
     "compound 0: the force field of its titration sites has no name (states read from " + _MINE + ", which is "
     "not a bundled constant-pH force field), so the table gets no label for it and no simulation can tell "
     "whether the table is for it. Name it with forcefield=.", (None, "tip3p", "charge_accumulation")),
    ([{}, {"hydrogenCharge": 0.5}, {}], {}, 1,
     "compound 1: the water model of its box has no name (", ("amber10", None, "charge_accumulation")),
    ([{}, {"model": "opc3"}, {"model": "spce"}, {}], {}, 1,
     "compound 1: the water model of its box is 'opc3', and that of the compounds before it is 'tip3p': one "
     "table is for one of them, so it gets no label for it. Name it with waterModel=, or calibrate them apart.",
     ("amber10", None, "charge_accumulation")),
    ([{}, {}, {"source": "ff19SB-constph.xml"}], {}, 2,
     "compound 2: the force field of its titration sites is 'ff19sb', and that of the compounds before it is "
     "'amber10'", (None, "tip3p", "charge_accumulation")),
    ([{}], {"neutralize": True}, 0,
     "The boxes are neutralized with ions (neutralize=True), which is another scheme than 'charge_accumulation', "
     "the engine's own: the table gets no label for its model. Name the scheme with model=.",
     ("amber10", "tip3p", None)),
], ids=["own force field", "unknown water", "two waters", "two force fields", "a co-ion"])
def test_a_label_the_table_will_lack_is_said_once_and_before_the_compound_is_sampled(
        monkeypatch, compounds, settings, told, message, labels):
    table, said, before = _calibrated(monkeypatch, compounds, **settings)
    assert len(said) == 1 and said[0].startswith(message)
    assert before == [[]] * told + [said] * (len(compounds) - told)
    assert (table.forcefield, table.waterModel, table.model) == labels


@pytest.mark.parametrize("compounds, settings, told, labels", [
    # where the data has no answer, or no engine names the scheme, a label is what it is said to be
    ([{"source": _MINE}, {}], {"forcefield": "mine"},
     ["compound 1: the table is labelled forcefield='mine', as it was given, and the force field of its "
      "titration sites is 'amber10'."], ("mine", "tip3p", "charge_accumulation")),
    ([{"hydrogenCharge": 0.5}], {"waterModel": "my_water"}, [], ("amber10", "my_water", "charge_accumulation")),
    ([{}], {"neutralize": True, "model": "charge_neutralization_K+"}, [],
     ("amber10", "tip3p", "charge_neutralization_K+")),
    # and where the data says what was given, nothing is said
    ([{}], {"forcefield": "amber10", "waterModel": "tip3p", "model": "charge_accumulation"}, [],
     ("amber10", "tip3p", "charge_accumulation")),
    # otherwise it stands, and the difference is told
    ([{}], {"waterModel": "opc", "model": "mine"},
     ["The table is labelled model='mine', as it was given, and the engine's model is 'charge_accumulation' "
      "(NCMCEngine.referenceModel).",
      "compound 0: the table is labelled waterModel='opc', as it was given, and the water model of its box is "
      "'tip3p'."], ("amber10", "opc", "mine")),
    # the energies of the hybrid engine are the solute's: ions in the box make no other scheme of it
    ([{}], {"neutralize": True, "solvation": {"engine": HybridGBEngine()}}, [], ("amber10", "tip3p", "hybrid_obc1")),
], ids=["own force field", "own water", "a co-ion", "as the data says", "not as the data says", "hybrid and ions"])
def test_a_label_that_is_given_stands(monkeypatch, compounds, settings, told, labels):
    table, said, _ = _calibrated(monkeypatch, compounds, **settings)
    assert said == told
    assert (table.forcefield, table.waterModel, table.model) == labels


@pytest.mark.parametrize("settings, error", [
    ({"forcefield": 19}, TypeError), ({"waterModel": b"opc"}, TypeError), ({"model": 1.0}, TypeError),
    ({"temperature": 1.0 * u.nanometer}, TypeError), ({"solvation": {"engine": "hybrid"}}, TypeError)])
def test_what_no_table_can_say_of_itself_is_refused_before_anything_is_built(monkeypatch, settings, error):
    import protonica.calibration._tables as calibration
    monkeypatch.setattr(calibration, "buildSolvatedModelCompound", lambda *_a, **_s: pytest.fail("built"))
    with pytest.raises(error):
        calibrateReferenceEnergies({"CYS": discoverModelCompounds()["CYS"]}, [_XML, "tip3p.xml"],
                                   verbose=False, **settings)


def test_a_calibration_says_what_it_returns(monkeypatch, capsys):
    table, _, _ = _calibrated(monkeypatch, verbose=True)
    told = capsys.readouterr().out.splitlines()
    assert told[0].startswith("[calibrate] compound 0: building and solvating ")
    assert told[1:] == ["[calibrate]   CYS:default = 2.00 +/- 0.10 kJ/mol", f"[calibrate] {table!r}"]


def test_everything_is_imported_from_the_package_and_patched_where_it_is_looked_up():
    import importlib
    import pkgutil
    import protonica.calibration as calibration
    # (_claims and _windows are tools of the package that have nothing to do with a calibration, and main() is the command's)
    files = [importlib.import_module(f"protonica.calibration.{found.name}") for found in pkgutil.iter_modules(calibration.__path__)
             if found.name not in ("_claims", "_windows")]
    public = {name for file in files for name, thing in vars(file).items()
              if not name.startswith("_") and getattr(thing, "__module__", None) == file.__name__} - {"main"}
    assert public <= set(calibration.__all__) and all(hasattr(calibration, name) for name in calibration.__all__)
    # A name that is patched on the package is still the old one for the functions that call it: such a test would pass whatever they do.
    with open(__file__, encoding="utf-8") as file:
        text = file.read()
    for test in re.split(r"(?m)^def ", text):
        assert not ("import protonica.calibration as calibration\n" in test and "monkeypatch.setattr(" + "calibration" in test), test.split("(")[0]


def test_the_calibration_writes_no_file_itself():
    import protonica.calibration as calibration
    assert not hasattr(calibration, "writeReferenceEnergies")
    with pytest.raises(TypeError, match="outputPath"):
        calibrateReferenceEnergies({}, forcefieldFiles=[_XML], outputPath="mine.json")


@pytest.mark.slow
def test_calibrate_reference_energies_of_a_structure_with_two_sites(tmp_path):
    # A validation run proposes moves on every site of the structure, so every site needs a value
    # before the first one is validated: the driver estimates them all first. Two model compounds,
    # 2.5 nm apart, in one structure.
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    cys, lys = app.PDBFile(pdbs["CYS"]), app.PDBFile(pdbs["LYS"])
    modeller = app.Modeller(cys.topology, cys.positions)
    shifted = [p + mm.Vec3(2.5, 0.0, 0.0) * u.nanometer for p in lys.positions]
    modeller.add(lys.topology, shifted)
    path = tmp_path / "cys_lys.pdb"
    with open(path, "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle)
    table = calibrateReferenceEnergies(
        {"CYS_LYS": str(path)}, forcefieldFiles=[_XML, "tip3p.xml"],
        protocol=CalibrationProtocol(**_TINY), pressure=None, validate=True, refineRounds=1,
        solvation=dict(_CHEAP_SOLVATION), verbose=False)
    assert table.getResidues() == ["CYS", "LYS"]
    for residue in ("CYS", "LYS"):
        cal = table.getChannelCalibration(residue)
        assert math.isfinite(cal.deltaG)
        # refined, unless the six samples were all in one form
        assert (cal.deltaGRefined is None) == (cal.fractionProtonated in (0.0, 1.0))


# --- which sites a model compound gets ------------------------------------------------------

def _sites_of(source, forcefield=_XML, **selection):
    """The sites of the simulation that ``buildSolvatedModelCompound`` makes of a structure."""
    simulation = buildSolvatedModelCompound(
        source, CpHForceField(forcefield), extraForcefieldFiles=["tip3p.xml"], padding=0.8,
        nonbondedCutoff=0.7, minimize=False, platform=Platform.getPlatformByName("Reference"),
        referenceEnergies=ReferenceEnergies(), **selection)
    return [(site.residueIndex, site.residueName, site.referenceKey) for site in simulation.titrationSites]


def _two_compounds():
    """ACE-CYS-NME and ACE-LYS-NME in one structure, 2.5 nm apart."""
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    cys, lys = app.PDBFile(pdbs["CYS"]), app.PDBFile(pdbs["LYS"])
    modeller = app.Modeller(cys.topology, cys.positions)
    modeller.add(lys.topology, [p + mm.Vec3(2.5, 0.0, 0.0) * u.nanometer for p in lys.positions])
    return modeller


def test_a_model_compound_titrates_the_side_chains_it_is_asked_for():
    """
    ``residues=`` is that of ``CpHModeller.addTitratableHydrogens``: every residue that titrates
    when nothing is said, a residue name, or residues of the structure's own topology. The sites
    come in the order of the residues, whatever the order they are asked for in.
    """
    assert _sites_of(_two_compounds()) == [(1, "CYS", "CYS"), (4, "LYS", "LYS")]
    assert _sites_of(_two_compounds(), residues=["LYS"]) == [(4, "LYS", "LYS")]
    source = _two_compounds()
    residues = list(source.topology.residues())
    assert _sites_of(source, residues=[residues[4], residues[1]]) == [(1, "CYS", "CYS"), (4, "LYS", "LYS")]
    assert _sites_of(_two_compounds(), residues=(residues[1].name,)) == [(1, "CYS", "CYS")]


@pytest.mark.parametrize("structure, site", [("H-AAAAA-NH2.pdb", (0, "NALA", "NTERM")),
                                             ("Ac-AAAAA-OH.pdb", (5, "CALA4", "CTERM"))])
def test_a_model_compound_titrates_the_terminus_it_is_asked_for(structure, site):
    """
    ``termini=`` is that of the modeller as well: ``True`` for every terminus that titrates, which
    in a pentapeptide with one end capped is the other end, or the residue with ``"N"`` or ``"C"``.
    """
    path = os.path.join(_ROOT, "protonica", "data", "pdbs", structure)
    ff19sb = os.path.join(_ROOT, "protonica", "data", "ff19SB-constph.xml")
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # nothing is left out, so nothing is warned of
        assert _sites_of(app.PDBFile(path), ff19sb, residues=[], termini=True) == [site]
    source = app.PDBFile(path)
    residue = list(source.topology.residues())[site[0]]
    assert _sites_of(source, ff19sb, residues=[], termini=[(residue, site[1][0])]) == [site]
    with pytest.warns(UserWarning, match="No residue of this structure titrates: "), \
            pytest.raises(ValueError, match="has no titration site"):
        _sites_of(app.PDBFile(path), ff19sb)             # no side chain titrates, and no terminus unasked


@pytest.mark.parametrize("selection, message", [
    ({"residues": [1]}, "residues= takes residue names and Residue objects; got 1"),
    ({"termini": [(0, "N")]}, r"termini= takes a list of \(residue, 'N' or 'C'\) pairs; got \(0, 'N'\)"),
    ({"termini": None}, "termini= takes False"),
])
def test_a_model_compound_is_not_selected_by_residue_index(selection, message):
    """The selection by index went with the builder: it is refused as the modeller refuses it,
    before anything is solvated."""
    with pytest.raises(TypeError, match=message):
        _sites_of(_two_compounds(), **selection)


def test_a_model_compound_without_a_site_is_refused_before_it_is_solvated(monkeypatch):
    """
    A model compound is built to be titrated. One that gets no site (a side chain it does not have,
    a terminus under a force field without states for termini, or nothing asked for) is refused
    with what was asked, where the calibration would have gone through it and given back nothing.
    """
    from protonica.modeller import CpHModeller

    solvated = []
    monkeypatch.setattr(CpHModeller, "addSolvent", lambda self, *a, **k: solvated.append(1))
    cys = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))["CYS"]
    alanines = os.path.join(_ROOT, "protonica", "data", "pdbs", "H-AAAAA-NH2.pdb")
    for structure, selection, asked, notes in [                                   # (notes: the modeller's)
            (cys, {"residues": ["ASP"]}, r"residues=\['ASP'\] and termini=False", 1),
            (cys, {"residues": []}, r"residues=\[\] and termini=False", 0),
            (alanines, {"termini": True}, "residues=None and termini=True", 2),   # the shipped force field
    ]:
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="The model compound has no titration site: with " + asked
                                                 + " nothing in the structure titrates"):
                _sites_of(app.PDBFile(structure), **selection)
        assert len(told) == notes
    assert solvated == []


def _pinned(volumes, steps, interval, box):
    """
    Two diatomic molecules in a box whose volume the ``step`` of a stand-in sets to each of ``volumes`` in
    turn (after the first call, which is the first half of the equilibration), and what
    ``_equilibrateAndPin`` makes of them: the Context, the barostat, the calls of ``step`` and the positions
    before and after.
    """
    import types
    system, cutoff = mm.System(), mm.NonbondedForce()
    cutoff.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    for _ in range(4):
        system.addParticle(16.0)
        cutoff.addParticle(0.0, 0.1, 0.0)
    for a, b in ((0, 1), (2, 3)):
        system.addConstraint(a, b, 0.1)
        cutoff.addException(a, b, 0.0, 0.1, 0.0)
    system.addForce(cutoff)
    barostat = mm.MonteCarloBarostat(1.0 * u.bar, 300.0 * u.kelvin, interval)
    system.addForce(barostat)
    box = np.array(box, dtype=float)
    system.setDefaultPeriodicBoxVectors(*(box * u.nanometer))
    context = mm.Context(system, mm.VerletIntegrator(0.001), Platform.getPlatformByName("Reference"))
    before = np.array([[0.5, 0.5, 0.5], [0.6, 0.5, 0.5], [2.0, 1.0, -4.0], [2.0, 1.1, -4.0]])
    context.setPositions(before * u.nanometer)
    calls, left = [], [volumes[0], *volumes]

    def step(count):
        calls.append(count)
        scale = (left.pop(0) / abs(np.linalg.det(box))) ** (1.0 / 3.0)
        context.setPeriodicBoxVectors(*(scale * box * u.nanometer))

    _equilibrateAndPin(types.SimpleNamespace(context=context, step=step), barostat, steps)
    assert left == []
    after = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    return context, barostat, calls, before, after


@pytest.mark.parametrize("box", [np.diag([3.0, 3.0, 3.0]), [[3.0, 0, 0], [1.0, 2.9, 0], [-1.0, 1.4, 2.6]]],
                         ids=["cube", "triclinic"])
def test_a_pinned_box_has_its_mean_volume_over_the_second_half_of_the_equilibration(box):
    # It had the volume of the last step, one draw from a distribution that is 1.3 % wide in the box of a
    # compound: 0.9 kJ/mol in the reference energy of cysteine, for the whole calibration.
    context, barostat, calls, before, after = _pinned([30.0, 31.0, 35.0, 36.0], steps=31, interval=4, box=box)
    assert calls == [16, 4, 4, 4, 3]                                    # what is left over is run as well
    state = context.getState()
    assert state.getPeriodicBoxVolume().value_in_unit(u.nanometer**3) == pytest.approx(33.0)
    vectors = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
    assert vectors == pytest.approx(np.array(box) * (33.0 / abs(np.linalg.det(box))) ** (1 / 3))   # its shape
    # Every molecule goes with the box as a whole: its center is scaled from the last volume, its bond is not.
    for a, b in ((0, 1), (2, 3)):
        assert after[a] + after[b] == pytest.approx((before[a] + before[b]) * (33.0 / 36.0) ** (1 / 3))
        assert after[b] - after[a] == pytest.approx(before[b] - before[a])
    assert barostat.getFrequency() == 0


def test_a_box_is_not_pinned_without_an_equilibration():
    with pytest.raises(ValueError, match="pinBoxAfterEquilibration keeps the box at its mean volume over the equilibration, "
                                         "so it needs equilibrationSteps"):
        buildSolvatedModelCompound(object(), object(), pressure=1.0, pinBoxAfterEquilibration=True)


@pytest.mark.slow
@pytest.mark.parametrize("pinned", [True, False])
def test_the_box_of_a_compound_relaxes_and_can_be_pinned(pinned):
    simulation = buildSolvatedModelCompound(
        amber_input("CYS"), CpHForceField(_XML, "tip3p.xml"), minimizeIterations=25, seed=5,
        pressure=1.0 * u.bar, barostatInterval=5, equilibrationSteps=300, pinBoxAfterEquilibration=pinned,
        referenceEnergies=ReferenceEnergies())

    def volume():
        return simulation.context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3)

    # Not the box as addSolvent packs it. (It shrinks as a rule, but in so few steps it may grow as well.)
    start = volume()
    assert start != pytest.approx(2.4**3, rel=1e-6)
    simulation.step(100)
    assert (volume() == start) is pinned
    assert math.isfinite(simulation.context.getState(getEnergy=True).getPotentialEnergy()._value)


def test_a_compound_is_built_with_the_step_the_barostat_and_the_ions_that_were_asked_for():
    # The step was that of the dynamics alone, and a switch went at 2 fs.
    simulation = buildSolvatedModelCompound(
        app.PDBFile(os.path.join(_ROOT, "protonica", "data", "pdbs", "ACE-ASP-NME.pdb")),
        CpHForceField(_XML, "tip3p.xml", "ions_jc_tip3p.xml"), minimize=False, seed=5,
        padding=1.0 * u.nanometer, timestep=1.0 * u.femtosecond, friction=2.0 / u.picosecond, temperature=310 * u.kelvin,
        pressure=1.0 * u.bar, barostatInterval=7, neutralize=True, ionicStrength=0.3 * u.molar, positiveIon="K+",
        negativeIon="Cl-", platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    dynamics, switch = (simulation.compoundIntegrator.getIntegrator(i) for i in range(2))
    assert dynamics.getStepSize() == switch.getStepSize() == 1.0 * u.femtosecond
    assert dynamics.getFriction() == 2.0 / u.picosecond and simulation.temperature == pytest.approx(310.0)
    barostat, = [force for force in simulation.system.getForces() if isinstance(force, mm.MonteCarloBarostat)]
    assert barostat.getFrequency() == 7 and barostat.getDefaultTemperature() == 310 * u.kelvin
    ions = [atom.element.symbol for residue in simulation.topology.residues() for atom in residue.atoms()
            if len(residue) == 1]
    assert set(ions) == {"K", "Cl"} and ions.count("K") == ions.count("Cl") + 1       # against the aspartate


def test_the_hydrogens_of_a_model_compound_are_placed_on_its_platform(monkeypatch):
    """
    ``platform=`` is for the hydrogens as it is for the simulation. Left out there, OpenMM places
    them on the fastest platform it finds: a GPU of the node, which the run may not have been given.
    """

    placed = []
    add = app.Modeller.addHydrogens

    def recorded(self, *arguments, **named):
        placed.append(named.get("platform"))
        return add(self, *arguments, **named)

    monkeypatch.setattr(app.Modeller, "addHydrogens", recorded)
    assert _sites_of(_two_compounds(), residues=["LYS"]) == [(4, "LYS", "LYS")]
    assert placed and all(p is not None and p.getName() == "Reference" for p in placed)


def test_the_keywords_of_the_builder_are_gone_from_the_calibration():
    with pytest.raises(TypeError, match="hydrodefXML"):
        buildSolvatedModelCompound(_two_compounds(), CpHForceField(_XML), hydrodefXML="definitions.xml")
    with pytest.raises(TypeError, match="titratableResidues"):
        buildSolvatedModelCompound(_two_compounds(), CpHForceField(_XML), titratableResidues=[1])
    with pytest.raises(TypeError, match="hydrodefXML"):
        calibrateReferenceEnergies({}, forcefieldFiles=[_XML, "tip3p.xml"], hydrodefXML="definitions.xml")


# --- MBAR estimator + macrostate (Boltzmann) combination of degenerate microstates ----------

def _kt(temperature):
    return u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin) * temperature


@pytest.mark.parametrize("apart, n", [(1.5, 4000), (6.0, 50)], ids=["close", "hardly meeting"])
def test_mbar_reduces_to_bar_for_two_states(apart, n):
    # MBAR with K=2 must reproduce BAR exactly on the same reduced potentials (harmonic states).
    rng = np.random.default_rng(3)
    xk = np.array([0.0, apart])
    ck = np.array([0.0, 1.234])
    s0 = rng.normal(xk[0], 1.0, n)
    s1 = rng.normal(xk[1], 1.0, n)
    x = np.concatenate([s0, s1])
    u_kn = 0.5 * (x[None, :] - xk[:, None]) ** 2 + ck[:, None]
    f = mbar(u_kn, [n, n])
    wf = (0.5 * (s0 - xk[1]) ** 2 + ck[1]) - (0.5 * (s0 - xk[0]) ** 2 + ck[0])
    wr = (0.5 * (s1 - xk[0]) ** 2 + ck[0]) - (0.5 * (s1 - xk[1]) ** 2 + ck[1])
    dF_bar, _ = bar(wf, wr)
    assert (f[-1] - f[0]) == pytest.approx(dF_bar, abs=1e-6)


def test_boltzmann_combine_single_microstate_is_identity():
    dg, std, w = boltzmannCombineReferenceEnergies([-153.6], [0.45], temperature=298.15)
    assert dg == pytest.approx(-153.6)
    assert std == pytest.approx(0.45)
    assert list(w) == pytest.approx([1.0])


def test_boltzmann_combine_degenerate_is_entropy_free_and_shrinks_error():
    T = 298.15
    d, sigma = -154.0, 0.4
    dg, std, w = boltzmannCombineReferenceEnergies([d] * 4, [sigma] * 4, temperature=T)
    # Degeneracy-free convention (log-MEAN-exp): the degenerate limit returns d EXACTLY -- no
    # +kT ln N from how many microstates represent the macrostate. The rotamer entropy lives in
    # SingleSiteMove's uniform-macro/uniform-micro proposal, not in the reference (pairing the
    # entropy-including sum with that kernel double-counted it: the kT ln 4 carboxylate bias the
    # pH = pKa validation caught, 2026-09).
    assert dg == pytest.approx(d)
    assert list(w) == pytest.approx([0.25, 0.25, 0.25, 0.25])
    # Equal weights 1/4 => sigma_macro = sqrt(4 (sigma/4)^2) = sigma/2 (averaging shrinks error).
    assert std == pytest.approx(sigma / 2.0)


def test_boltzmann_combine_matches_direct_macrostate_free_energy_minus_entropy():
    # Independent ground truth: the textbook macrostate G = -kT ln sum exp(-G_i/kT) with a
    # NON-zero deprotonated reference (so the G_deprot cancellation is exercised), then the
    # convention's bookkeeping: the stored reference is the PHYSICAL macrostate value minus
    # kT ln N (see boltzmannCombineReferenceEnergies' docstring).
    T = 298.15
    kt = _kt(T)
    G_deprot = 5.0
    G = np.array([10.0, 12.0, 10.0, 13.5])                 # microstate free energies
    G_prot_macro = -kt * math.log(float(np.sum(np.exp(-G / kt))))
    physical = G_deprot - G_prot_macro                     # macrostate-resolved deprotonation FE
    dgref_i = G_deprot - G                                 # per-microstate charging FEs
    dg, _std, w = boltzmannCombineReferenceEnergies(dgref_i, [0.0] * 4, temperature=T)
    assert dg == pytest.approx(physical - kt * math.log(4))
    # Dominated by the two most stable (lowest-G, equal) microstates.
    assert w[0] == pytest.approx(w[2])
    assert w[0] + w[2] > 0.7


def test_boltzmann_combine_nan_error_propagates():
    dg, std, _w = boltzmannCombineReferenceEnergies([-80.0, -82.0], [float("nan"), 0.3], 298.15)
    assert math.isfinite(dg)
    assert math.isnan(std)


def test_boltzmann_combine_weights_sum_to_one_and_bounds():
    deltas = [-150.0, -152.0, -151.0, -158.0]
    dg, _s, w = boltzmannCombineReferenceEnergies(deltas, [0.0] * 4, temperature=298.15)
    assert w.sum() == pytest.approx(1.0)
    assert np.all(w > 0.0) and np.all(w <= 1.0)
    # Degeneracy-free (log-mean-exp) bounds: no lower than the full-degeneracy discount below
    # the best microstate, no higher than the best microstate itself.
    kt = _kt(298.15)
    assert max(deltas) - kt * math.log(len(deltas)) - 1e-9 <= dg <= max(deltas) + 1e-9


def test_boltzmann_combine_order_invariant():
    a = boltzmannCombineReferenceEnergies([-150.0, -152.0, -158.0], [0.4, 0.5, 0.6], 298.15)
    b = boltzmannCombineReferenceEnergies([-158.0, -150.0, -152.0], [0.6, 0.4, 0.5], 298.15)
    assert a[0] == pytest.approx(b[0])                       # dG_macro is order-invariant
    assert a[1] == pytest.approx(b[1])                       # ... and so is its error
    assert sorted(a[2]) == pytest.approx(sorted(b[2]))       # same weight multiset


def test_boltzmann_combine_dominated_by_most_stable_microstate():
    # One microstate far more stable (much larger dG_ref) than the rest -> it carries ~all weight;
    # the degeneracy-free value is that microstate minus the kT ln N mean-normalization.
    dg, std, w = boltzmannCombineReferenceEnergies(
        [-100.0, -160.0, -162.0], [0.5, 0.4, 0.3], temperature=298.15)
    assert w[0] > 0.999
    assert dg == pytest.approx(-100.0 - _kt(298.15) * math.log(3), abs=0.05)
    assert std == pytest.approx(0.5, abs=0.05)               # ... and inherits its error


def test_boltzmann_combine_temperature_broadens_weights():
    deltas = [-150.0, -154.0]
    _c, _sc, w_cold = boltzmannCombineReferenceEnergies(deltas, [0.0, 0.0], temperature=200.0)
    _h, _sh, w_hot = boltzmannCombineReferenceEnergies(deltas, [0.0, 0.0], temperature=600.0)
    # Exact two-state Boltzmann weight: w[0] = sigmoid((dg0 - dg1)/kT) (independent closed form).
    gap = deltas[0] - deltas[1]                              # +4 kJ/mol -> state 0 is the stabler one
    for T, w in ((200.0, w_cold), (600.0, w_hot)):
        p0 = 1.0 / (1.0 + math.exp(-gap / _kt(T)))
        assert w[0] == pytest.approx(p0)
        assert w[1] == pytest.approx(1.0 - p0)
    assert w_cold[0] > w_hot[0] > 0.5                        # and qualitatively: hotter -> toward uniform


def test_boltzmann_combine_error_matches_monte_carlo():
    # The delta-method sigma must match a direct Monte-Carlo propagation of the microstate errors.
    deltas = np.array([-150.0, -152.0, -151.0, -158.0])
    stds = np.array([0.4, 0.5, 0.3, 0.6])
    T = 298.15
    _dg, std_delta, _w = boltzmannCombineReferenceEnergies(deltas, stds, temperature=T)
    kt = _kt(T)
    rng = np.random.default_rng(7)
    draws = rng.normal(deltas, stds, size=(40000, deltas.size))
    shift = np.max(draws / kt, axis=1)
    macro = kt * (shift + np.log(np.sum(np.exp(draws / kt - shift[:, None]), axis=1)))
    assert std_delta == pytest.approx(float(np.std(macro)), rel=0.05)


def test_boltzmann_combine_empty_raises():
    with pytest.raises(ValueError):
        boltzmannCombineReferenceEnergies([], [], temperature=298.15)


# --- MBAR multistate estimator (K > 2), gauge/weights/overlap ------------------------------

def _gaussian_ladder(n_states, spread, tilt, n=4000, seed=0):
    """Harmonic states ``u_k(x) = 0.5 (x - x_k)^2 + c_k`` sampled at ``x ~ N(x_k, 1)``. The mean
    shift ``x_k`` sets window overlap; ``c_k`` is the exact free-energy tilt (``Z_k`` is
    shift-independent, so ``dF = c_last - c_0``). Returns ``(u_kn, N_k, dF_exact)``."""
    rng = np.random.default_rng(seed)
    x_k = np.linspace(0.0, spread, n_states)
    c_k = np.linspace(0.0, tilt, n_states)
    x = np.concatenate([rng.normal(x_k[k], 1.0, n) for k in range(n_states)])
    u_kn = 0.5 * (x[None, :] - x_k[:, None]) ** 2 + c_k[:, None]
    return u_kn, [n] * n_states, tilt


def test_mbar_recovers_multistate_free_energies():
    # The multistate case (K = 6) MBAR is actually for -- recover a known analytic tilt.
    u_kn, N_k, dF = _gaussian_ladder(6, spread=3.0, tilt=2.5, n=5000, seed=1)
    f = mbar(u_kn, N_k)
    assert (f[-1] - f[0]) == pytest.approx(dF, abs=0.1)


def test_mbar_weighs_every_state_by_its_number_of_samples():
    # The windows of a ladder need not be equally long, and a state may have no samples at all: its
    # free energy then comes from those of the others.
    rng = np.random.default_rng(12)
    counts, x_k, c_k = [20000, 200, 0, 6000], np.array([0.0, 1.0, 1.5, 2.0]), np.array([0.0, 1.0, 1.7, -0.5])
    x = np.concatenate([rng.normal(x_k[k], 1.0, n) for k, n in enumerate(counts)])
    u_kn = 0.5 * (x[None, :] - x_k[:, None]) ** 2 + c_k[:, None]
    f = mbar(u_kn, counts)
    assert f == pytest.approx(c_k, abs=0.05)
    assert mbarWeights(u_kn, counts, f).sum(axis=1) == pytest.approx(np.ones(4), abs=1e-5)


def test_mbar_of_one_sampled_state_is_the_exponential_average():
    # The state that was not sampled counted as if it had been, once: 2.47 for 2.41 with 20 samples.
    w = np.random.default_rng(0).normal(3.0, 1.0, 20)
    f = mbar(np.array([np.zeros(20), w]), [20, 0])
    assert f[1] == pytest.approx(-math.log(np.mean(np.exp(-w))), abs=1e-6) == pytest.approx(bar(w, [])[0], abs=1e-6)


@pytest.mark.parametrize("guess", [[0.0, 1.0, 1.7, -0.5], [5.0, -40.0, 60.0, 3.0]], ids=["the answer", "far from it"])
def test_mbar_ends_at_one_answer_whatever_it_starts_from(guess):
    u_kn, N_k, _ = _gaussian_ladder(4, spread=2.0, tilt=1.5, n=2000, seed=3)
    assert mbar(u_kn, N_k, fGuess=np.array(guess)) == pytest.approx(mbar(u_kn, N_k), abs=1e-6)
    assert guess[0] in (0.0, 5.0)                            # what was handed in is left alone


def _asInThePaper(u_kn, N_k, f):
    """The equations of MBAR as they are written: the free energies that follow from ``f``, and are ``f`` at the solution."""
    mixture = np.logaddexp.reduce(np.log(np.asarray(N_k, dtype=float))[:, None] + f[:, None] - u_kn, axis=0)
    new = -np.logaddexp.reduce(-u_kn - mixture, axis=1)
    return new - new[0]


@pytest.mark.parametrize("states, spread, tilt, start, most", [
    (6, 3.0, 2.5, "the ladder", 5), (24, 46.0, -160.0, "the ladder", 5), (60, 150.0, 2000.0, "the ladder", 5),
    (24, 46.0, -160.0, "far off", 25), (24, 60.0, 700.0, "far off", 25), (24, 46.0, -160.0, "shuffled", 25), (8, 20.0, -4000.0, "shuffled", 25)])
def test_mbar_solves_the_equations_of_the_paper_in_few_passes(monkeypatch, states, spread, tilt, start, most):
    # Applied again and again, which is how the equations are written, they take hundreds of passes where neighbors have little in
    # common. The bootstrap of a production run spent hours on that.
    import protonica.calibration._estimators as estimators
    u_kn, N_k, _ = _gaussian_ladder(states, spread=spread, tilt=tilt, n=200, seed=5)
    exact, rng, passes = np.linspace(0.0, tilt, states), np.random.default_rng(2), []
    if start == "shuffled":                                  # (neighbors in the list are none, and tell each other nothing)
        order = rng.permutation(states)
        u_kn = u_kn[order][:, (200 * order[:, None] + np.arange(200)).ravel()]
        exact = exact[order] - exact[order[0]]
    for name in ("_mixture", "_fromSamples"):
        monkeypatch.setattr(estimators, name, lambda *arguments, real=getattr(estimators, name): passes.append(1) or real(*arguments))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = mbar(u_kn, N_k, fGuess=rng.normal(0.0, 300.0, states) if start == "far off" else None)
    assert _asInThePaper(u_kn, N_k, f) == pytest.approx(f, abs=1e-8) and len(passes) <= most
    assert f == pytest.approx(exact, abs=6.0)                # (so few samples, so little overlap)
    if states == 6:                                          # (where the slow way is soon done)
        slow = np.zeros(states)
        for _ in range(3000):
            slow = _asInThePaper(u_kn, N_k, slow)
        assert f == pytest.approx(slow, abs=1e-9)


@pytest.mark.parametrize("states, frames, off", [(2, 5, 30.0), (3, 2, 30.0), (4, 3, 20.0), (6, 30, 30.0)])
def test_mbar_gets_there_from_anywhere_with_a_handful_of_samples(states, frames, off):
    # Where Newton's step is taken whatever comes of it, one of four of these goes back and forth for ever.
    for seed in range(12):
        u_kn, N_k, _ = _gaussian_ladder(states, spread=3.0 * (states - 1), tilt=5.0, n=frames, seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            f = mbar(u_kn, N_k, fGuess=np.random.default_rng(100 + seed).normal(0.0, off, states), maxIterations=40)
        assert _asInThePaper(u_kn, N_k, f) == pytest.approx(f, abs=1e-7)


def test_mbar_works_on_the_samples_in_portions(monkeypatch):
    import protonica.calibration._estimators as estimators
    u_kn, N_k, _ = _gaussian_ladder(5, spread=8.0, tilt=3.0, n=100, seed=6)
    N_k = [100, 0, 100, 100, 100]
    u_kn = np.delete(u_kn, np.s_[100:200], axis=1)
    whole = mbar(u_kn, N_k)
    weights = mbarWeights(u_kn, N_k, whole)
    monkeypatch.setattr(estimators, "_CHUNK", 7)             # (57 portions, and a rest of one)
    assert mbar(u_kn, N_k) == pytest.approx(whole, abs=1e-9)
    assert mbarWeights(u_kn, N_k, whole) == pytest.approx(weights, rel=1e-12)


def test_a_resample_is_solved_without_a_copy_of_the_samples():
    u_kn, N_k, _ = _gaussian_ladder(5, spread=8.0, tilt=3.0, n=300, seed=6)
    f, rng = mbar(u_kn, N_k), np.random.default_rng(8)
    weights = mbarWeights(u_kn, N_k, f)
    for _ in range(5):
        times = np.concatenate([_blockResample(count, 7, rng) for count in N_k])
        change, steps = _changeToSolution(weights, np.asarray(N_k, dtype=float), times)
        copied = np.repeat(np.arange(u_kn.shape[1]), times.astype(int))
        assert steps < 6 and f + change - (f + change)[0] == pytest.approx(mbar(u_kn[:, copied], N_k), abs=1e-6)


def test_states_that_have_nothing_in_common_stay_where_they_were_guessed():
    # Two pairs of states, 100 widths apart: the samples tell the difference within each pair, and nothing of the one between them.
    rng = np.random.default_rng(4)
    x_k, c_k = np.array([0.0, 1.0, 100.0, 101.0]), np.array([0.0, 0.5, 0.0, -0.5])
    u_kn = 0.5 * (np.concatenate([rng.normal(x, 1.0, 5000) for x in x_k])[None, :] - x_k[:, None]) ** 2 + c_k[:, None]
    for guess in (None, np.array([0.0, 0.0, 7.0, 7.0])):
        f = mbar(u_kn, [5000] * 4, fGuess=guess)
        assert (f[1] - f[0], f[3] - f[2]) == (pytest.approx(0.5, abs=0.06), pytest.approx(-0.5, abs=0.06))
        assert 0.5 * (f[2] + f[3]) - 0.5 * (f[0] + f[1]) == pytest.approx(0.0 if guess is None else 7.0, abs=0.05)


def test_mbar_says_when_it_did_not_get_there():
    u_kn, N_k, _ = _gaussian_ladder(24, spread=46.0, tilt=-160.0, n=200, seed=5)
    with pytest.warns(RuntimeWarning, match=r"did not converge to tol=1e-07 within 3 iterations"):
        mbar(u_kn, N_k, fGuess=np.linspace(0.0, 300.0, 24), maxIterations=3)


def test_mbar_gauge_and_weights_normalized():
    u_kn, N_k, _ = _gaussian_ladder(5, spread=2.0, tilt=1.0, n=3000, seed=2)
    f = mbar(u_kn, N_k)
    assert f[0] == pytest.approx(0.0, abs=1e-12)             # gauge f_0 = 0
    w = mbarWeights(u_kn, N_k, f)
    assert w.shape == (5, sum(N_k))
    assert np.allclose(w.sum(axis=1), 1.0)                   # each state's weights sum to 1


def test_mbar_invariant_to_per_sample_energy_shift():
    u_kn, N_k, _ = _gaussian_ladder(4, spread=2.0, tilt=1.5, n=2000, seed=3)
    shift = np.random.default_rng(9).normal(0.0, 10.0, u_kn.shape[1])
    assert np.allclose(mbar(u_kn, N_k), mbar(u_kn + shift[None, :], N_k), atol=1e-6)


def test_mbar_overlap_reflects_state_separation():
    tight, N_k, _ = _gaussian_ladder(5, spread=1.0, tilt=0.0, n=3000, seed=4)
    wide, _, _ = _gaussian_ladder(5, spread=8.0, tilt=0.0, n=3000, seed=4)
    ov_tight = mbarOverlaps(mbarWeights(tight, N_k, mbar(tight, N_k)))
    ov_wide = mbarOverlaps(mbarWeights(wide, N_k, mbar(wide, N_k)))
    assert np.all((ov_tight >= 0.0) & (ov_tight <= 1.0 + 1e-9))
    assert ov_tight.min() > ov_wide.min()                   # closer states overlap more


# --- MBAR uncertainty machinery: integrated autocorrelation time + moving-block bootstrap -----

def test_integrated_autocorr_time_constant_series_is_one():
    # A zero-variance series has no correlation to integrate -> tau defaults to 1.
    assert _integrated_autocorr_time(np.ones(200)) == 1.0


def test_integrated_autocorr_time_short_series_is_one():
    assert _integrated_autocorr_time(np.array([1.0, 2.0, 3.0])) == 1.0    # n < 4 guard


def test_integrated_autocorr_time_white_noise_is_near_one():
    x = np.random.default_rng(0).normal(size=20000)
    tau = _integrated_autocorr_time(x)
    assert 1.0 <= tau < 2.0                                  # uncorrelated -> essentially no IAT


def test_integrated_autocorr_time_grows_with_correlation():
    # AR(1) x_t = phi x_{t-1} + eps has IAT ~ (1 + phi)/(1 - phi); phi=0.8 -> ~9, robustly > 3.
    rng = np.random.default_rng(1)
    phi, n = 0.8, 20000
    x = np.empty(n)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    tau_corr = _integrated_autocorr_time(x)
    tau_white = _integrated_autocorr_time(rng.normal(size=n))
    assert tau_corr > 3.0
    assert tau_corr > tau_white                              # correlated series -> larger IAT


@pytest.mark.parametrize("frames, block", [(20, 4), (24, 6), (23, 6), (3, 10), (5, 5), (1, 1), (0, 4)])
def test_a_resample_has_as_many_frames_as_there_were_in_runs_of_the_length_of_a_block(frames, block):
    # The frames are drawn as runs that begin anywhere, the last one cut off; single ones where there is no room for a run.
    own, theirs = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(20):
        if block < frames:
            begins = own.integers(0, frames - block + 1, size=-(-frames // block))
            expected = [begin + k for begin in begins for k in range(block)][:frames]
        else:
            expected = list(own.integers(0, frames, size=frames)) if frames else []
        times = _blockResample(frames, block, theirs)
        assert times.tolist() == [expected.count(frame) for frame in range(frames)] and times.sum() == frames


@pytest.mark.stochastic
def test_charging_free_energy_mbar_uncertainty_path_populates_diagnostics():
    # The honest-error headline: with real MD frames (>1 per window) and numBootstrap>0, the
    # block-bootstrap std, per-window overlap/effective-size, and the sequential-BAR cross-check
    # must all be populated and sane. Gentle like-charge repulsion keeps the toy MD stable; this
    # targets the uncertainty machinery, not the (separately pinned) fixed-config physics.
    sim, _nb = _toy_charge_sim(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0), r=0.4)
    protocol = CalibrationProtocol(numWindows=5, equilibrationSteps=0, productionSteps=12,
                                   sampleInterval=1, numBootstrap=32, seed=20260728)
    res = chargingFreeEnergyMBAR(sim, 0, 1, protocol)
    assert math.isfinite(res.deltaG)
    assert res.framesPerWindow > 1                         # >1 retained frame per window
    assert res.blockLength >= 1
    assert res.std > 0.0 and math.isfinite(res.std)          # bootstrap produced a real spread
    assert res.nEffMin > 0.0
    assert 0.0 < res.overlapMin < 1.0                       # a genuine cosine overlap, not the 1.0 default
    assert res.barDeltaG == pytest.approx(res.deltaG, abs=5.0)   # BAR cross-check tracks MBAR


@pytest.mark.parametrize("frames, block, told", [
    (12, 3, None),
    (11, 3, "The windows are too short for a standard error: 11 frames in each, in blocks of 3 that may be "
            "correlated. The one reported is too small. Take more samples (CalibrationProtocol.productionSteps)."),
    (1, 2, "The windows are too short for a standard error: 1 frames in each, in blocks of 2 that may be "
           "correlated. Take more samples (CalibrationProtocol.productionSteps)."),        # (there is none)
])
def test_a_window_too_short_for_its_standard_error_is_told_of(monkeypatch, recwarn, frames, block, told):
    import protonica.calibration._charging as calibration
    monkeypatch.setattr(calibration, "_integrated_autocorr_time", lambda _series: block / 2.0)
    sim, _nb = _toy_charge_sim(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0), r=0.4)
    protocol = CalibrationProtocol(numWindows=4, equilibrationSteps=0, productionSteps=frames, sampleInterval=1,
                                   numBootstrap=8, seed=1)
    result = chargingFreeEnergyMBAR(sim, 0, 1, protocol)
    assert (result.framesPerWindow, result.blockLength) == (frames, block)
    assert math.isnan(result.std) if frames == 1 else result.std > 0.0       # (one frame: 0.00 before)
    said = [(w.category, w.filename, str(w.message)) for w in recwarn.list if "too short" in str(w.message)]
    assert said == ([] if told is None else [(RuntimeWarning, __file__, told)])
    recwarn.clear()
    chargingFreeEnergyMBAR(sim, 0, 1, protocol, numBootstrap=0)               # no error is asked for
    assert not [w for w in recwarn.list if "too short" in str(w.message)]


def test_windows_without_overlap_leave_the_free_energy_undetermined():
    # Two states, 40 frames each, every frame 60 to 80 kT higher in the other state. The equations
    # are solved by any small difference, and the iteration that starts at zero ends there, for the
    # data and for every resample of it: 0.00 +/- 0.00. Only the overlap shows it.
    rng = np.random.default_rng(5)
    u_kn = np.zeros((2, 80))
    u_kn[1, :40], u_kn[0, 40:] = rng.uniform(60.0, 80.0, 40), rng.uniform(60.0, 80.0, 40)
    f = mbar(u_kn, [40, 40])
    assert f == pytest.approx([0.0, 0.0], abs=1e-20)
    assert mbarOverlaps(mbarWeights(u_kn, [40, 40], f)) == pytest.approx([0.0], abs=1e-20)


@pytest.mark.parametrize("overlaps, told", [
    ((0.5, 0.012, 0.4), "The windows at lambda = 0.333333 and 0.666667 hardly overlap (overlapMin is 0.012, on a scale "
                        "from 0 to 1): the samples do not tell the free energy between them, and the standard error "
                        "does not show it. Take more windows (CalibrationProtocol.numWindows)."),
    ((0.03, 0.5, 0.4), None)])
def test_a_link_of_the_chain_that_hardly_overlaps_is_told_of(monkeypatch, recwarn, overlaps, told):
    import protonica.calibration._charging as calibration
    monkeypatch.setattr(calibration, "mbarOverlaps", lambda _weights: np.asarray(overlaps))
    sim, _nb = _toy_charge_sim(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0), r=0.4)
    protocol = CalibrationProtocol(numWindows=4, equilibrationSteps=0, productionSteps=4, sampleInterval=1,
                                   numBootstrap=0, seed=1)
    result = chargingFreeEnergyMBAR(sim, 0, 1, protocol)
    assert result.overlapMin == min(overlaps)
    said = [(w.category, w.filename, str(w.message)) for w in recwarn.list if "overlap" in str(w.message)]
    assert said == ([] if told is None else [(RuntimeWarning, __file__, told)])


def test_charging_free_energy_mbar_progress_hook_reports_cumulative_steps():
    # The optional progress hook streams (steps_done, total_steps) SEVERAL times per window (so a
    # long window still updates), monotonically, ending at 100%. Deterministic regardless of the MD.
    sim, _nb = _toy_charge_sim(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0), r=0.4)
    protocol = CalibrationProtocol(numWindows=4, equilibrationSteps=0, productionSteps=4,
                                   sampleInterval=1, numBootstrap=0, seed=1)
    calls = []
    chargingFreeEnergyMBAR(sim, 0, 1, protocol, progress=lambda done, total: calls.append((done, total)))
    total = 4 * (0 + 4 * 1)                                  # numWindows * (equil + n_samples*interval)
    assert calls, "progress hook never fired"
    assert all(t == total for _d, t in calls)               # total is constant
    steps = [d for d, _t in calls]
    assert steps == sorted(steps)                           # monotonic non-decreasing
    assert steps[-1] == total                               # ends at 100%
    assert len(calls) > protocol.numWindows                  # sub-window granularity, not once/window


def test_the_ukn_dump_keeps_the_names_of_its_arrays(tmp_path):
    # The arrays of the dump are named by the keywords of the call that writes them, so they are the
    # file's names and not the API's: a dump written before the API was renamed, and the offline
    # analysis that reads it, must go on agreeing. (The rename of the API changed one of them.)
    sim, _nb = _toy_charge_sim(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0), r=0.4)
    protocol = CalibrationProtocol(numWindows=4, equilibrationSteps=0, productionSteps=4,
                                   sampleInterval=1, numBootstrap=0, seed=1)
    path = str(tmp_path / "ukn.npz")
    chargingFreeEnergyMBAR(sim, 0, 1, protocol, uknPath=path)
    with np.load(path) as dump:
        assert sorted(dump.files) == ["N_k", "block_len", "lambdas", "rt_kJ_per_mol", "stride", "u_kn",
                                      "volumes_nm3"]


# --- macrostateChargingFreeEnergy orchestrator (fixed config -> exact) --------------------

def _degenerate_microstate_sim(r=0.3):
    """Two point charges; a site with TWO IDENTICAL protonated microstates + one discharged
    deprotonated state (Reference platform). Fixed config -> charging FEs are exact energy
    differences, so combining the two equal microstates must add exactly kT ln 2."""
    system = mm.System()
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.1, 0.0)
    system.addForce(nb)
    protonated = [_atom("A", 0, 0.5), _atom("B", 1, -0.5)]
    site = TitrationSite(
        residueIndex=0, residueName="AS4", currentState=0,
        protonationStates=[
            ProtonationState(atoms=protonated, protonCount=1),
            ProtonationState(atoms=[_atom("A", 0, 0.5), _atom("B", 1, -0.5)], protonCount=1),
            ProtonationState(atoms=[_atom("A", 0, 0.0), _atom("B", 1, 0.0)], protonCount=0),
        ],
    )
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                        platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(r, 0, 0)] * u.nanometer)
    return sim, nb


def test_macrostate_charging_free_energy_single_state_matches_energy_difference():
    sim, nb = _toy_charge_sim(q_prot=(0.5, -0.5), q_deprot=(0.0, 0.0), r=0.3)
    expected = _direct_energy_difference(sim, nb)
    m = macrostateChargingFreeEnergy(sim, [0], 1, _fixed_config_protocol())
    assert m.deltaG == pytest.approx(expected, abs=1e-2)    # reduces to one MBAR charging FE
    assert [s for s, _r in m.microstates] == [0]
    assert m.weights == pytest.approx([1.0])
    assert m.overlapMin == m.microstates[0][1].overlapMin


def test_macrostate_charging_free_energy_combines_degenerate_microstates():
    sim, _nb = _degenerate_microstate_sim(r=0.3)
    protocol = _fixed_config_protocol()
    single = macrostateChargingFreeEnergy(sim, [0], 2, protocol).deltaG
    m = macrostateChargingFreeEnergy(sim, [0, 1], 2, protocol)
    # Two identical microstates -> the degeneracy-free combination returns the microstate value
    # itself (log-MEAN-exp: no +kT ln 2), with 50/50 weights.
    assert m.deltaG == pytest.approx(single, abs=1e-2)
    assert [s for s, _r in m.microstates] == [0, 1]
    assert m.weights == pytest.approx([0.5, 0.5], abs=1e-3)
    assert sum(m.weights) == pytest.approx(1.0)


# --- channelMicrostates / titratableProtonName / carboxylateSymmetryReport --------------

def _carboxylate_site():
    """AS4-like: a deprotonated state plus four protonated microstates, each with exactly one of
    the four carboxyl dummy protons charged (syn: HD11/HD21, H-O-C=O ~0 deg, the dominant
    rotamer; anti: HD12/HD22, ~180 deg -- see carboxylateSymmetryReport's naming note)."""
    protons = ["HD11", "HD12", "HD21", "HD22"]
    states = [ProtonationState(atoms=[_atom(p, i, 0.0) for i, p in enumerate(protons)], protonCount=0)]
    for on in protons:
        states.append(ProtonationState(
            atoms=[_atom(p, i, 0.42 if p == on else 0.0) for i, p in enumerate(protons)], protonCount=1))
    return TitrationSite(residueIndex=0, residueName="AS4", currentState=0, protonationStates=states)


def _fake_mbar(dg, std):
    """An MbarChargingResult carrying only the fields the symmetry check reads (deltaG, std)."""
    return MbarChargingResult(dg, std, 0.5, 100.0, 10, 2, dg)


def test_channel_microstates_default_spans_all_max_proton_states():
    prots, deprot = channelMicrostates(_carboxylate_site(), "default")
    assert prots == [1, 2, 3, 4]                             # the four protonated microstates
    assert deprot == 0                                       # the fully deprotonated state


def test_channel_microstates_named_channel_is_single_pair():
    prots, deprot = channelMicrostates(_histidine_site(), "HD1")
    assert prots == [0]                                      # HIP (fully protonated) ...
    assert deprot == 2                                       # ... -> HIE (HD1 removed)


# --- channelEdges / combineChannel / channelChargingFreeEnergy --------------------------

def _invertomer_site():
    """NPRO-like: one protonated state (both amine protons) and two neutral microstates, one per
    nitrogen invertomer (H3 a dummy, or H2 a dummy with H3 carrying H2's charge)."""
    names = ["N", "H2", "H3"]

    def state(charges, count):
        return ProtonationState(atoms=[_atom(n, i, q) for i, (n, q) in enumerate(zip(names, charges))],
                                protonCount=count)
    return TitrationSite(residueIndex=0, residueName="NPRO", currentState=0, protonationStates=[
        state((-0.2, 0.3, 0.3), 2), state((-0.5, 0.3, 0.0), 1), state((-0.5, 0.0, 0.3), 1)])


def _invertomer_sim(r=0.3, q_second=(0.05, -0.05)):
    """Two point charges; one charged (protonated) state and TWO differently discharged
    deprotonated microstates (Reference platform, fixed configuration), so each edge's charging
    free energy is an exact energy difference and the two deprotonated microstates differ."""
    system = mm.System()
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.1, 0.0)
    system.addForce(nb)
    site = TitrationSite(
        residueIndex=0, residueName="NPRO", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[_atom("A", 0, 0.5), _atom("B", 1, -0.5)], protonCount=1),
            ProtonationState(atoms=[_atom("A", 0, 0.0), _atom("B", 1, 0.0)], protonCount=0),
            ProtonationState(atoms=[_atom("A", 0, q_second[0]), _atom("B", 1, q_second[1])], protonCount=0),
        ],
    )
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                        platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(r, 0, 0)] * u.nanometer)
    return sim, site


def _state_energies(sim, states):
    """The first site's potential energy in each of ``states`` at the current configuration."""
    lambdas = sim._lambdas
    saved = {name: sim.context.getParameter(name) for name in lambdas.siteNames(0)}
    energies = []
    for state in states:
        lambdas.setState(sim.context, 0, state)
        energies.append(sim.context.getState(getEnergy=True).getPotentialEnergy()
                        .value_in_unit(u.kilojoule_per_mole))
    for name, value in saved.items():                        # put the site back as it was found
        sim.context.setParameter(name, value)
    return energies


def test_channel_edges_carboxylate_runs_over_its_protonated_microstates():
    assert channelEdges(_carboxylate_site(), "default") == ([(1, 0), (2, 0), (3, 0), (4, 0)], "protonated")


def test_channel_edges_proline_amine_runs_over_its_two_invertomers():
    assert channelEdges(_invertomer_site(), "default") == ([(0, 1), (0, 2)], "deprotonated")


def test_channel_edges_single_pair_and_named_channel_are_protonated_side():
    assert channelEdges(_single_proton_site(), "default") == ([(0, 1)], "protonated")
    assert channelEdges(_histidine_site(), "HD1") == ([(0, 2)], "protonated")    # HIP -> HIE


def test_channel_edges_refuses_a_channel_degenerate_on_both_sides():
    site = _invertomer_site()
    site.protonationStates.insert(1, site.protonationStates[0])   # a second protonated microstate
    with pytest.raises(NotImplementedError):
        channelEdges(site, "default")


def test_channel_microstates_points_a_degenerate_deprotonated_form_to_channel_edges():
    with pytest.raises(NotImplementedError, match="channelEdges"):
        channelMicrostates(_invertomer_site(), "default")


def test_combine_channel_protonated_side_is_the_boltzmann_combination():
    deltas, stds = [10.0, 12.0, 11.0], [0.3, 0.4, 0.5]
    got = combineChannel(deltas, stds, 298.15, "protonated")
    want = boltzmannCombineReferenceEnergies(deltas, stds, 298.15)
    assert got[0] == pytest.approx(want[0])
    assert got[1] == pytest.approx(want[1])
    assert list(got[2]) == pytest.approx(list(want[2]))


def test_combine_channel_deprotonated_side_matches_direct_macrostate_free_energy_plus_entropy():
    # Independent ground truth: one protonated state (a NON-zero free energy, so its cancellation
    # is exercised) and two deprotonated microstates. The physical macrostate deprotonation free
    # energy is G_deprot_macro - G_prot with G_deprot_macro = -kT ln sum exp(-G_j/kT); the
    # degeneracy-free reference adds kT ln N back, since SingleSiteMove's within-macrostate 1/g
    # divides the neutral form's two invertomers out as it does a carboxylic acid's four placements.
    T = 298.15
    kt = _kt(T)
    G_prot = 4.0
    G = np.array([10.0, 11.5])
    physical = -kt * math.log(float(np.sum(np.exp(-G / kt)))) - G_prot
    dg, _std, w = combineChannel(G - G_prot, [0.0, 0.0], T, "deprotonated")
    assert dg == pytest.approx(physical + kt * math.log(2))
    assert w[0] > w[1]                                       # the more stable invertomer dominates
    assert sum(w) == pytest.approx(1.0)


def test_combine_channel_deprotonated_side_reduces_to_the_microstate_value_when_degenerate():
    sigma = 0.6
    dg, std, w = combineChannel([25.0, 25.0], [sigma, sigma], 298.15, "deprotonated")
    assert dg == pytest.approx(25.0)                         # no kT ln 2 from the representation
    assert list(w) == pytest.approx([0.5, 0.5])
    assert std == pytest.approx(sigma / math.sqrt(2.0))


def test_combine_channel_rejects_an_unknown_side():
    with pytest.raises(ValueError):
        combineChannel([1.0], [0.1], 298.15, "both")


def test_channel_charging_free_energy_combines_the_deprotonated_invertomers():
    sim, site = _invertomer_sim()
    e0, e1, e2 = _state_energies(sim, [0, 1, 2])
    temperature = sim.temperature
    edges, side = channelEdges(site, "default")
    m = channelChargingFreeEnergy(sim, edges, side, _fixed_config_protocol())
    want = combineChannel([e1 - e0, e2 - e0], [0.0, 0.0], temperature, "deprotonated")[0]
    assert m.deltaG == pytest.approx(want, abs=1e-2)
    assert [s for s, _r in m.microstates] == [1, 2]          # each edge listed by its invertomer
    assert m.microstates[0][1].deltaG == pytest.approx(e1 - e0, abs=1e-2)
    assert m.microstates[1][1].deltaG == pytest.approx(e2 - e0, abs=1e-2)
    assert m.weights[1] > m.weights[0] > 0.2                  # state 2 keeps some charge: more stable


def test_channel_charging_free_energy_protonated_side_is_the_macrostate_combination():
    sim, _nb = _degenerate_microstate_sim(r=0.3)
    protocol = _fixed_config_protocol()
    m = channelChargingFreeEnergy(sim, [(0, 2), (1, 2)], "protonated", protocol)
    ref = macrostateChargingFreeEnergy(sim, [0, 1], 2, protocol)
    assert m.deltaG == pytest.approx(ref.deltaG, abs=1e-6)
    assert [s for s, _r in m.microstates] == [0, 1]


def test_channel_charging_free_energy_refuses_edges_that_do_not_share_the_other_state():
    sim, _site = _invertomer_sim()
    with pytest.raises(ValueError):
        channelChargingFreeEnergy(sim, [(0, 1), (2, 1)], "deprotonated", _fixed_config_protocol())
    with pytest.raises(ValueError):
        channelChargingFreeEnergy(sim, [(0, 1), (0, 2)], "protonated", _fixed_config_protocol())


def test_calibrate_site_combines_a_deprotonated_degenerate_default_channel():
    sim, _site = _invertomer_sim()
    e0, e1, e2 = _state_energies(sim, [0, 1, 2])
    temperature = sim.temperature
    dg, _std = calibrateSite(sim, _fixed_config_protocol(), keys=["default"])["default"]
    want = combineChannel([e1 - e0, e2 - e0], [0.0, 0.0], temperature, "deprotonated")[0]
    assert dg == pytest.approx(want, abs=1e-2)


def test_titratable_proton_name_identifies_the_charged_proton():
    site = _carboxylate_site()
    names = ["HD11", "HD12", "HD21", "HD22"]
    titratable = set(names)
    assert titratableProtonName(site.protonationStates[1], names, titratable) == "HD11"
    assert titratableProtonName(site.protonationStates[0], names, titratable) is None   # deprotonated


def test_carboxylate_symmetry_report_groups_rotamers_and_passes_when_consistent():
    # OD1 (HD11/HD12) vs OD2 (HD21/HD22) agree within each rotamer -> consistent.
    named = [(1, _fake_mbar(-150.0, 0.5), "HD11"), (3, _fake_mbar(-150.2, 0.5), "HD21"),   # syn
             (2, _fake_mbar(-148.0, 0.5), "HD12"), (4, _fake_mbar(-148.1, 0.5), "HD22")]   # anti
    rep = carboxylateSymmetryReport(named)
    assert rep["consistent"] is True
    assert set(rep["syn"]["states"]) == {1, 3}
    assert set(rep["anti"]["states"]) == {2, 4}
    assert rep["syn"]["within_tolerance"] and rep["anti"]["within_tolerance"]
    assert rep["threshold_sigma"] == 2.5


def test_carboxylate_symmetry_report_flags_inconsistent_rotamer():
    # The syn OD1/OD2 pair differs by 10 kJ/mol >> threshold -> flagged as under-converged.
    named = [(1, _fake_mbar(-150.0, 0.3), "HD11"), (3, _fake_mbar(-160.0, 0.3), "HD21"),
             (2, _fake_mbar(-148.0, 0.3), "HD12"), (4, _fake_mbar(-148.1, 0.3), "HD22")]
    rep = carboxylateSymmetryReport(named)
    assert rep["consistent"] is False
    assert rep["syn"]["within_tolerance"] is False
    assert rep["anti"]["within_tolerance"] is True


def test_carboxylate_symmetry_report_none_when_not_four_microstates():
    assert carboxylateSymmetryReport([(0, _fake_mbar(-1.0, 0.1), "HG")]) is None


# ---------------------------------------------------------------------------
# mbarStride and the sampling interval that lets it keep every frame
# ---------------------------------------------------------------------------

def test_the_stride_defaults_to_keeping_everything_and_is_overridable():
    """It rides on the protocol so it reaches chargingFreeEnergyMBAR through
    macrostateChargingFreeEnergy, which passes nothing else."""
    assert CalibrationProtocol().mbarStride == 1
    assert CalibrationProtocol(mbarStride=4).mbarStride == 4


def test_the_autocorrelation_estimator_is_biased_on_a_few_hundred_points():
    """Why the cap-binding test averages over windows instead of thresholding one of them: on a
    genuinely uncorrelated series this estimator still returns a block length of 3 about 44% of
    the time, so a single window at the floor proves nothing."""
    rng = np.random.default_rng(1)
    blocks = [math.ceil(2.0 * _integrated_autocorr_time(rng.standard_normal(257)))
              for _ in range(2000)]
    assert 0.3 < np.mean([b >= 3 for b in blocks]) < 0.6
    # The tail reaches 5 or 6 in well under 1% of trials, so a single window showing a long block
    # is within chance while the mean over windows stays tightly determined.
    assert np.percentile(blocks, 99) <= 4
    assert np.mean([b >= 5 for b in blocks]) < 0.01


def test_the_mean_estimate_over_windows_separates_correlated_from_not():
    """The threshold the cap-binding test uses: uncorrelated gives mean IAT ~1.09, while a lag-1
    correlation of only 0.1 already gives ~1.31, so 1.20 sits cleanly between them."""
    rng = np.random.default_rng(4)
    white = np.mean([_integrated_autocorr_time(rng.standard_normal(257)) for _ in range(24)])
    corr = []
    for _ in range(24):
        x = np.zeros(257)
        for i in range(1, 257):
            x[i] = 0.1 * x[i - 1] + rng.standard_normal()
        corr.append(_integrated_autocorr_time(x))
    assert white < 1.20 < np.mean(corr)


def test_the_correlation_time_is_measured_on_the_difference_not_the_total():
    """The estimate depends on u_j(x) - u_k(x), where the bulk solvent cancels; timing the total
    reduced potential instead measures solvent relaxation the answer does not depend on, which
    overstated the correlation time roughly eightfold on a capped cysteine."""
    rng = np.random.default_rng(5)
    n_states, frames = 4, 200
    bulk = np.cumsum(rng.standard_normal(frames))          # a slow, shared drift
    local = rng.standard_normal((frames, n_states))        # fast, per-window
    samples = [bulk[:, None] + local for _ in range(n_states)]
    total = _integrated_autocorr_time(samples[0][:, 0])
    delta = _integrated_autocorr_time(_window_delta(samples, 0, n_states))
    assert delta < total                                   # the shared drift cancels in the difference


@pytest.mark.parametrize("phi, min_block", [(0.5, 3), (0.9, 10)])
def test_a_correlated_retained_series_stays_above_the_floor(phi, min_block):
    """A run whose retained frames are still correlated is sampling-limited, not cap-limited, and
    must not be reported as the latter."""
    rng = np.random.default_rng(2)
    x = np.zeros(257)
    for i in range(1, len(x)):
        x[i] = phi * x[i - 1] + rng.standard_normal()
    assert math.ceil(2.0 * _integrated_autocorr_time(x)) >= min_block


def test_the_result_reports_stride_one_by_default():
    """--combine rebuilds results from task files written before the field existed."""
    assert MbarChargingResult(-1.0, 0.1, 0.5, 100.0, 10, 2, -1.0).stride == 1


def test_the_default_sampling_interval_clears_the_measured_correlation_time():
    """mbarStride keeps every sample, which is only sound while sampleInterval sits above the
    correlation time. Measured on GPU for a capped CYS: 0.20 ps at lambda 0, rising to 0.37 ps at
    lambda 0.9. The 500-step default is 1 ps at the 2 fs timestep, a factor of 2.7 above the worst
    of those, so consecutive samples are independent to about 7%."""
    worst_tau_ps = 0.37
    interval_ps = CalibrationProtocol().sampleInterval * 2.0 / 1000.0
    assert CalibrationProtocol().mbarStride == 1
    assert interval_ps / worst_tau_ps > 2.0


def test_a_macrostate_reports_the_coarsest_stride_its_microstates_used():
    fine = MbarChargingResult(-1.0, 0.1, 0.5, 100.0, 10, 2, -1.0, 1)
    coarse = MbarChargingResult(-1.0, 0.1, 0.5, 100.0, 10, 4, -1.0, 7)
    assert MacrostateReference(-1.0, 0.1, [0.5, 0.5], [(0, fine), (1, fine)]).stride == 1
    assert MacrostateReference(-1.0, 0.1, [0.5, 0.5], [(0, fine), (1, coarse)]).stride == 7


def test_a_macrostate_was_sampled_in_boxes_of_a_mean_volume():
    results = [MbarChargingResult(-1.0, 0.1, 0.5, 100.0, 10, 2, -1.0, volumeMean=volume) for volume in (20.0, 30.0, 40.0)]
    assert MacrostateReference(-1.0, 0.1, [0.8, 0.1, 0.1], list(enumerate(results))).volumeMean == pytest.approx(30.0)
    assert math.isnan(MacrostateReference(-1.0, 0.1, [], []).volumeMean)


# ---------------------------------------------------------------------------
# The box: how much of it is water
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cysteineInWater():
    """Capped cysteine in a cube of 2.4 nm, as addSolvent packs it, with a barostat that will let it relax."""
    return buildSolvatedModelCompound(amber_input("CYS"), CpHForceField(_XML, "tip3p.xml"), minimize=False, seed=5, pressure=1.0,
                                      barostatInterval=10_000, platform=Platform.getPlatformByName("Reference"))


def _resize(context, factor):
    """Make a box ``factor`` times as wide, with its molecules as much further apart, as a barostat does."""
    state = context.getState(getPositions=True)
    positions = state.getPositions(asNumpy=True)._value.copy()
    for molecule in map(list, context.getMolecules()):
        positions[molecule] += (factor - 1.0) * positions[molecule].mean(axis=0)
    context.setPeriodicBoxVectors(*(factor * state.getPeriodicBoxVectors(asNumpy=True)))
    context.setPositions(positions)


def test_the_offset_of_a_box_is_that_of_the_water_it_lacks(cysteineInWater, tmp_path):
    simulation = cysteineInWater
    waters = sum(residue.name == "HOH" for residue in simulation.topology.residues())
    solute = sum(atom.element.mass._value for atom in simulation.topology.atoms() if atom.residue.name != "HOH")
    atOneBar = waters / WATER_DENSITIES["tip3p"] + 0.73 * solute / 602.214       # nm^3, of water and of cysteine
    perDensity = 2.2235 / (8.31446e-3 * 298.15 * math.log(10.0))                 # 0.390, as the guide has it
    # The mean volume of a run may be given. As addSolvent has packed it, the box is too large to be one.
    packed = simulation.context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3)
    assert packed > 1.03 * atOneBar
    with pytest.raises(ValueError, match="at 1 bar its contents take up about .* let the box relax at constant pressure"):
        boxOffset(simulation, volume=packed)
    for given in (atOneBar, atOneBar * u.nanometer**3, 1000 * atOneBar * u.angstrom**3):
        assert boxOffset(simulation, volume=given) == pytest.approx(perDensity * (32.3 - waters / atOneBar), rel=1e-5)
    assert boxOffset(simulation, volume=1.01 * atOneBar) > boxOffset(simulation, volume=atOneBar)     # less water, a higher pKa
    volume = 0.985 * atOneBar
    _resize(simulation.context, (volume / packed) ** (1 / 3))
    assert boxOffset(simulation) == pytest.approx(perDensity * (32.3 - waters / volume), rel=1e-5)
    # A run writes it down with every record, in the box and at the temperature of that step.
    simulation.pH = 8.5
    log, frames = str(tmp_path / "states.pro"), str(tmp_path / "frames.pro")
    simulation.reporters += [ProtonationReporter(log, 1), FrameLogReporter(app.XTCReporter(str(tmp_path / "traj.xtc"), 1), frames)]
    simulation.step(1)
    first = boxOffset(simulation)
    _resize(simulation.context, 1.01)
    dynamics = simulation.compoundIntegrator.getIntegrator(0)
    dynamics.setTemperature(330 * u.kelvin)
    simulation.step(1)
    second = boxOffset(simulation)
    assert second == pytest.approx(perDensity * 298.15 / 330.0 * (32.3 - waters / (1.01**3 * volume)), rel=1e-4)
    _resize(simulation.context, (packed / volume) ** (1 / 3) / 1.01)
    dynamics.setTemperature(298.15 * u.kelvin)
    while simulation.reporters:
        simulation.reporters.pop().close()
    assert abs(second - first) > 0.1
    for path in (log, frames):
        assert [record["boxOffset"] for record in loadLog(path)["records"]] == pytest.approx([first, second])
    point = TitrationCurves.fromLogs(log, burnin=0.0).sites[0].points[0]
    assert point.boxOffset == pytest.approx((first + second) / 2) and (point.pH, point.correctedPH) == (8.5, 8.5 - point.boxOffset)


def test_the_hybrid_engine_has_no_offset():
    simulation = buildSolvatedModelCompound(amber_input("CYS"), CpHForceField(_XML, "tip3p.xml"), minimize=False,
                                            engine=HybridGBEngine(), platform=Platform.getPlatformByName("Reference"))
    assert boxOffset(simulation) == boxOffset(simulation, volume=100.0) == 0.0


# Molecules: the names of the residue and its atoms, their elements, and the volume (nm^3) that one takes up in water.
_WATER = (("HOH", "O", "H1", "H2"), "OHH", 1 / WATER_DENSITIES["tip3p"])
_LIPID = (("POP", "P", "C1", "C2"), "PCC", 0.73 * 55.0 / 602.2)
_PROTEIN = (("AS4", "N", "CA", "C", "OD1"), "NCCO", 0.73 * 54.03 / 602.2)
_SODIUM = (("NA", "NA"), ["Na"], 0.30 * 22.99 / 602.2)
_NUCLEOTIDE = (("DA", "P", "C4'", "O4'"), "PCO", 0.55 * 58.98 / 602.2)
_CAP = (("ACE", "C", "O", "CH3"), "COC", 0.73 * 40.02 / 602.2)


def _boxed(*contents, table=None, method=mm.NonbondedForce.PME, size=1.0, barostat=True, oxygen=0.3150752, temperature=298.15):
    """
    What boxOffset() asks of a simulation: a box with so many molecules of each kind, 2900 waters if none are named, ``size`` times
    as large as they are in water at 1 bar.
    """
    topology, system, force = app.Topology(), mm.System(), mm.NonbondedForce()
    chain, contents = topology.addChain(), contents or ((*_WATER, 2900),)
    for names, elements, _, count in contents:
        for _ in range(count):
            residue = topology.addResidue(names[0], chain)
            for name, element in zip(names[1:], elements):
                element = app.Element.getBySymbol(element)
                topology.addAtom(name, element, residue)
                system.addParticle(element.mass)
                force.addParticle(-0.834 if name == "O" else 0.417, oxygen if name == "O" else 1.0, 0.635968 if name == "O" else 0.0)
    force.setNonbondedMethod(method)
    system.addForce(force)
    if barostat:
        system.addForce(mm.MonteCarloBarostat(1.0 * u.bar, 298.15 * u.kelvin))
    volume = size * sum(own * count for _, _, own, count in contents)
    state = types.SimpleNamespace(getPeriodicBoxVolume=lambda: volume * u.nanometer**3)
    return types.SimpleNamespace(
        topology=topology, system=system, temperature=temperature, volume=volume, context=types.SimpleNamespace(getState=lambda: state),
        getReferenceEnergies=lambda: ReferenceEnergies(waterDensity=32.3) if table is None else table)


@pytest.mark.parametrize("settings, reason", [
    ({"table": ReferenceEnergies()}, "do not say how much water the boxes of their calibration held"),
    ({"method": mm.NonbondedForce.CutoffPeriodic}, r"are no lattice sum \(CutoffPeriodic\)"),
    ({"oxygen": 0.4}, "its water model is not known"),
    ({"contents": [(*_PROTEIN, 5)]}, "its water model is not known .no water"),
    ({"contents": [(*_WATER, 2900), (*_LIPID, 40)]}, "4 % of its mass is neither water, ions, protein nor nucleic acid"),
    ({"size": 1.04, "barostat": False}, r"at 1 bar its contents take up about \d\d\.\d\d nm\^3, and not 9\d\.\d\d nm\^3"),
])
def test_an_offset_that_is_not_known_is_refused_with_the_reason(settings, reason):
    simulation = _boxed(*settings.pop("contents", ()), **settings)
    with pytest.raises(ValueError, match="The offset of this simulation's box is not known: .*" + reason):
        boxOffset(simulation)
    assert _boxOfRun(simulation)[0] is None                           # and its logs do not claim one


@pytest.mark.parametrize("other", [(*_LIPID, 9), (*_SODIUM, 300), (*_PROTEIN, 400), (*_CAP, 40), (*_NUCLEOTIDE, 400)])
def test_ligands_ions_and_chains_leave_the_offset_known(other):
    simulation = _boxed((*_WATER, 2900), other)
    offset = pytest.approx(0.38954 * (32.3 - 2900 / simulation.volume), abs=1e-3)
    assert boxOffset(simulation) == offset and boxOffset(_boxed((*_WATER, 2900), other, barostat=False)) == offset
    assert boxOffset(simulation) > boxOffset(_boxed())                            # (they take the place of water)


@pytest.mark.parametrize("contents", [((*_WATER, 2900),), ((*_WATER, 1000), (*_PROTEIN, 1000)), ((*_WATER, 1000), (*_SODIUM, 5000)),
                                      ((*_WATER, 1000), (*_NUCLEOTIDE, 1000)), ((*_WATER, 1000), (*_CAP, 1000))])
def test_a_box_is_judged_by_the_volume_of_what_it_holds(contents):
    """The formula is for water that is missing, not for thin water, nor for a volume in another unit."""
    simulation = _boxed(*contents)
    for size, known in ((0.001, False), (0.975, False), (0.985, True), (1.015, True), (1.025, False), (1000.0, False)):
        if known:
            assert boxOffset(simulation, volume=size * simulation.volume) == pytest.approx(boxOffset(_boxed(*contents, size=size)))
            continue
        with pytest.raises(ValueError, match="at 1 bar its contents take up about"):
            boxOffset(simulation, volume=size * simulation.volume)
    for nothing in (0.0, -88.0, math.nan):
        with pytest.raises(ValueError, match=rf"and not {nothing:g} nm.*let the box relax at constant pressure\.$"):
            boxOffset(simulation, volume=nothing)
    # The volume of one moment is further from the mean: three standard deviations are 1.2 to 1.6 % in these boxes, 2.3 to 2.6 % with the 2 %.
    far = math.hypot(0.02, 3 * math.sqrt(0.0024 / simulation.volume))
    for size, known in ((0.998 - far, False), (1.002 - far, True), (0.998 + far, True), (1.002 + far, False)):
        held = _boxed(*contents, size=size, barostat=False)
        assert (_boxOfRun(held)[0] is not None) == known
        assert _boxOfRun(_boxed(*contents, size=size))[0] is not None                      # a barostat lets it relax
        assert boxOffset(held, volume=simulation.volume) == boxOffset(simulation)          # the mean, say
        if known:
            assert boxOffset(held) == pytest.approx(0.38954 * (32.3 - contents[0][3] / held.volume), abs=1e-3)
        else:
            with pytest.raises(ValueError, match=r"at 1 bar its contents take up about .*mean volume of a run in which it did \(volume=\)"):
                boxOffset(held)


def test_warm_water_takes_up_more_room():
    warm, cold = (_boxed(size=1.025, temperature=temperature) for temperature in (340.0, 298.15))
    assert boxOffset(warm, volume=warm.volume) == pytest.approx(0.38954 * 298.15 / 340 * (32.3 - 2900 / warm.volume), abs=1e-3)
    with pytest.raises(ValueError, match="at 1 bar its contents take up about"):
        boxOffset(cold, volume=cold.volume)
    # The models differ in how much: at 340 K TIP3P takes up 3.8 % more than at 298 K, and OPC 1.2 %. Each may be 2 % off that.
    for size, known in ((0.997, True), (1.012, True), (1.038, True), (1.055, True), (0.985, False), (1.065, False)):
        if known:
            boxOffset(warm, volume=size * warm.volume / 1.025)
            continue
        with pytest.raises(ValueError, match="at 1 bar its contents take up about"):
            boxOffset(warm, volume=size * warm.volume / 1.025)

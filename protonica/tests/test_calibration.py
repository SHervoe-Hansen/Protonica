"""
Tests for the reference-energy calibration in protonica.calibration.

These tests cover the deterministic parts. The Bennett acceptance-ratio estimator is checked against
analytic work values from offset Gaussian distributions. They also cover the identification of
channels and state pairs, for sites with a single pKa and for the two channels of histidine, both
referenced to the fully protonated form. Further tests cover the finite-size correction, the
self-consistent refine step, the table that a calibration returns and its labels, and the charging
free energy on a fixed configuration, where it is exactly the energy difference.

The values of Delta G_ref for solvated residues need converged explicit-solvent MD. They are not
computed here.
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
    # Gaussian work that obeys the Crooks relation: forward ~ N(dF + s^2/2, s^2) and reverse ~ N(-dF
    # + s^2/2, s^2). BAR must recover dF in reduced units. This also fixes the sign convention.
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
    # With a single deterministic sample in each direction the variance is zero, and dF is exactly
    # the work.
    estimate, _ = bar([3.5], [-3.5], numBootstrap=0)
    assert estimate == pytest.approx(3.5, abs=1e-6)


def test_bar_forward_only_falls_back_to_zwanzig():
    # Without reverse work, BAR must fall back to Zwanzig free-energy perturbation from A, dF = -ln
    # <exp(-w_f)>. This happens when a lambda endpoint yields no reverse samples.
    w = np.array([1.0, 2.0, 0.5, 1.5])
    estimate, std = bar(w, [], numBootstrap=0)
    assert math.isnan(std)
    assert estimate == pytest.approx(-math.log(float(np.mean(np.exp(-w)))))


def test_bar_weights_both_sides_by_sample_count():
    # There are many samples in one direction and few in the other. The BAR equation contains
    # ln(n_f/n_r), and without that term the estimate would be off by half of it, 2.3 here.
    rng = np.random.default_rng(11)
    dF, s = 2.0, 1.0
    w_f = rng.normal(dF + 0.5 * s * s, s, size=100000)
    w_r = rng.normal(-dF + 0.5 * s * s, s, size=1000)
    assert bar(w_f, w_r)[0] == pytest.approx(dF, abs=0.03)
    assert bar(w_r, w_f)[0] == pytest.approx(-dF, abs=0.03)


def test_bar_returns_nan_for_nan_work(recwarn):
    # A work value that is not a number must give nan, without a warning.
    for forward, reverse in (([1.0, math.nan], [0.5]), ([1.0], [math.nan, 0.5])):
        assert all(math.isnan(value) for value in bar(forward, reverse, numBootstrap=5))
    assert not recwarn.list


def test_bar_warns_if_states_do_not_overlap(recwarn):
    # All work values lie between 60 and 80 kT in both directions. Every free energy in between then
    # solves the equation, for the samples and for every resample. The result is 0.0 +/- 0.0, so
    # bar() must warn that the two states hardly overlap.
    rng = np.random.default_rng(3)
    apart = rng.uniform(60.0, 80.0, 40)
    assert bar(apart, apart, numBootstrap=10, rng=rng) == (0.0, 0.0)
    (told,) = recwarn.list
    assert told.category is RuntimeWarning and told.filename == __file__
    assert re.search(r"The two states hardly overlap \([\d.e-]+, on a scale from 0 to 1\)", str(told.message))
    recwarn.clear()
    bar(rng.normal(0.5, 1.0, 50), rng.normal(0.5, 1.0, 50), numBootstrap=10, rng=rng)
    assert not recwarn.list


def test_bar_error_is_nan_for_one_sample_per_side():
    # With one sample per direction, every resample is that sample, so the estimates have no spread.
    # The error must then be nan.
    assert math.isnan(bar([1.0], [0.0], numBootstrap=20)[1])
    assert bar([1.0, 2.0], [0.0], numBootstrap=20, rng=np.random.default_rng(1))[1] > 0.0


def test_bar_reverse_only_falls_back_to_zwanzig():
    # With only reverse work, dF = +ln <exp(-w_r)> (Zwanzig from B).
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
    # subtracting the maximum keeps the result accurate under a large additive shift
    assert _logmeanexp(vals + 1000.0) == pytest.approx(1000.0 + math.log(2.0))


# ---------------------------------------------------------------------------
# Transformation identification
# ---------------------------------------------------------------------------

def _atom(name, index, charge):
    return Atom(name, index, NonBondedParams(charge, 0.1, 0.0))


def _single_proton_site():
    # LYS-like site: state 0 is protonated (HZ1 on) and state 1 is deprotonated (HZ1 off).
    return TitrationSite(
        residueIndex=0, residueName="LYS", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[_atom("NZ", 0, -0.3), _atom("HZ1", 1, 0.34)], protonCount=1),
            ProtonationState(atoms=[_atom("NZ", 0, -0.8), _atom("HZ1", 1, 0.0)], protonCount=0),
        ],
    )


def _histidine_site():
    # The states are HIP (both protons on), HID (HD1 on, HE2 off) and HIE (HD1 off, HE2 on).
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
    # Every channel starts from HIP (state 0) and removes exactly one proton.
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


def test_ambiguous_key_is_refused_before_sampling(monkeypatch):
    import types
    import protonica.calibration._charging as calibration
    for name in ("channelChargingFreeEnergy", "hybridMacrostateFreeEnergy"):
        monkeypatch.setattr(calibration, name, lambda *_arguments, **_settings: pytest.fail("sampled"))
    protons = ("HA1", "HA2")
    diprotic = TitrationSite(residueIndex=0, residueName="DIP", currentState=0, protonationStates=[
        ProtonationState(atoms=[_atom(n, i, 0.4 if n in on else 0.0) for i, n in enumerate(protons)],
                         protonCount=len(on)) for on in (protons, protons[:1], protons[1:], ())])
    for site, keys, message in (
            # A key for one position of the carboxylic acid proton, while the fully protonated state
            # has the proton at another. The channel would lead from that state to itself, with a
            # free energy of zero and a fraction of one half.
            (_carboxylate_site(), ["HD12"], r"The fully protonated state of residue AS4 \(state 1\) does not contain 'HD12'.*They form a single "
                                            r"channel with the key 'default'"),
            # 'default' next to a named proton. 'default' would then stand for the remaining
            # protons, but the state with the fewest protons can be the one that lacks the named
            # proton.
            (_histidine_site(), ["HE2", "default"], r"HIP has separate values for 'HE2'\. Give each"),
            # a valid key before an invalid one
            (_histidine_site(), ["HE2", "HZ9"], r"'HZ9' is not a titratable proton of residue HIP"),
            # one value for two protons that leave one after the other
            (diprotic, ["default"], r"residue that loses one proton, but DIP loses 2 protons\. Give each of its protons")):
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
    # An already balanced fraction changes nothing.
    assert refineReferenceEnergy(5.0, 0.5, T) == pytest.approx(5.0)
    # If the site is protonated too often (f > 0.5), Delta G_ref must increase, which disfavors A-
    # more.
    up = refineReferenceEnergy(5.0, 0.6, T)
    assert up > 5.0
    assert up == pytest.approx(5.0 + rt * math.log(0.6 / 0.4), rel=1e-12)
    # If the site is protonated too rarely, Delta G_ref must decrease.
    assert refineReferenceEnergy(5.0, 0.4, T) < 5.0
    with pytest.raises(ValueError):
        refineReferenceEnergy(5.0, 0.0, T)


def test_discover_model_compounds_finds_the_six(tmp_path):
    compounds = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    assert set(compounds) == {"ASP", "CYS", "GLU", "HIS", "LYS", "TYR"}
    assert all(path.endswith("-NME.pdb") for path in compounds.values())

    # A custom directory without matching files gives an empty result and no error.
    (tmp_path / "ACE-XYZ-NME.pdb").write_text("")
    assert set(discoverModelCompounds(str(tmp_path))) == {"XYZ"}


# ---------------------------------------------------------------------------
# Charging free energy end-to-end on a fixed configuration
# ---------------------------------------------------------------------------

def _toy_charge_sim(q_prot=(0.5, -0.5), q_deprot=(0.0, 0.0), r=0.3, currentState=0):
    """Build two point charges on the Reference platform (NoCutoff Coulomb, no LJ).

    There is one titratable site, with a charged (protonated) and a discharged (deprotonated) state."""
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
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site], seed=1,
                        platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(r, 0, 0)] * u.nanometer)
    return sim, nb


def _direct_energy_difference(sim, nb):
    """Return U(state 1) - U(state 0) of the first site at the current configuration, set through
    its globals."""
    lambdas = sim._lambdas
    saved = {name: sim.context.getParameter(name) for name in lambdas.siteNames(0)}

    def energy(state):
        lambdas.setState(sim.context, 0, state)
        return sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    diff = energy(1) - energy(0)
    for name, value in saved.items():                        # restore the original values of the site
        sim.context.setParameter(name, value)
    return diff


def _fixed_config_protocol():
    # No MD is run. Each window samples the fixed initial configuration once, so the charging free
    # energy is exactly the telescoping energy difference between the endpoints.
    return CalibrationProtocol(numWindows=6, equilibrationSteps=0, productionSteps=1,
                               sampleInterval=0, numBootstrap=0)


def _result_delta_g(result):
    """Return Delta G from either estimator.

    chargingFreeEnergy returns a tuple and the MBAR estimator returns a result object."""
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
    assert q_after == pytest.approx(q_before)              # the estimator restored the original value


@pytest.mark.parametrize("estimator", [chargingFreeEnergy, chargingFreeEnergyMBAR])
def test_charging_estimate_is_correct_from_non_reference_state(estimator):
    # The estimator sets every global of the site for each window. A simulation in a state other
    # than the reference, for example after a run or with a preset state vector, must therefore give
    # the same free energy. It must also be returned in its original state.
    reference, _ = _toy_charge_sim(q_prot=(0.5, -0.5), q_deprot=(0.0, 0.0), r=0.3)
    expected = _result_delta_g(estimator(reference, 0, 1, _fixed_config_protocol()))

    sim, _ = _toy_charge_sim(q_prot=(0.5, -0.5), q_deprot=(0.0, 0.0), r=0.3, currentState=1)
    globalName = sim._lambdas.globalName(0, 1)
    assert sim.context.getParameter(globalName) == pytest.approx(1.0)   # the state really differs from the reference

    got = _result_delta_g(estimator(sim, 0, 1, _fixed_config_protocol()))

    assert got == pytest.approx(expected, abs=1e-3)
    # The site is left exactly as it was found.
    assert sim.context.getParameter(globalName) == pytest.approx(1.0)


def test_calibrate_site_orchestrates_default_channel():
    sim, nb = _toy_charge_sim(q_prot=(0.6, -0.6), q_deprot=(0.0, 0.0), r=0.35)
    expected = _direct_energy_difference(sim, nb)

    result = calibrateSite(sim, _fixed_config_protocol(), keys=["default"])
    assert set(result) == {"default"}
    deltaG, _ = result["default"]
    assert deltaG == pytest.approx(expected, abs=1e-3)


def test_calibrate_site_default_channel_combines_microstates_not_single_rotamer():
    # calibrateSite must send a "default" channel with several microstates through
    # macrostateChargingFreeEnergy, using channelMicrostates. The microstates are combined as the
    # logarithm of the mean exponential, without a degeneracy term. Two identical protonated
    # microstates therefore give the value of a single one, and no +kT ln 2 appears. Both states are
    # estimated independently and then averaged, so the combined value agrees with either one within
    # its noise.
    sim, _nb = _degenerate_microstate_sim(r=0.3)
    protocol = _fixed_config_protocol()
    single = macrostateChargingFreeEnergy(sim, [0], 2, protocol).deltaG

    dg, _std = calibrateSite(sim, protocol, keys=["default"])["default"]
    assert dg == pytest.approx(single, abs=1e-2)   # no degeneracy term, so the value of one microstate


# ---------------------------------------------------------------------------
# End-to-end estimate on a solvated model compound
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_build_solvated_model_compound_and_calibrate():
    # Run the whole pipeline on a real explicit-solvent box, with the Reference platform and a tiny,
    # unconverged protocol: build ACE-CYS-NME, solvate it (PME), minimize and compute the charging
    # free energy.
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
    # The top-level function goes from a structure in data/pdbs to the table that a simulation
    # takes, with the key of the built site. This uses one residue (CYS) and a tiny protocol.
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    protocol = CalibrationProtocol(numWindows=3, equilibrationSteps=2, productionSteps=4,
                                   sampleInterval=2, numBootstrap=0)
    solvation = {"padding": 1.0, "nonbondedCutoff": 1.0, "minimizeIterations": 15}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)        # every label is found in the data
        # The density of the box as built is used, because this box is too small to shrink around
        # its cutoff.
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
    assert table.waterDensity is None                           # see the section on the boxes of a calibration below

    # The table is saved to a file and given to a simulation, which must not warn about it.
    table.save(tmp_path / "mine.json")
    assert ReferenceEnergies.load(tmp_path / "mine.json") == table
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        simulation = buildSolvatedModelCompound(
            amber_input("CYS"), CpHForceField(_XML), extraForcefieldFiles=["tip3p.xml"],
            referenceEnergies=tmp_path / "mine.json", **solvation)
    assert simulation.getReferenceEnergy("CYS") == cal.value
    # Such a table applies to boxes as addSolvent packs them, so there is no box offset to compute.
    with pytest.raises(ValueError, match="do not contain the water density of their calibration boxes"):
        boxOffset(simulation)


@pytest.mark.slow
def test_calibrate_reference_energies_with_validation():
    # Run both steps, the estimate and the titration that refines it. The protocol is tiny, so this
    # checks that the table is filled, not that the values converge.
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    protocol = CalibrationProtocol(numWindows=3, equilibrationSteps=2, productionSteps=4,
                                   sampleInterval=2, numBootstrap=0,
                                   validationIterations=6, validationMDSteps=5)
    table = calibrateReferenceEnergies(
        {"CYS": pdbs["CYS"]},
        forcefieldFiles=[_XML, "tip3p.xml"],
        protocol=protocol, pressure=None,
        validate=True, refineRounds=1,
        # Use a cheap NCMC switch to keep this test fast. The default protocol is 400x50 and about
        # 40 ps long. The test checks the fraction and refine steps, not the acceptance.
        solvation={"padding": 1.0, "nonbondedCutoff": 1.0, "minimizeIterations": 15,
                   "engine": NCMCEngine(perturbationSteps=14, propagationSteps=10)},
        verbose=False,
    )
    cal = table.getChannelCalibration("CYS")
    assert math.isfinite(cal.deltaG)
    assert cal.fractionProtonated is not None and 0.0 <= cal.fractionProtonated <= 1.0
    # refined, unless all six samples were in the same form
    assert (cal.deltaGRefined is None) == (cal.fractionProtonated in (0.0, 1.0))
    assert cal.pKa == pytest.approx(8.5)                                 # CYS pKa
    assert table.getReferenceEnergy("CYS") == cal.value                  # the refined value or else the estimate


def test_validation_runs_dynamics_then_sweep_per_sample():
    # The validation run keeps its own interval, whatever titrationInterval the simulation was built
    # with. Each sample is validationMDSteps of dynamics and one sweep. It counts the state of the
    # site after the sweep.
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


def test_validation_applies_manually_set_state_first():
    # The validation loop calls step() and titrate(). A call of step() alone would run the first
    # dynamics in the state that the Context was left in. The validation therefore makes the same
    # preparation as every run, at the start and before every sweep.
    from protonica.tests.test_verbs import _simulation
    sim = _simulation(titrationInterval=7, pH=None)
    site = sim.titrationSites[0]
    transform = identifyTransformations(site, ["default"])[0]
    site.currentState = 1                                  # set directly, so the Context does not know about it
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
    """A stand-in for the simulation that the validation works with.

    The states of the site after the sweeps are those that ``states(simulation)`` returns when the
    run begins."""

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


#: correct reference energies of the histidine below (kJ/mol)
_RIGHT = {"HD1": -79.9, "HE2": -66.6}


def _exact_histidine(samples):
    """Return a histidine whose three states appear in proportion to their equilibrium populations.

    The populations are those that the acceptance of a move gives, with the bias from the values in
    force and the work of a switch equal to the free energy of the correct values."""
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
def test_histidine_channels_are_refined_to_correct_values(off, order):
    # At a pH equal to the pKa of one proton, the other proton also leaves part of the time. With
    # the correct values, histidine is doubly protonated for 44 % of a run at pH 6.5 and for 17 % at
    # pH 7.1. A channel is correct when its own two forms appear equally often, and a correct value
    # must not be changed.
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
        assert simulation.inForce[key] == found.value       # the other channel is titrated at the same time
    assert simulation.pH == modelPKas()["residues"]["HIP"][order[1]]


@pytest.mark.parametrize("residue, key, states, fraction", [
    ("AS4", "default", [0, 1, 2, 3, 4], 0.8),              # each position of the proton of the acid
    ("HIP", "HD1", [0, 0, 0, 1, 1, 1, 1, 2], 3 / 4),       # HIP and HIE, while HID is neither
    ("HIP", "HE2", [0, 0, 0, 1, 1, 1, 1, 2], 3 / 7),       # HIP and HID, while HIE is neither
    ("HIP", "HD1", [1, 1, 1], math.nan),
])
def test_fraction_counts_only_the_channels_two_forms(recwarn, residue, key, states, fraction):
    simulation = _Titrated(residue, lambda _simulation: states)
    transform, = identifyTransformations(simulation.titrationSites[0], [key])
    protocol = CalibrationProtocol(validationIterations=len(states))
    assert titrationFraction(simulation, transform, 2.0, pH=5.0, protocol=protocol) == \
        pytest.approx(fraction, nan_ok=True)
    assert simulation.inForce == {key: 2.0} and simulation.pH == 5.0
    # A channel that was found in neither of its two forms is not changed. A value that was found is
    # not changed when no refinement rounds are requested. Each round starts from the value of the
    # previous one, at the given temperature.
    for rounds, kelvin in ((2, 298.15), (3, 350.0), (0, 298.15)):
        found = _validate_and_refine(simulation, transform, 2.0, 0.1, 5.0, kelvin * u.kelvin, protocol, 0, rounds)
        assert found.fractionProtonated == pytest.approx(fraction, nan_ok=True)
        rt = (u.MOLAR_GAS_CONSTANT_R * kelvin * u.kelvin).value_in_unit(u.kilojoule_per_mole)
        step = 0.0 if math.isnan(fraction) else rt * math.log(fraction / (1.0 - fraction))
        assert found.value == pytest.approx(2.0 + rounds * step) and simulation.inForce == {key: found.value}
        assert (found.deltaGRefined is None) == (rounds == 0 or math.isnan(fraction))
    assert bool(recwarn.list) == math.isnan(fraction)                         # the warning is checked in the next test


def test_transitions_are_counted_between_channel_forms():
    # A histidine that has lost its other proton is in neither form of the channel. Going there and
    # back is not a transition of the channel. The count of the last round is the one that is
    # reported.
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
def test_titration_with_few_transitions_is_marked(monkeypatch, capsys, count, told):
    # A compound that accepted no move is found protonated all the time, which looks like a wrong
    # reference energy. The output therefore marks a titration with few transitions as
    # under-sampled.
    import protonica.calibration._tables as tables
    monkeypatch.setattr(tables, "_validate_and_refine", lambda *_arguments: ChannelCalibration(2.0, 0.1, 1.0, None, 8.5, count))
    _calibrated(monkeypatch, validate=True, verbose=True)
    assert f"CYS:default = 2.00 +/- 0.10 kJ/mol, 1.000 protonated at pH = pKa{told}\n" in capsys.readouterr().out


@pytest.mark.parametrize("files, box, sites", [((_XML, "tip3p.xml"), "tip3p", 3), (("ff19SB-constph.xml", "amber19/opc.xml"), "tip4pew", 4),
                                               ((_XML, "tip5p.xml"), "tip5p", 5)])
def test_box_is_filled_with_water_of_force_field(monkeypatch, files, box, sites):
    # OpenMM has no box of OPC water. The box is filled with tip4pew instead, which also has four
    # sites. With a box of three-site water, OpenMM would raise an error about extra particles.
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
        assert asked[-1] == "spce"                                   # a model that is named explicitly is used
        for salt in (0.0, 0.3):
            with pytest.raises(ValueError, match=r'no template for the water in the box \(tip3p\)\. Add the file of a water model, which is '
                                                 r'"tip3p\.xml"'):
                buildSolvatedModelCompound(source, CpHForceField(files[0]), ionicStrength=salt, **{**settings, "extraForcefieldFiles": []})
        with pytest.raises(ValueError, match=r"^No template found for residue 1 \(SEP\)$"), _adviceOnWater("tip3p"):      # an error that is not about water is passed on unchanged
            raise ValueError("No template found for residue 1 (SEP)")
    if sites == 4:
        with pytest.raises(ValueError, match=r"\(tip3p\).*leave out waterModel="):
            buildSolvatedModelCompound(source, CpHForceField(files[0]), waterModel="tip3p", **settings)


@pytest.mark.parametrize("state, form", [(0, "only the protonated form"), (1, "only the deprotonated form")])
def test_channel_seen_in_one_form_is_not_refined(state, form):
    # A fraction of 0 or 1 does not show how far off the estimate is, so the channel must not be
    # reported as refined. A later round that finds both forms starts again from the estimate.
    rounds = [[state] * 4, [0, 0, 0, 1]]
    simulation = _Titrated("LYS", lambda _simulation: rounds.pop(0))
    transform, = identifyTransformations(simulation.titrationSites[0], ["default"])
    protocol = CalibrationProtocol(validationIterations=4)

    def refined(numRounds):
        return _validate_and_refine(simulation, transform, 2.0, 0.1, 5.0, 298.15 * u.kelvin, protocol, 0, numRounds)

    with pytest.warns(RuntimeWarning, match=re.escape(
            f"LYS:default was not refined. The titration at pH = pKa found {form} in 4 samples. This does not show how "
            f"wrong the reference energy of 2.00 kJ/mol is.")):
        found = refined(1)
    assert found.deltaGRefined is None and found.value == 2.0 == simulation.inForce["default"]
    assert found.fractionProtonated == 1.0 - state
    found = refined(1)
    rt = (u.MOLAR_GAS_CONSTANT_R * 298.15 * u.kelvin).value_in_unit(u.kilojoule_per_mole)
    assert found.value == found.deltaGRefined == pytest.approx(2.0 + rt * math.log(3.0))
    # If a round finds only one form after a round that found both, the value of the earlier round
    # is kept.
    rounds[:] = [[0, 0, 0, 1], [state] * 4]
    with pytest.warns(RuntimeWarning, match=re.escape(f"LYS:default was not refined any further. The titration at "
                                                      f"pH = pKa found {form} in 4 samples. This does not show how wrong "
                                                      f"the reference energy of {2.0 + rt * math.log(3.0):.2f} kJ/mol is.")):
        assert refined(2).value == pytest.approx(2.0 + rt * math.log(3.0))


_TINY = dict(numWindows=3, equilibrationSteps=2, productionSteps=4, sampleInterval=2, numBootstrap=0,
             validationIterations=6, validationMDSteps=5)
_CHEAP_SOLVATION = {"padding": 1.0, "nonbondedCutoff": 1.0, "minimizeIterations": 15,
                    "engine": NCMCEngine(perturbationSteps=14, propagationSteps=10)}


@pytest.mark.slow
def test_calibrate_reference_energies_of_another_force_field(tmp_path):
    # Calibration is how the reference energies of a new force field are obtained. The top-level
    # function must therefore not look for a bundled table for these states. It starts every
    # calibration from a blank one. A copy of the shipped file that differs only in a comment counts
    # as another force field, and its table gets the label that is given.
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


def test_overridden_states_do_not_get_shipped_label(tmp_path, monkeypatch):
    # The <Protons> of every file are read. A file loaded after the shipped one can therefore
    # replace a titratable residue with its own states. Such a table must not be labeled like the
    # shipped one.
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
    with pytest.warns(UserWarning, match=r"my_cys\.xml.*name with forcefield="):
        table = calibrateReferenceEnergies(
            {"CYS": pdbs["CYS"]}, forcefieldFiles=[_XML, "tip3p.xml", str(mine)],
            protocol=CalibrationProtocol(**_TINY), solvation=dict(_CHEAP_SOLVATION, minimize=False),
            platform=Platform.getPlatformByName("Reference"), verbose=False)
    assert table.forcefield is None


@pytest.mark.parametrize("supplied", [None, 7.0])
def test_estimate_is_set_unless_caller_supplied_a_value(monkeypatch, supplied):
    # A validation run proposes moves on every site of a structure, so every site needs a value by
    # then. A channel gets its new estimate, unless the caller supplied a value for it, which is
    # then left unchanged. The table that a calibration starts from is blank.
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


def test_calibration_stops_at_nan_estimate(monkeypatch):
    # The calibration must stop before anything is validated with this value, and the message must
    # name the compound and the channel.
    import protonica.calibration._tables as calibration
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    monkeypatch.setattr(calibration, "calibrateSite",
                        lambda *_arguments, **_settings: {"default": (float("nan"), 0.1)})
    with pytest.raises(ValueError, match="CYS: the estimator returned nan for CYS:default"):
        calibrateReferenceEnergies(
            {"CYS": pdbs["CYS"]}, forcefieldFiles=[_XML, "tip3p.xml"],
            protocol=CalibrationProtocol(**_TINY), validate=False,
            solvation=dict(_CHEAP_SOLVATION, minimize=False),
            platform=Platform.getPlatformByName("Reference"), verbose=False)


# --- the table that a calibration returns and its labels ---

_MINE = "/somewhere/my-constph.xml"


def _calibrated(monkeypatch, compounds=({},), estimates=None, **settings):
    """
    Run ``calibrateReferenceEnergies`` without its two expensive steps.

    Each entry of ``compounds`` is built as a cysteine, the next one as a lysine and so on, or as
    the residue given by ``res``. It is placed next to one water molecule instead of in a water box.
    ``test_cphsimulation._in_water`` takes the other arguments. ``source`` is the file that its
    states are said to come from, and ``family`` is the key of its site. Every channel is estimated
    at 2.0 +/- 0.1 kJ/mol. A function in ``compounds`` builds its simulation itself.

    Returns the table, the warnings, and the warnings that had been raised when each compound was
    sampled.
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
        path = discoverModelCompounds()["CYS"]              # the file is read but not built
        table = calibrateReferenceEnergies({f"compound {i}": path for i in range(len(waiting))},
                                           [_XML, "tip3p.xml"], **{"verbose": False, **settings})
    assert all(warning.filename == __file__ for warning in caught if "SciPy" not in str(warning.message))   # the warnings point at the call (OpenMM loads SciPy)
    return table, [str(warning.message) for warning in caught], before


@pytest.mark.parametrize("engine, water, model", [
    (None, "tip3p", "charge_accumulation"),
    (NCMCEngine(perturbationSteps=4), "opc3", "charge_accumulation"),
    (HybridGBEngine(), "tip3p", "hybrid_obc1"),
    (HybridGBEngine(gbModel="GBn2"), "spce", "hybrid_gbn2"),
])
def test_calibration_table_records_its_conditions(monkeypatch, engine, water, model):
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
def test_table_records_water_density_of_calibration_boxes(monkeypatch, capsys, settings, density):
    # Each box holds one water molecule. The box of the single cysteine channel is 20 nm^3, and the
    # boxes of the two histidine channels are 25 and 40 nm^3. An unrelaxed box has too low a water
    # density, for which the offset formula does not hold. Each value is therefore given for the
    # density named in the table. The free energy grows by 2.2235 kJ/mol for each additional water
    # molecule per nm^3 (TIP3P).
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
    if density is not None:                                          # the printed values are those of the table
        printed = capsys.readouterr().out
        assert f"for {density:.2f} water molecules per nm^3" in printed and f"  CYS:default = {table.getReferenceEnergy('CYS'):.2f} kJ/mol" in printed
    for residue, proton, own in (("CYS", None, 1 / 20), ("HIP", "HD1", 1 / 25), ("HIP", "HE2", 1 / 40)):
        energy = 2.0 + (0.0 if density is None else 2.2235 * (own - density))
        assert table.getReferenceEnergy(residue, proton) == table.getChannelCalibration(residue, proton).value == pytest.approx(energy, abs=1e-6)


@pytest.mark.parametrize("wrong", [{"padding": 1.0 * u.kelvin}, {"ionicStrength": 0.1 * u.nanometer}, {"nonbondedCutoff": 1.0 * u.kelvin},
                                   {"pressure": 1.0 * u.kelvin}, {"pinBoxAfterEquilibration": True, "pressure": 1.0}])
def test_refused_call_does_not_change_force_field(wrong):
    # The files are loaded into the force field of the caller. After a refused call they must not
    # already be there for the next one.
    forcefield, source = CpHForceField(_XML), app.PDBFile(discoverModelCompounds()["CYS"])
    settings = {"extraForcefieldFiles": ["tip3p.xml"], "padding": 0.8, "nonbondedCutoff": 0.7, "minimize": False,
                "platform": Platform.getPlatformByName("Reference")}
    with pytest.raises((TypeError, ValueError)):
        buildSolvatedModelCompound(source, forcefield, **{**settings, **wrong})
    buildSolvatedModelCompound(source, forcefield, **settings)


def test_refined_value_is_converted_to_table_density(monkeypatch):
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


def test_calibration_uses_given_pka(monkeypatch):
    seen = []

    def estimates(simulation, _protocol, siteIndex=0, **_settings):
        seen.append(simulation.getReferencePKas()[simulation.titrationSites[siteIndex].referenceKey])
        return {key: (2.0, 0.1) for key in seen[-1]}
    table, said, _ = _calibrated(monkeypatch, [{"res": "HIP"}, {}], estimates=estimates,
                                 pKas={"HIP": {"HD1": 5.0, "HE2": 5.5}, "LYS": 11.0, "TYR": 9.0})
    assert seen == [{"HD1": 5.0, "HE2": 5.5}, {"default": 11.0}] and table.getResidues() == ["HIP", "LYS"]
    assert said == ["pKas= contains TYR, but the sites of the structures have the keys HIP, LYS."]
    # A name that no site can have is reported before the hours of sampling.
    seen.clear()
    with pytest.raises(ValueError, match="pKas= contains LSY, but the sites of this force field have the keys .*HIP, LYS"):
        _calibrated(monkeypatch, [{"res": "HIP"}, {}], estimates=estimates, pKas={"LYS": 11.0, "LSY": 9.0})
    assert seen == []


@pytest.mark.parametrize("given, bar_", [({}, 1.0), ({"pressure": 2.0 * u.atmosphere}, 2.0265), ({"pressure": 0.5}, 0.5),
                                         ({"pressure": None}, None)])
def test_compounds_are_sampled_at_one_bar_by_default(monkeypatch, given, bar_):
    # A box as addSolvent packs it has a density that is 6 to 8 % too low. A table calibrated in it
    # without a warning would contain that error, 4.6 kJ/mol for cysteine.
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
    ({"solvation": {"pressure": 1.0}}, TypeError, "pressure must not be in solvation=. It is an "
                                                  "argument of calibrateReferenceEnergies."),
    ({"solvation": {"ionicStrength": 0.1, "padding": 1.2, "neutralize": True, "temperature": 300.0, "platform": None,
                    "platformProperties": {}}}, TypeError,
     "neutralize, temperature, ionicStrength, platform, platformProperties must not be in solvation="),
    ({"refineRounds": 2}, ValueError, "refineRounds=2: the refinement uses the result of the validation, so it "
                                      "needs validate=True."),
    ({"refineRounds": -1, "validate": True}, ValueError, "refineRounds=-1: the number of rounds cannot be negative."),
    ({"pressure": 300.0 * u.kelvin}, TypeError, "pressure"),
])
def test_ignored_arguments_are_refused_before_building(monkeypatch, wrong, error, message):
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


def test_compound_is_built_in_first_state_of_sites(monkeypatch):
    # No pKa is requested here, because a force field that is being calibrated may have sites
    # without one.
    from protonica.modeller import CpHModeller

    class Asked(Exception):
        pass

    def asked(_modeller, _forcefield, **settings):
        raise Asked(settings["pH"])

    monkeypatch.setattr(CpHModeller, "addTitratableHydrogens", asked)
    with pytest.raises(Asked, match="^None$"):
        buildSolvatedModelCompound(app.PDBFile(discoverModelCompounds()["HIS"]), CpHForceField(_XML, "tip3p.xml"))


def test_validation_keeps_values_unless_refinement_is_requested(monkeypatch):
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
    """Return a simulation of one structure with an acid (AS4) and a histidine (HIP), both built
    manually."""
    from protonica.tests.test_cphsimulation import _acid_and_histidine
    return _acid_and_histidine(settings.pop("referenceEnergies"), **settings)


#: labels for a structure whose data has none, so that no warning is raised about them
_LABELED = {"forcefield": "mine", "waterModel": "mine"}
_ESTIMATES = {"AS4": {"default": (1.0, 0.1)}, "HIP": {"HD1": (2.0, 0.2), "HE2": (3.0, 0.3)}}


def _estimates(simulation, _protocol, siteIndex=0, **_settings):
    return dict(_ESTIMATES[simulation.titrationSites[siteIndex].referenceKey])


@pytest.mark.parametrize("supplied", [None, -79.0])
def test_channel_is_validated_at_its_own_pka(monkeypatch, supplied):
    # Every site of the structure must have a value under its own key, at the temperature of the
    # calibration. While one channel is tested, the others have their estimates or the values that
    # validation gave them. A value supplied by the caller is put back after the validation of its
    # own channel.
    import protonica.calibration._tables as calibration
    seen = []

    def validate(simulation, transform, deltaG, std, pKa, temperature, _protocol, siteIndex, refineRounds):
        residue = simulation.titrationSites[siteIndex].referenceKey
        seen.append((residue, transform.key, deltaG, std, pKa, temperature, refineRounds,
                     simulation.getReferenceEnergies().asDict()["residues"]))
        simulation.setReferenceEnergy(residue, deltaG + 10.0, proton=transform.key)    # as the real function does
        return ChannelCalibration(deltaG, std, 0.5, deltaG + 10.0, pKa)

    monkeypatch.setattr(calibration, "_validate_and_refine", validate)
    solvation = {} if supplied is None else {"referenceEnergies": ReferenceEnergies({"HIP": {"HD1": supplied}})}
    table, said, _ = _calibrated(monkeypatch, [_two_sites], estimates=_estimates, validate=True, refineRounds=1,
                                 temperature=350.0 * u.kelvin, solvation=solvation, **_LABELED)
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


def test_result_is_stored_under_site_key(monkeypatch):
    # The key is not the residue name. For a terminus, the residue name is that of the residue that
    # carries it.
    table, said, _ = _calibrated(monkeypatch, [{"res": "CYS"}, {"res": "LYS", "family": "NTERM"}])
    assert said == [] and table.asDict()["residues"] == {"CYS": {"default": 2.0}, "NTERM": {"default": 2.0}}
    assert table.getChannelCalibration("NTERM") == ChannelCalibration(2.0, 0.1)


def test_duplicate_site_key_warns_before_sampling(monkeypatch):
    # A table holds one value per key, so the earlier result would be overwritten silently.
    values = iter((-300.0, 7.0, -310.0))
    seen = []

    def estimates(_simulation, _protocol, siteIndex=0, **_settings):
        seen.append(siteIndex)
        return {"default": (next(values), 0.1)}
    compounds = [{"res": "CYS"}, {"res": "LYS"}, {"res": "CYS"}]
    table, said, _ = _calibrated(monkeypatch, compounds, estimates=estimates)
    assert said == ["compound 2: its site has the key CYS, which a site of compound 0 also has. The table contains one value "
                    "for CYS, which is that of the site that is calibrated last. Calibrate them separately to get both "
                    "values."]
    assert table.asDict()["residues"] == {"CYS": {"default": -310.0}, "LYS": {"default": 7.0}} and seen == [0, 0, 0]
    _, said, before = _calibrated(monkeypatch, compounds)
    assert len(said) == 1 and before == [[], [], said]


@pytest.mark.parametrize("compound, settings, message", [
    ({"res": "AS4"}, {"solvation": {"referenceEnergies": ReferenceEnergies(
        {"AS4": {"HD11": -140.0, "HD12": -140.0, "HD21": -140.0, "HD22": -140.0}})}},
     r"compound 0: the referenceEnergies in solvation= contain values for single protons of AS4 \(HD11, HD12, HD21, HD22\), but this residue is "
     r"calibrated as one channel for all its protons\. Give one value for AS4, or none\."),
    ({"res": "AS4"}, {"validate": True, "solvation": {"referenceEnergies": ReferenceEnergies(
        {"AS4": {"default": -140.0, "HD21": -141.0}})}}, r"for single protons of AS4 \(HD21\), but this residue"),
    ({"family": "NOVEL"}, {"validate": True},
     r"compound 0: no pKa for NOVEL:default, so its reference energy cannot be validated \(validate=True\)\."),
], ids=["a value for each placement", "a value for one", "no pKa"])
def test_late_errors_are_raised_before_sampling(monkeypatch, compound, settings, message):
    def sampled(*_arguments, **_settings):
        pytest.fail("sampled")
    with pytest.raises(ValueError, match=message):
        _calibrated(monkeypatch, [compound], estimates=sampled, **settings)


@pytest.mark.parametrize("compound, supplied, settings, residue", [
    ({"res": "HIP"}, {"HIP": {"HD1": -79.0}}, {}, "HIP"),            # a channel of the residue
    ({"res": "HIP"}, {"HIP": -70.0}, {}, "HIP"),                     # one value for both protons
    ({"res": "AS4"}, {"AS4": -140.0}, {}, "AS4"),
    ({"res": "AS4"}, {"GL4": {"HE21": -60.0}}, {}, "AS4"),           # a residue that is not calibrated
    ({"family": "NOVEL"}, {}, {"validate": False}, "NOVEL"),         # an estimate needs no pKa
])
def test_calibration_accepts_any_supplied_channel_value(monkeypatch, compound, supplied, settings, residue):
    table, _, before = _calibrated(monkeypatch, [compound], **settings,
                                   solvation={"referenceEnergies": ReferenceEnergies(supplied)})
    assert len(before) == 1 and table.getResidues() == [residue]


def test_hybrid_table_records_engine_settings(monkeypatch):
    # The simulation compares the GB salt, the dielectric constants and the radius of the
    # carboxylate oxygens with the values in the table. For a hybrid table, the ionic strength is
    # the GB salt. A table must therefore record the values of its engine. If it recorded the salt
    # of the box instead, the engine that the table was made for would report a different salt.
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
    with pytest.warns(UserWarning, match=r"GB salt concentration of 0\.15 M, but this run uses 0\.1 M.*constant of 2\.0 for the solute, but this "
                                         r"run uses 1\.0.*radius"):
        _made(*_in_water("AS4"), engine=HybridGBEngine(), referenceEnergies=table)
    # The energies of the NCMC engine depend on the salt of the box, so that salt is recorded.
    table, said, _ = _calibrated(monkeypatch, ionicStrength=50.0 * u.millimolar)
    assert table.ionicStrength == pytest.approx(0.05) and "gb" not in table.asDict()["metadata"]


@pytest.mark.parametrize("compounds, settings, told, message, labels", [
    ([{"source": _MINE}, {}], {}, 0,
     "compound 0: the force field of its titration sites has no name (states read from " + _MINE + ", which is "
     "not a bundled constant-pH force field), so the table gets no label for it. A simulation then cannot check "
     "whether the table fits. Give a name with forcefield=.", (None, "tip3p", "charge_accumulation")),
    ([{}, {"hydrogenCharge": 0.5}, {}], {}, 1,
     "compound 1: the water model of its box has no name (", ("amber10", None, "charge_accumulation")),
    ([{}, {"model": "opc3"}, {"model": "spce"}, {}], {}, 1,
     "compound 1: the water model of its box is 'opc3', but it is 'tip3p' for the compounds before it. A table "
     "can only be for one of them, so this one gets no label for it. Give a name with waterModel=, or calibrate the "
     "compounds separately.",
     ("amber10", None, "charge_accumulation")),
    ([{}, {}, {"source": "ff19SB-constph.xml"}], {}, 2,
     "compound 2: the force field of its titration sites is 'ff19sb', but it is 'amber10' for the compounds "
     "before it", (None, "tip3p", "charge_accumulation")),
    ([{}], {"neutralize": True}, 0,
     "The boxes are neutralized with ions (neutralize=True), which differs from 'charge_accumulation', the scheme "
     "of the engine. The table therefore gets no label for its model. Give a name for the scheme with model=.",
     ("amber10", "tip3p", None)),
], ids=["own force field", "unknown water", "two waters", "two force fields", "a co-ion"])
def test_missing_label_warns_once_before_sampling(
        monkeypatch, compounds, settings, told, message, labels):
    table, said, before = _calibrated(monkeypatch, compounds, **settings)
    assert len(said) == 1 and said[0].startswith(message)
    assert before == [[]] * told + [said] * (len(compounds) - told)
    assert (table.forcefield, table.waterModel, table.model) == labels


@pytest.mark.parametrize("compounds, settings, told, labels", [
    # if the data has no answer, or no engine names the scheme, the given label is used
    ([{"source": _MINE}, {}], {"forcefield": "mine"},
     ["compound 1: the table gets the label forcefield='mine' that was given, but the force field of its "
      "titration sites is 'amber10'."], ("mine", "tip3p", "charge_accumulation")),
    ([{"hydrogenCharge": 0.5}], {"waterModel": "my_water"}, [], ("amber10", "my_water", "charge_accumulation")),
    ([{}], {"neutralize": True, "model": "charge_neutralization_K+"}, [],
     ("amber10", "tip3p", "charge_neutralization_K+")),
    # no warning if the data agrees with the given label
    ([{}], {"forcefield": "amber10", "waterModel": "tip3p", "model": "charge_accumulation"}, [],
     ("amber10", "tip3p", "charge_accumulation")),
    # otherwise the given label is kept, and the difference is reported
    ([{}], {"waterModel": "opc", "model": "mine"},
     ["The table gets the label model='mine' that was given, but the model of the engine is "
      "'charge_accumulation' (NCMCEngine.referenceModel).",
      "compound 0: the table gets the label waterModel='opc' that was given, but the water model of its box is "
      "'tip3p'."], ("amber10", "opc", "mine")),
    # the hybrid engine computes energies for the solute only, so ions in the box do not change the
    # scheme
    ([{}], {"neutralize": True, "solvation": {"engine": HybridGBEngine()}}, [], ("amber10", "tip3p", "hybrid_obc1")),
], ids=["own force field", "own water", "a co-ion", "as the data says", "not as the data says", "hybrid and ions"])
def test_given_label_is_kept(monkeypatch, compounds, settings, told, labels):
    table, said, _ = _calibrated(monkeypatch, compounds, **settings)
    assert said == told
    assert (table.forcefield, table.waterModel, table.model) == labels


@pytest.mark.parametrize("settings, error", [
    ({"forcefield": 19}, TypeError), ({"waterModel": b"opc"}, TypeError), ({"model": 1.0}, TypeError),
    ({"temperature": 1.0 * u.nanometer}, TypeError), ({"solvation": {"engine": "hybrid"}}, TypeError)])
def test_invalid_table_labels_are_refused_before_building(monkeypatch, settings, error):
    import protonica.calibration._tables as calibration
    monkeypatch.setattr(calibration, "buildSolvatedModelCompound", lambda *_a, **_s: pytest.fail("built"))
    with pytest.raises(error):
        calibrateReferenceEnergies({"CYS": discoverModelCompounds()["CYS"]}, [_XML, "tip3p.xml"],
                                   verbose=False, **settings)


def test_verbose_calibration_prints_its_result(monkeypatch, capsys):
    table, _, _ = _calibrated(monkeypatch, verbose=True)
    told = capsys.readouterr().out.splitlines()
    assert told[0].startswith("[calibrate] compound 0: building and solvating ")
    assert told[1:] == ["[calibrate]   CYS:default = 2.00 +/- 0.10 kJ/mol", f"[calibrate] {table!r}"]


def test_public_names_are_exported_and_patched_in_submodules():
    import importlib
    import pkgutil
    import protonica.calibration as calibration
    # _claims and _windows are tools of the package that are not part of a calibration, and main()
    # belongs to the command line
    files = [importlib.import_module(f"protonica.calibration.{found.name}") for found in pkgutil.iter_modules(calibration.__path__)
             if found.name not in ("_claims", "_windows")]
    public = {name for file in files for name, thing in vars(file).items()
              if not name.startswith("_") and getattr(thing, "__module__", None) == file.__name__} - {"main"}
    assert public <= set(calibration.__all__) and all(hasattr(calibration, name) for name in calibration.__all__)
    # Patching a name on the package does not change what the functions in the submodules call. Such
    # a test would pass whatever they do.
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
    # before the first one is validated. The top-level function therefore estimates all of them
    # first. The test uses two model compounds, 2.5 nm apart, in one structure.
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
        # refined, unless all six samples were in the same form
        assert (cal.deltaGRefined is None) == (cal.fractionProtonated in (0.0, 1.0))


# --- the sites of a model compound ---

def _sites_of(source, forcefield=_XML, **selection):
    """Return the sites of the simulation that ``buildSolvatedModelCompound`` builds from a
    structure."""
    simulation = buildSolvatedModelCompound(
        source, CpHForceField(forcefield), extraForcefieldFiles=["tip3p.xml"], padding=0.8,
        nonbondedCutoff=0.7, minimize=False, platform=Platform.getPlatformByName("Reference"),
        referenceEnergies=ReferenceEnergies(), **selection)
    return [(site.residueIndex, site.residueName, site.referenceKey) for site in simulation.titrationSites]


def _two_compounds():
    """Return ACE-CYS-NME and ACE-LYS-NME in one structure, 2.5 nm apart."""
    pdbs = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))
    cys, lys = app.PDBFile(pdbs["CYS"]), app.PDBFile(pdbs["LYS"])
    modeller = app.Modeller(cys.topology, cys.positions)
    modeller.add(lys.topology, [p + mm.Vec3(2.5, 0.0, 0.0) * u.nanometer for p in lys.positions])
    return modeller


def test_model_compound_titrates_requested_side_chains():
    """
    ``residues=`` works as in ``CpHModeller.addTitratableHydrogens``.

    The default is every titratable residue. It can also be a residue name, or residues of the
    topology of the structure. The sites are returned in residue order, whatever the order of the
    request.
    """
    assert _sites_of(_two_compounds()) == [(1, "CYS", "CYS"), (4, "LYS", "LYS")]
    assert _sites_of(_two_compounds(), residues=["LYS"]) == [(4, "LYS", "LYS")]
    source = _two_compounds()
    residues = list(source.topology.residues())
    assert _sites_of(source, residues=[residues[4], residues[1]]) == [(1, "CYS", "CYS"), (4, "LYS", "LYS")]
    assert _sites_of(_two_compounds(), residues=(residues[1].name,)) == [(1, "CYS", "CYS")]


@pytest.mark.parametrize("structure, site", [("H-AAAAA-NH2.pdb", (0, "NALA", "NTERM")),
                                             ("Ac-AAAAA-OH.pdb", (5, "CALA4", "CTERM"))])
def test_model_compound_titrates_requested_terminus(structure, site):
    """
    ``termini=`` also works as in the modeller.

    ``True`` selects every titratable terminus, which in a pentapeptide with one capped end is the
    other end. A residue can also be given with ``"N"`` or ``"C"``.
    """
    path = os.path.join(_ROOT, "protonica", "data", "pdbs", structure)
    ff19sb = os.path.join(_ROOT, "protonica", "data", "ff19SB-constph.xml")
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # nothing is left out, so there must be no warning
        assert _sites_of(app.PDBFile(path), ff19sb, residues=[], termini=True) == [site]
    source = app.PDBFile(path)
    residue = list(source.topology.residues())[site[0]]
    assert _sites_of(source, ff19sb, residues=[], termini=[(residue, site[1][0])]) == [site]
    with pytest.warns(UserWarning, match="No residue of this structure titrates, because"), \
            pytest.raises(ValueError, match="has no titration site"):
        _sites_of(app.PDBFile(path), ff19sb)             # no side chain titrates, and no terminus is selected without a request


@pytest.mark.parametrize("selection, message", [
    ({"residues": [1]}, "residues= must contain residue names and Residue objects, not 1"),
    ({"termini": [(0, "N")]}, r"termini= must be a list of \(residue, 'N' or 'C'\) pairs, but it contains \(0, 'N'\)"),
    ({"termini": None}, "termini= must be False"),
])
def test_model_compound_refuses_selection_by_index(selection, message):
    """Selection by index is refused in the same way as by the modeller, before anything is
    solvated."""
    with pytest.raises(TypeError, match=message):
        _sites_of(_two_compounds(), **selection)


def test_compound_without_site_is_refused_before_solvation(monkeypatch):
    """
    A model compound without a titratable site is refused before it is solvated.

    This happens for a side chain that the compound does not have, for a terminus with a force field
    without terminus states, or for an empty selection. The error names the selection. Otherwise the
    calibration would run and return nothing.
    """
    from protonica.modeller import CpHModeller

    solvated = []
    monkeypatch.setattr(CpHModeller, "addSolvent", lambda self, *a, **k: solvated.append(1))
    cys = discoverModelCompounds(os.path.join(_ROOT, "protonica", "data", "pdbs"))["CYS"]
    alanines = os.path.join(_ROOT, "protonica", "data", "pdbs", "H-AAAAA-NH2.pdb")
    for structure, selection, asked, notes in [                                   # notes: the number of notes from the modeller
            (cys, {"residues": ["ASP"]}, r"residues=\['ASP'\] and termini=False", 1),
            (cys, {"residues": []}, r"residues=\[\] and termini=False", 0),
            (alanines, {"termini": True}, "residues=None and termini=True", 2),   # the shipped force field
    ]:
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match=rf"The model compound has no titration site\. With {asked}, nothing in the structure titrates"):
                _sites_of(app.PDBFile(structure), **selection)
        assert len(told) == notes
    assert solvated == []


def _pinned(volumes, steps, interval, box):
    """
    Run ``_equilibrateAndPin`` on two diatomic molecules in a box with a stand-in ``step``.

    After the first call, which is the first half of the equilibration, each call of ``step`` sets
    the box volume to the next of ``volumes``. Returns the Context, the barostat, the calls of
    ``step`` and the positions before and after.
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
def test_pinned_box_has_mean_volume_of_second_half(box):
    # The box is fixed at the mean volume. A single volume is one draw from a distribution that is
    # 1.3 % wide for the box of a model compound. It would cause an error of 0.9 kJ/mol in the
    # reference energy of cysteine for the whole calibration.
    context, barostat, calls, before, after = _pinned([30.0, 31.0, 35.0, 36.0], steps=31, interval=4, box=box)
    assert calls == [16, 4, 4, 4, 3]                                    # the remaining steps are run as well
    state = context.getState()
    assert state.getPeriodicBoxVolume().value_in_unit(u.nanometer**3) == pytest.approx(33.0)
    vectors = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
    assert vectors == pytest.approx(np.array(box) * (33.0 / abs(np.linalg.det(box))) ** (1 / 3))   # same shape as the original box
    # Each molecule moves with the box as a whole. Its center is scaled from the last volume, and
    # its bond length is not.
    for a, b in ((0, 1), (2, 3)):
        assert after[a] + after[b] == pytest.approx((before[a] + before[b]) * (33.0 / 36.0) ** (1 / 3))
        assert after[b] - after[a] == pytest.approx(before[b] - before[a])
    assert barostat.getFrequency() == 0


def test_pinning_box_without_equilibration_is_refused():
    with pytest.raises(ValueError, match="pinBoxAfterEquilibration fixes the box at its mean volume during the equilibration, so it needs "
                                         "equilibrationSteps"):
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

    # The box is no longer as addSolvent packed it. It usually shrinks, but in so few steps it may
    # also grow.
    start = volume()
    assert start != pytest.approx(2.4**3, rel=1e-6)
    simulation.step(100)
    assert (volume() == start) is pinned
    assert math.isfinite(simulation.context.getState(getEnergy=True).getPotentialEnergy()._value)


def test_compound_uses_requested_step_barostat_and_ions():
    # The switching integrator must use the same time step as the dynamics, not a fixed 2 fs.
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
    assert set(ions) == {"K", "Cl"} and ions.count("K") == ions.count("Cl") + 1       # one more counterion for the aspartate


def test_model_compound_hydrogens_use_given_platform(monkeypatch):
    """
    ``platform=`` applies to the hydrogens as well as to the simulation.

    Without it, OpenMM places the hydrogens on the fastest platform it finds. That can be a GPU of
    the node that the run was not given.
    """

    placed = []
    add = app.Modeller.addHydrogens

    def recorded(self, *arguments, **named):
        placed.append(named.get("platform"))
        return add(self, *arguments, **named)

    monkeypatch.setattr(app.Modeller, "addHydrogens", recorded)
    assert _sites_of(_two_compounds(), residues=["LYS"]) == [(4, "LYS", "LYS")]
    assert placed and all(p is not None and p.getName() == "Reference" for p in placed)


def test_removed_builder_keywords_are_refused():
    with pytest.raises(TypeError, match="hydrodefXML"):
        buildSolvatedModelCompound(_two_compounds(), CpHForceField(_XML), hydrodefXML="definitions.xml")
    with pytest.raises(TypeError, match="titratableResidues"):
        buildSolvatedModelCompound(_two_compounds(), CpHForceField(_XML), titratableResidues=[1])
    with pytest.raises(TypeError, match="hydrodefXML"):
        calibrateReferenceEnergies({}, forcefieldFiles=[_XML, "tip3p.xml"], hydrodefXML="definitions.xml")


# --- MBAR estimator and Boltzmann combination of degenerate microstates ---

def _kt(temperature):
    return u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin) * temperature


@pytest.mark.parametrize("apart, n", [(1.5, 4000), (6.0, 50)], ids=["close", "hardly meeting"])
def test_mbar_reduces_to_bar_for_two_states(apart, n):
    # With K=2, MBAR must reproduce BAR exactly on the same reduced potentials (harmonic states).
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


def test_boltzmann_combine_degenerate_adds_no_entropy():
    T = 298.15
    d, sigma = -154.0, 0.4
    dg, std, w = boltzmannCombineReferenceEnergies([d] * 4, [sigma] * 4, temperature=T)
    # The combination is the logarithm of the mean exponential, without a degeneracy term. In the
    # degenerate limit it returns d exactly, with no +kT ln N for the number of microstates in the
    # macrostate. The rotamer entropy is part of the uniform macrostate and microstate proposal of
    # SingleSiteMove, not of the reference energy. A sum that includes the entropy counts it twice
    # with that proposal. This gives a bias of kT ln 4 for carboxylates, which the validation at pH
    # = pKa detects.
    assert dg == pytest.approx(d)
    assert list(w) == pytest.approx([0.25, 0.25, 0.25, 0.25])
    # With equal weights of 1/4, sigma_macro = sqrt(4 (sigma/4)^2) = sigma/2, so averaging reduces
    # the error.
    assert std == pytest.approx(sigma / 2.0)


def test_boltzmann_combine_matches_direct_macrostate_free_energy_minus_entropy():
    # An independent check against the textbook expression G = -kT ln sum exp(-G_i/kT). The
    # deprotonated reference is not zero, so the cancellation of G_deprot is tested too. The stored
    # reference is the physical macrostate value minus kT ln N (see the docstring of
    # boltzmannCombineReferenceEnergies).
    T = 298.15
    kt = _kt(T)
    G_deprot = 5.0
    G = np.array([10.0, 12.0, 10.0, 13.5])                 # microstate free energies
    G_prot_macro = -kt * math.log(float(np.sum(np.exp(-G / kt))))
    physical = G_deprot - G_prot_macro                     # deprotonation free energy of the macrostate
    dgref_i = G_deprot - G                                 # charging free energy of each microstate
    dg, _std, w = boltzmannCombineReferenceEnergies(dgref_i, [0.0] * 4, temperature=T)
    assert dg == pytest.approx(physical - kt * math.log(4))
    # The two most stable microstates dominate. They have the same, lowest G.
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
    # Bounds without a degeneracy term: the result lies at most kT ln N below the highest microstate
    # value and never above it.
    kt = _kt(298.15)
    assert max(deltas) - kt * math.log(len(deltas)) - 1e-9 <= dg <= max(deltas) + 1e-9


def test_boltzmann_combine_order_invariant():
    a = boltzmannCombineReferenceEnergies([-150.0, -152.0, -158.0], [0.4, 0.5, 0.6], 298.15)
    b = boltzmannCombineReferenceEnergies([-158.0, -150.0, -152.0], [0.6, 0.4, 0.5], 298.15)
    assert a[0] == pytest.approx(b[0])                       # dG_macro does not depend on the order
    assert a[1] == pytest.approx(b[1])                       # neither does its error
    assert sorted(a[2]) == pytest.approx(sorted(b[2]))       # the same set of weights


def test_boltzmann_combine_dominated_by_most_stable_microstate():
    # One microstate is far more stable (much larger dG_ref) than the others and carries almost all
    # the weight. The result is its value minus the kT ln N of the mean.
    dg, std, w = boltzmannCombineReferenceEnergies(
        [-100.0, -160.0, -162.0], [0.5, 0.4, 0.3], temperature=298.15)
    assert w[0] > 0.999
    assert dg == pytest.approx(-100.0 - _kt(298.15) * math.log(3), abs=0.05)
    assert std == pytest.approx(0.5, abs=0.05)               # the error is that of this microstate


def test_boltzmann_combine_temperature_broadens_weights():
    deltas = [-150.0, -154.0]
    _c, _sc, w_cold = boltzmannCombineReferenceEnergies(deltas, [0.0, 0.0], temperature=200.0)
    _h, _sh, w_hot = boltzmannCombineReferenceEnergies(deltas, [0.0, 0.0], temperature=600.0)
    # Compare with the exact two-state Boltzmann weight, w[0] = sigmoid((dg0 - dg1)/kT).
    gap = deltas[0] - deltas[1]                              # +4 kJ/mol, so state 0 is more stable
    for T, w in ((200.0, w_cold), (600.0, w_hot)):
        p0 = 1.0 / (1.0 + math.exp(-gap / _kt(T)))
        assert w[0] == pytest.approx(p0)
        assert w[1] == pytest.approx(1.0 - p0)
    assert w_cold[0] > w_hot[0] > 0.5                        # at higher temperature the weights approach uniform


def test_boltzmann_combine_error_matches_monte_carlo():
    # The delta-method sigma must agree with a direct Monte Carlo propagation of the microstate
    # errors.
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


# --- MBAR with more than two states: gauge, weights and overlap ---

def _gaussian_ladder(n_states, spread, tilt, n=4000, seed=0):
    """Sample harmonic states ``u_k(x) = 0.5 (x - x_k)^2 + c_k`` at ``x ~ N(x_k, 1)``.

    The mean shift ``x_k`` sets the overlap of the windows. ``c_k`` is the exact free-energy offset.
    ``Z_k`` does not depend on the shift, so ``dF = c_last - c_0``. Returns ``(u_kn, N_k,
    dF_exact)``."""
    rng = np.random.default_rng(seed)
    x_k = np.linspace(0.0, spread, n_states)
    c_k = np.linspace(0.0, tilt, n_states)
    x = np.concatenate([rng.normal(x_k[k], 1.0, n) for k in range(n_states)])
    u_kn = 0.5 * (x[None, :] - x_k[:, None]) ** 2 + c_k[:, None]
    return u_kn, [n] * n_states, tilt


def test_mbar_recovers_multistate_free_energies():
    # MBAR is meant for many states. With K = 6 it must recover a known analytic offset.
    u_kn, N_k, dF = _gaussian_ladder(6, spread=3.0, tilt=2.5, n=5000, seed=1)
    f = mbar(u_kn, N_k)
    assert (f[-1] - f[0]) == pytest.approx(dF, abs=0.1)


def test_mbar_weights_states_by_sample_count():
    # The windows of a ladder can have different lengths, and a state can have no samples. Its free
    # energy then follows from the samples of the other states.
    rng = np.random.default_rng(12)
    counts, x_k, c_k = [20000, 200, 0, 6000], np.array([0.0, 1.0, 1.5, 2.0]), np.array([0.0, 1.0, 1.7, -0.5])
    x = np.concatenate([rng.normal(x_k[k], 1.0, n) for k, n in enumerate(counts)])
    u_kn = 0.5 * (x[None, :] - x_k[:, None]) ** 2 + c_k[:, None]
    f = mbar(u_kn, counts)
    assert f == pytest.approx(c_k, abs=0.05)
    assert mbarWeights(u_kn, counts, f).sum(axis=1) == pytest.approx(np.ones(4), abs=1e-5)


def test_mbar_of_one_sampled_state_is_the_exponential_average():
    # A state without samples must not be counted as if it had one. With 20 samples, that would give
    # 2.47 instead of 2.41.
    w = np.random.default_rng(0).normal(3.0, 1.0, 20)
    f = mbar(np.array([np.zeros(20), w]), [20, 0])
    assert f[1] == pytest.approx(-math.log(np.mean(np.exp(-w))), abs=1e-6) == pytest.approx(bar(w, [])[0], abs=1e-6)


@pytest.mark.parametrize("guess", [[0.0, 1.0, 1.7, -0.5], [5.0, -40.0, 60.0, 3.0]], ids=["the answer", "far from it"])
def test_mbar_result_does_not_depend_on_initial_guess(guess):
    u_kn, N_k, _ = _gaussian_ladder(4, spread=2.0, tilt=1.5, n=2000, seed=3)
    assert mbar(u_kn, N_k, fGuess=np.array(guess)) == pytest.approx(mbar(u_kn, N_k), abs=1e-6)
    assert guess[0] in (0.0, 5.0)                            # the initial guess is not modified


def _asInThePaper(u_kn, N_k, f):
    """Return the free energies that the MBAR equations give for ``f``.

    At the solution they are equal to ``f``."""
    mixture = np.logaddexp.reduce(np.log(np.asarray(N_k, dtype=float))[:, None] + f[:, None] - u_kn, axis=0)
    new = -np.logaddexp.reduce(-u_kn - mixture, axis=1)
    return new - new[0]


@pytest.mark.parametrize("states, spread, tilt, start, most", [
    (6, 3.0, 2.5, "the ladder", 5), (24, 46.0, -160.0, "the ladder", 5), (60, 150.0, 2000.0, "the ladder", 5),
    (24, 46.0, -160.0, "far off", 25), (24, 60.0, 700.0, "far off", 25), (24, 46.0, -160.0, "shuffled", 25), (8, 20.0, -4000.0, "shuffled", 25)])
def test_mbar_solves_the_equations_of_the_paper_in_few_passes(monkeypatch, states, spread, tilt, start, most):
    # Iterating the equations as they are written takes hundreds of passes if neighboring states
    # overlap little. The bootstrap of a production run would then take hours.
    import protonica.calibration._estimators as estimators
    u_kn, N_k, _ = _gaussian_ladder(states, spread=spread, tilt=tilt, n=200, seed=5)
    exact, rng, passes = np.linspace(0.0, tilt, states), np.random.default_rng(2), []
    if start == "shuffled":                                  # here states next to each other in the list are not neighbors and do not overlap
        order = rng.permutation(states)
        u_kn = u_kn[order][:, (200 * order[:, None] + np.arange(200)).ravel()]
        exact = exact[order] - exact[order[0]]
    for name in ("_mixture", "_fromSamples"):
        monkeypatch.setattr(estimators, name, lambda *arguments, real=getattr(estimators, name): passes.append(1) or real(*arguments))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = mbar(u_kn, N_k, fGuess=rng.normal(0.0, 300.0, states) if start == "far off" else None)
    assert _asInThePaper(u_kn, N_k, f) == pytest.approx(f, abs=1e-8) and len(passes) <= most
    assert f == pytest.approx(exact, abs=6.0)                # loose, because there are few samples and little overlap
    if states == 6:                                          # only here does the slow iteration converge quickly
        slow = np.zeros(states)
        for _ in range(3000):
            slow = _asInThePaper(u_kn, N_k, slow)
        assert f == pytest.approx(slow, abs=1e-9)


@pytest.mark.parametrize("states, frames, off", [(2, 5, 30.0), (3, 2, 30.0), (4, 3, 20.0), (6, 30, 30.0)])
def test_mbar_converges_from_poor_guess_with_few_samples(states, frames, off):
    # If every Newton step is accepted without a check, one of these four cases oscillates forever.
    for seed in range(12):
        u_kn, N_k, _ = _gaussian_ladder(states, spread=3.0 * (states - 1), tilt=5.0, n=frames, seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            f = mbar(u_kn, N_k, fGuess=np.random.default_rng(100 + seed).normal(0.0, off, states), maxIterations=40)
        assert _asInThePaper(u_kn, N_k, f) == pytest.approx(f, abs=1e-7)


def test_mbar_in_chunks_matches_whole_array(monkeypatch):
    import protonica.calibration._estimators as estimators
    u_kn, N_k, _ = _gaussian_ladder(5, spread=8.0, tilt=3.0, n=100, seed=6)
    N_k = [100, 0, 100, 100, 100]
    u_kn = np.delete(u_kn, np.s_[100:200], axis=1)
    whole = mbar(u_kn, N_k)
    weights = mbarWeights(u_kn, N_k, whole)
    monkeypatch.setattr(estimators, "_CHUNK", 7)             # 57 chunks and a remainder of one
    assert mbar(u_kn, N_k) == pytest.approx(whole, abs=1e-9)
    assert mbarWeights(u_kn, N_k, whole) == pytest.approx(weights, rel=1e-12)


def test_resample_is_solved_without_copying_samples():
    u_kn, N_k, _ = _gaussian_ladder(5, spread=8.0, tilt=3.0, n=300, seed=6)
    f, rng = mbar(u_kn, N_k), np.random.default_rng(8)
    weights = mbarWeights(u_kn, N_k, f)
    for _ in range(5):
        times = np.concatenate([_blockResample(count, 7, rng) for count in N_k])
        change, steps = _changeToSolution(weights, np.asarray(N_k, dtype=float), times)
        copied = np.repeat(np.arange(u_kn.shape[1]), times.astype(int))
        assert steps < 6 and f + change - (f + change)[0] == pytest.approx(mbar(u_kn[:, copied], N_k), abs=1e-6)


def test_disconnected_states_keep_their_guessed_offset():
    # There are two pairs of states, 100 widths apart. The samples determine the difference within
    # each pair, but not the difference between the pairs.
    rng = np.random.default_rng(4)
    x_k, c_k = np.array([0.0, 1.0, 100.0, 101.0]), np.array([0.0, 0.5, 0.0, -0.5])
    u_kn = 0.5 * (np.concatenate([rng.normal(x, 1.0, 5000) for x in x_k])[None, :] - x_k[:, None]) ** 2 + c_k[:, None]
    for guess in (None, np.array([0.0, 0.0, 7.0, 7.0])):
        f = mbar(u_kn, [5000] * 4, fGuess=guess)
        assert (f[1] - f[0], f[3] - f[2]) == (pytest.approx(0.5, abs=0.06), pytest.approx(-0.5, abs=0.06))
        assert 0.5 * (f[2] + f[3]) - 0.5 * (f[0] + f[1]) == pytest.approx(0.0 if guess is None else 7.0, abs=0.05)


def test_mbar_warns_if_not_converged():
    u_kn, N_k, _ = _gaussian_ladder(24, spread=46.0, tilt=-160.0, n=200, seed=5)
    with pytest.warns(RuntimeWarning, match=r"did not converge to tol=1e-07 within 3 iterations"):
        mbar(u_kn, N_k, fGuess=np.linspace(0.0, 300.0, 24), maxIterations=3)


def test_mbar_gauge_and_weights_normalized():
    u_kn, N_k, _ = _gaussian_ladder(5, spread=2.0, tilt=1.0, n=3000, seed=2)
    f = mbar(u_kn, N_k)
    assert f[0] == pytest.approx(0.0, abs=1e-12)             # gauge f_0 = 0
    w = mbarWeights(u_kn, N_k, f)
    assert w.shape == (5, sum(N_k))
    assert np.allclose(w.sum(axis=1), 1.0)                   # the weights of each state sum to 1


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


# --- MBAR uncertainty: autocorrelation time and moving-block bootstrap ---

def test_integrated_autocorr_time_constant_series_is_one():
    # A series with zero variance has no correlation to integrate, so tau is 1.
    assert _integrated_autocorr_time(np.ones(200)) == 1.0


def test_integrated_autocorr_time_short_series_is_one():
    assert _integrated_autocorr_time(np.array([1.0, 2.0, 3.0])) == 1.0    # series with n < 4


def test_integrated_autocorr_time_white_noise_is_near_one():
    x = np.random.default_rng(0).normal(size=20000)
    tau = _integrated_autocorr_time(x)
    assert 1.0 <= tau < 2.0                                  # uncorrelated, so the IAT is about 1


def test_integrated_autocorr_time_grows_with_correlation():
    # An AR(1) series x_t = phi x_{t-1} + eps has an IAT of about (1 + phi)/(1 - phi). For phi=0.8
    # this is about 9, so it must be well above 3.
    rng = np.random.default_rng(1)
    phi, n = 0.8, 20000
    x = np.empty(n)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    tau_corr = _integrated_autocorr_time(x)
    tau_white = _integrated_autocorr_time(rng.normal(size=n))
    assert tau_corr > 3.0
    assert tau_corr > tau_white                              # a correlated series has a larger IAT


@pytest.mark.parametrize("frames, block", [(20, 4), (24, 6), (23, 6), (3, 10), (5, 5), (1, 1), (0, 4)])
def test_block_resample_keeps_frame_count(frames, block):
    # A resample consists of blocks that start anywhere, and the last one is cut off. If a block
    # does not fit, single frames are drawn.
    own, theirs = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(20):
        if block < frames:
            begins = own.integers(0, frames - block + 1, size=-(-frames // block))
            expected = [begin + k for begin in begins for k in range(block)][:frames]
        else:
            expected = list(own.integers(0, frames, size=frames)) if frames else []
        times = _blockResample(frames, block, theirs)
        assert times.tolist() == [expected.count(frame) for frame in range(frames)] and times.sum() == frames


def test_charging_free_energy_mbar_uncertainty_path_populates_diagnostics():
    # This test covers the uncertainty estimate. With real MD frames (more than 1 per window) and
    # numBootstrap>0, the block-bootstrap std, the overlap and effective sample size per window and
    # the sequential-BAR cross-check must all be filled with sensible values. A weak repulsion
    # between like charges keeps the toy MD stable. The free energies on a fixed configuration are
    # tested separately.
    sim, _nb = _toy_charge_sim(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0), r=0.4)
    protocol = CalibrationProtocol(numWindows=5, equilibrationSteps=0, productionSteps=12,
                                   sampleInterval=1, numBootstrap=32, seed=20260728)
    res = chargingFreeEnergyMBAR(sim, 0, 1, protocol)
    assert math.isfinite(res.deltaG)
    assert res.framesPerWindow > 1                         # more than 1 frame is kept per window
    assert res.blockLength >= 1
    assert res.std > 0.0 and math.isfinite(res.std)          # the bootstrap gives a nonzero spread
    assert res.nEffMin > 0.0
    assert 0.0 < res.overlapMin < 1.0                       # a real cosine overlap, not the default of 1.0
    assert res.barDeltaG == pytest.approx(res.deltaG, abs=5.0)   # the BAR cross-check agrees with MBAR


@pytest.mark.parametrize("frames, block, told", [
    (12, 3, None),
    (11, 3, "The windows are too short for a standard error. Each has 11 frames, in blocks of 3 that may be "
            "correlated. The reported error is too small. Take more samples (CalibrationProtocol.productionSteps)."),
    (1, 2, "The windows are too short for a standard error. Each has 1 frames, in blocks of 2 that may be "
           "correlated. Take more samples (CalibrationProtocol.productionSteps)."),        # no standard error to report
])
def test_window_too_short_for_error_estimate_warns(monkeypatch, recwarn, frames, block, told):
    import protonica.calibration._charging as calibration
    monkeypatch.setattr(calibration, "_integrated_autocorr_time", lambda _series: block / 2.0)
    sim, _nb = _toy_charge_sim(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0), r=0.4)
    protocol = CalibrationProtocol(numWindows=4, equilibrationSteps=0, productionSteps=frames, sampleInterval=1,
                                   numBootstrap=8, seed=1)
    result = chargingFreeEnergyMBAR(sim, 0, 1, protocol)
    assert (result.framesPerWindow, result.blockLength) == (frames, block)
    assert math.isnan(result.std) if frames == 1 else result.std > 0.0       # with one frame there is no error, not 0.00
    said = [(w.category, w.filename, str(w.message)) for w in recwarn.list if "too short" in str(w.message)]
    assert said == ([] if told is None else [(RuntimeWarning, __file__, told)])
    recwarn.clear()
    chargingFreeEnergyMBAR(sim, 0, 1, protocol, numBootstrap=0)               # no error is requested
    assert not [w for w in recwarn.list if "too short" in str(w.message)]


def test_windows_without_overlap_leave_the_free_energy_undetermined():
    # Two states with 40 frames each, and every frame is 60 to 80 kT higher in the other state. Any
    # small free-energy difference solves the equations. An iteration that starts at zero stops
    # there, for the data and for every resample, which gives 0.00 +/- 0.00. Only the overlap shows
    # the problem.
    rng = np.random.default_rng(5)
    u_kn = np.zeros((2, 80))
    u_kn[1, :40], u_kn[0, 40:] = rng.uniform(60.0, 80.0, 40), rng.uniform(60.0, 80.0, 40)
    f = mbar(u_kn, [40, 40])
    assert f == pytest.approx([0.0, 0.0], abs=1e-20)
    assert mbarOverlaps(mbarWeights(u_kn, [40, 40], f)) == pytest.approx([0.0], abs=1e-20)


@pytest.mark.parametrize("overlaps, told", [
    ((0.5, 0.012, 0.4), "The windows at lambda = 0.333333 and 0.666667 hardly overlap (overlapMin is 0.012, on a scale "
                        "from 0 to 1). The free energy between them is not reliable, and the standard error does not "
                        "show this. Use more windows (CalibrationProtocol.numWindows)."),
    ((0.03, 0.5, 0.4), None)])
def test_poorly_overlapping_windows_warn(monkeypatch, recwarn, overlaps, told):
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
    # The optional progress hook must report (steps_done, total_steps) several times per window, so
    # that a long window still updates. The values increase monotonically and end at 100%. This does
    # not depend on the MD.
    sim, _nb = _toy_charge_sim(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0), r=0.4)
    protocol = CalibrationProtocol(numWindows=4, equilibrationSteps=0, productionSteps=4,
                                   sampleInterval=1, numBootstrap=0, seed=1)
    calls = []
    chargingFreeEnergyMBAR(sim, 0, 1, protocol, progress=lambda done, total: calls.append((done, total)))
    total = 4 * (0 + 4 * 1)                                  # numWindows * (equil + n_samples*interval)
    assert calls, "progress hook never fired"
    assert all(t == total for _d, t in calls)               # the total is constant
    steps = [d for d, _t in calls]
    assert steps == sorted(steps)                           # monotonic, never decreasing
    assert steps[-1] == total                               # ends at 100 %
    assert len(calls) > protocol.numWindows                  # several updates per window, not one


def test_ukn_dump_keeps_array_names(tmp_path):
    # The arrays of the dump are named after the keywords of the call that writes them. These names
    # belong to the file format and not to the API. Older dumps and the offline analysis that reads
    # them must stay compatible.
    sim, _nb = _toy_charge_sim(q_prot=(0.3, 0.3), q_deprot=(0.0, 0.0), r=0.4)
    protocol = CalibrationProtocol(numWindows=4, equilibrationSteps=0, productionSteps=4,
                                   sampleInterval=1, numBootstrap=0, seed=1)
    path = str(tmp_path / "ukn.npz")
    chargingFreeEnergyMBAR(sim, 0, 1, protocol, uknPath=path)
    with np.load(path) as dump:
        assert sorted(dump.files) == ["N_k", "block_len", "lambdas", "rt_kJ_per_mol", "stride", "u_kn",
                                      "volumes_nm3"]


# --- macrostateChargingFreeEnergy (exact on a fixed configuration) ---

def _degenerate_microstate_sim(r=0.3):
    """Build two point charges with one site on the Reference platform.

    The site has two identical protonated microstates and one discharged deprotonated state. On a
    fixed configuration the charging free energies are exact energy differences. The value for the
    two equal microstates together can therefore be compared exactly with the value for one of them."""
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
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site], seed=1,
                        platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(r, 0, 0)] * u.nanometer)
    return sim, nb


def test_macrostate_charging_free_energy_single_state_matches_energy_difference():
    sim, nb = _toy_charge_sim(q_prot=(0.5, -0.5), q_deprot=(0.0, 0.0), r=0.3)
    expected = _direct_energy_difference(sim, nb)
    m = macrostateChargingFreeEnergy(sim, [0], 1, _fixed_config_protocol())
    assert m.deltaG == pytest.approx(expected, abs=1e-2)    # reduces to a single MBAR charging free energy
    assert [s for s, _r in m.microstates] == [0]
    assert m.weights == pytest.approx([1.0])
    assert m.overlapMin == m.microstates[0][1].overlapMin


def test_macrostate_charging_free_energy_combines_degenerate_microstates():
    sim, _nb = _degenerate_microstate_sim(r=0.3)
    protocol = _fixed_config_protocol()
    single = macrostateChargingFreeEnergy(sim, [0], 2, protocol).deltaG
    m = macrostateChargingFreeEnergy(sim, [0, 1], 2, protocol)
    # For two identical microstates, the combination without a degeneracy term returns the value of
    # one microstate. It is the logarithm of the mean exponential, so there is no +kT ln 2. The
    # weights are 50/50.
    assert m.deltaG == pytest.approx(single, abs=1e-2)
    assert [s for s, _r in m.microstates] == [0, 1]
    assert m.weights == pytest.approx([0.5, 0.5], abs=1e-3)
    assert sum(m.weights) == pytest.approx(1.0)


# --- channelMicrostates / titratableProtonName / carboxylateSymmetryReport --------------

def _carboxylate_site():
    """Build an AS4-like site with a deprotonated state and four protonated microstates.

    Each microstate has exactly one of the four carboxyl dummy protons charged. HD11 and HD21 are
    syn (H-O-C=O about 0 deg, the dominant rotamer). HD12 and HD22 are anti (about 180 deg). See the
    note on naming in carboxylateSymmetryReport."""
    protons = ["HD11", "HD12", "HD21", "HD22"]
    states = [ProtonationState(atoms=[_atom(p, i, 0.0) for i, p in enumerate(protons)], protonCount=0)]
    for on in protons:
        states.append(ProtonationState(
            atoms=[_atom(p, i, 0.42 if p == on else 0.0) for i, p in enumerate(protons)], protonCount=1))
    return TitrationSite(residueIndex=0, residueName="AS4", currentState=0, protonationStates=states)


def _fake_mbar(dg, std):
    """Return an MbarChargingResult with only the fields that the symmetry check reads (deltaG,
    std)."""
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
    """Build an NPRO-like site with one protonated state and two neutral microstates.

    The protonated state has both amine protons. There is one neutral microstate per nitrogen
    invertomer, with H3 as a dummy, or with H2 as a dummy and H3 carrying the charge of H2."""
    names = ["N", "H2", "H3"]

    def state(charges, count):
        return ProtonationState(atoms=[_atom(n, i, q) for i, (n, q) in enumerate(zip(names, charges))],
                                protonCount=count)
    return TitrationSite(residueIndex=0, residueName="NPRO", currentState=0, protonationStates=[
        state((-0.2, 0.3, 0.3), 2), state((-0.5, 0.3, 0.0), 1), state((-0.5, 0.0, 0.3), 1)])


def _invertomer_sim(r=0.3, q_second=(0.05, -0.05)):
    """Build two point charges on the Reference platform with a fixed configuration.

    There is one charged (protonated) state and two deprotonated microstates with different reduced
    charges. The charging free energy of each edge is therefore an exact energy difference, and the
    two deprotonated microstates differ."""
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
    """Return the potential energy for each of the ``states`` of the first site at the current
    configuration."""
    lambdas = sim._lambdas
    saved = {name: sim.context.getParameter(name) for name in lambdas.siteNames(0)}
    energies = []
    for state in states:
        lambdas.setState(sim.context, 0, state)
        energies.append(sim.context.getState(getEnergy=True).getPotentialEnergy()
                        .value_in_unit(u.kilojoule_per_mole))
    for name, value in saved.items():                        # restore the original values of the site
        sim.context.setParameter(name, value)
    return energies


def test_channel_edges_carboxylate_span_protonated_states():
    assert channelEdges(_carboxylate_site(), "default") == ([(1, 0), (2, 0), (3, 0), (4, 0)], "protonated")


def test_channel_edges_proline_amine_span_both_invertomers():
    assert channelEdges(_invertomer_site(), "default") == ([(0, 1), (0, 2)], "deprotonated")


def test_channel_edges_single_pair_and_named_channel_are_protonated_side():
    assert channelEdges(_single_proton_site(), "default") == ([(0, 1)], "protonated")
    assert channelEdges(_histidine_site(), "HD1") == ([(0, 2)], "protonated")    # HIP -> HIE


def test_channel_edges_refuses_a_channel_degenerate_on_both_sides():
    site = _invertomer_site()
    site.protonationStates.insert(1, site.protonationStates[0])   # a second protonated microstate
    with pytest.raises(NotImplementedError):
        channelEdges(site, "default")


def test_channel_microstates_error_points_to_channel_edges():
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
    # An independent check with one protonated state and two deprotonated microstates. The
    # protonated free energy is not zero, so its cancellation is tested too. The physical
    # deprotonation free energy of the macrostate is G_deprot_macro - G_prot, with G_deprot_macro =
    # -kT ln sum exp(-G_j/kT). The reference without a degeneracy term adds kT ln N back.
    # SingleSiteMove divides out the two invertomers of the neutral form with its factor 1/g within
    # the macrostate, as it does for the four placements in a carboxylic acid.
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
    assert [s for s, _r in m.microstates] == [1, 2]          # each edge is listed under its invertomer
    assert m.microstates[0][1].deltaG == pytest.approx(e1 - e0, abs=1e-2)
    assert m.microstates[1][1].deltaG == pytest.approx(e2 - e0, abs=1e-2)
    assert m.weights[1] > m.weights[0] > 0.2                  # state 2 is more stable and keeps some weight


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
    # OD1 (HD11/HD12) and OD2 (HD21/HD22) agree for each rotamer, so the result is consistent.
    named = [(1, _fake_mbar(-150.0, 0.5), "HD11"), (3, _fake_mbar(-150.2, 0.5), "HD21"),   # syn
             (2, _fake_mbar(-148.0, 0.5), "HD12"), (4, _fake_mbar(-148.1, 0.5), "HD22")]   # anti
    rep = carboxylateSymmetryReport(named)
    assert rep["consistent"] is True
    assert set(rep["syn"]["states"]) == {1, 3}
    assert set(rep["anti"]["states"]) == {2, 4}
    assert rep["syn"]["within_tolerance"] and rep["anti"]["within_tolerance"]
    assert rep["threshold_sigma"] == 2.5


def test_carboxylate_symmetry_report_flags_inconsistent_rotamer():
    # The syn pair of OD1 and OD2 differs by 10 kJ/mol, far above the threshold, so it is flagged as
    # under-converged.
    named = [(1, _fake_mbar(-150.0, 0.3), "HD11"), (3, _fake_mbar(-160.0, 0.3), "HD21"),
             (2, _fake_mbar(-148.0, 0.3), "HD12"), (4, _fake_mbar(-148.1, 0.3), "HD22")]
    rep = carboxylateSymmetryReport(named)
    assert rep["consistent"] is False
    assert rep["syn"]["within_tolerance"] is False
    assert rep["anti"]["within_tolerance"] is True


def test_carboxylate_symmetry_report_none_when_not_four_microstates():
    assert carboxylateSymmetryReport([(0, _fake_mbar(-1.0, 0.1), "HG")]) is None


# ---------------------------------------------------------------------------
# mbarStride and the sampling interval at which every frame can be kept
# ---------------------------------------------------------------------------

def test_stride_defaults_to_one_and_can_be_set():
    """The stride is part of the protocol.

    macrostateChargingFreeEnergy passes only the protocol to chargingFreeEnergyMBAR, so this is how
    the stride reaches it."""
    assert CalibrationProtocol().mbarStride == 1
    assert CalibrationProtocol(mbarStride=4).mbarStride == 4


def test_the_autocorrelation_estimator_is_biased_on_a_few_hundred_points():
    """The estimator of the autocorrelation time is biased for a few hundred points.

    On an uncorrelated series it returns a block length of 3 about 44 % of the time. A single window
    at this minimum therefore shows nothing. For this reason the test of the cap averages over
    windows instead of applying a threshold to one window."""
    rng = np.random.default_rng(1)
    blocks = [math.ceil(2.0 * _integrated_autocorr_time(rng.standard_normal(257)))
              for _ in range(2000)]
    assert 0.3 < np.mean([b >= 3 for b in blocks]) < 0.6
    # A length of 5 or 6 occurs in well under 1 % of trials. A single window with a long block can be
    # chance, while the mean over the windows is precise.
    assert np.percentile(blocks, 99) <= 4
    assert np.mean([b >= 5 for b in blocks]) < 0.01


def test_mean_iat_over_windows_detects_correlation():
    """Check the threshold that the test of the cap uses.

    An uncorrelated series gives a mean IAT of about 1.09, and a lag-1 correlation of only 0.1
    already gives about 1.31. The value 1.20 lies well between them."""
    rng = np.random.default_rng(4)
    white = np.mean([_integrated_autocorr_time(rng.standard_normal(257)) for _ in range(24)])
    corr = []
    for _ in range(24):
        x = np.zeros(257)
        for i in range(1, 257):
            x[i] = 0.1 * x[i - 1] + rng.standard_normal()
        corr.append(_integrated_autocorr_time(x))
    assert white < 1.20 < np.mean(corr)


def test_correlation_time_uses_energy_difference():
    """Check that the correlation time is taken from u_j(x) - u_k(x).

    The bulk solvent cancels in this difference. The total reduced potential also contains solvent
    relaxation that the result does not depend on. It overestimated the correlation time of a capped
    cysteine about eightfold."""
    rng = np.random.default_rng(5)
    n_states, frames = 4, 200
    bulk = np.cumsum(rng.standard_normal(frames))          # a slow drift shared by all states
    local = rng.standard_normal((frames, n_states))        # fast and specific to each window
    samples = [bulk[:, None] + local for _ in range(n_states)]
    total = _integrated_autocorr_time(samples[0][:, 0])
    delta = _integrated_autocorr_time(_window_delta(samples, 0, n_states))
    assert delta < total                                   # the shared drift cancels in the difference


@pytest.mark.parametrize("phi, min_block", [(0.5, 3), (0.9, 10)])
def test_correlated_series_is_not_reported_at_the_cap(phi, min_block):
    """A run whose retained frames are still correlated is limited by sampling, not by the cap.

    It must not be reported as limited by the cap."""
    rng = np.random.default_rng(2)
    x = np.zeros(257)
    for i in range(1, len(x)):
        x[i] = phi * x[i - 1] + rng.standard_normal()
    assert math.ceil(2.0 * _integrated_autocorr_time(x)) >= min_block


def test_the_result_reports_stride_one_by_default():
    """--combine also reads task files that were written without this field."""
    assert MbarChargingResult(-1.0, 0.1, 0.5, 100.0, 10, 2, -1.0).stride == 1


def test_default_sample_interval_exceeds_correlation_time():
    """Check that the default sampling interval is longer than the measured correlation time.

    mbarStride keeps every sample, which is only valid if sampleInterval is longer than the
    correlation time. On a GPU, a capped CYS gave 0.20 ps at lambda 0, rising to 0.37 ps at lambda
    0.9. The default of 500 steps is 1 ps with a 2 fs time step, 2.7 times the longest of these.
    Consecutive samples are therefore independent to about 7%."""
    worst_tau_ps = 0.37
    interval_ps = CalibrationProtocol().sampleInterval * 2.0 / 1000.0
    assert CalibrationProtocol().mbarStride == 1
    assert interval_ps / worst_tau_ps > 2.0


def test_macrostate_reports_coarsest_microstate_stride():
    fine = MbarChargingResult(-1.0, 0.1, 0.5, 100.0, 10, 2, -1.0, 1)
    coarse = MbarChargingResult(-1.0, 0.1, 0.5, 100.0, 10, 4, -1.0, 7)
    assert MacrostateReference(-1.0, 0.1, [0.5, 0.5], [(0, fine), (1, fine)]).stride == 1
    assert MacrostateReference(-1.0, 0.1, [0.5, 0.5], [(0, fine), (1, coarse)]).stride == 7


def test_macrostate_reports_mean_box_volume():
    results = [MbarChargingResult(-1.0, 0.1, 0.5, 100.0, 10, 2, -1.0, volumeMean=volume) for volume in (20.0, 30.0, 40.0)]
    assert MacrostateReference(-1.0, 0.1, [0.8, 0.1, 0.1], list(enumerate(results))).volumeMean == pytest.approx(30.0)
    assert math.isnan(MacrostateReference(-1.0, 0.1, [], []).volumeMean)


# ---------------------------------------------------------------------------
# The box and its water content
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cysteineInWater():
    """Return capped cysteine in a cubic box of 2.4 nm, as addSolvent packs it, with a barostat that
    can relax it."""
    return buildSolvatedModelCompound(amber_input("CYS"), CpHForceField(_XML, "tip3p.xml"), minimize=False, seed=5, pressure=1.0,
                                      barostatInterval=10_000, platform=Platform.getPlatformByName("Reference"))


def _resize(context, factor):
    """Scale the box by ``factor`` in each direction and move the molecules apart accordingly, as a
    barostat does."""
    state = context.getState(getPositions=True)
    positions = state.getPositions(asNumpy=True)._value.copy()
    for molecule in map(list, context.getMolecules()):
        positions[molecule] += (factor - 1.0) * positions[molecule].mean(axis=0)
    context.setPeriodicBoxVectors(*(factor * state.getPeriodicBoxVectors(asNumpy=True)))
    context.setPositions(positions)


def test_box_offset_follows_missing_water(cysteineInWater, tmp_path):
    simulation = cysteineInWater
    waters = sum(residue.name == "HOH" for residue in simulation.topology.residues())
    solute = sum(atom.element.mass._value for atom in simulation.topology.atoms() if atom.residue.name != "HOH")
    atOneBar = waters / WATER_DENSITIES["tip3p"] + 0.73 * solute / 602.214       # nm^3, of water and of cysteine
    perDensity = 2.2235 / (8.31446e-3 * 298.15 * math.log(10.0))                 # 0.390, as in the guide
    # The mean volume of a run can be given. The box as addSolvent packs it is too large to be such
    # a mean.
    packed = simulation.context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3)
    assert packed > 1.03 * atOneBar
    with pytest.raises(ValueError, match="because the contents of the box have a volume of about.*Relax the box at constant pressure"):
        boxOffset(simulation, volume=packed)
    for given in (atOneBar, atOneBar * u.nanometer**3, 1000 * atOneBar * u.angstrom**3):
        assert boxOffset(simulation, volume=given) == pytest.approx(perDensity * (32.3 - waters / atOneBar), rel=1e-5)
    assert boxOffset(simulation, volume=1.01 * atOneBar) > boxOffset(simulation, volume=atOneBar)     # less water, a higher pKa
    volume = 0.985 * atOneBar
    _resize(simulation.context, (volume / packed) ** (1 / 3))
    assert boxOffset(simulation) == pytest.approx(perDensity * (32.3 - waters / volume), rel=1e-5)
    # A run records it with every log entry, for the box and temperature of that step.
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
    A stand-in for the simulation that boxOffset() reads.

    It has a box with the given numbers of molecules of each kind, or 2900 waters if none are given.
    The box is ``size`` times as large as these molecules take up in water at 1 bar.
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
    ({"table": ReferenceEnergies()}, "do not contain the water density of their calibration boxes"),
    ({"method": mm.NonbondedForce.CutoffPeriodic}, r"are not a lattice sum \(CutoffPeriodic\)"),
    ({"oxygen": 0.4}, "its water model is not known"),
    ({"contents": [(*_PROTEIN, 5)]}, "its water model is not known .no water"),
    ({"contents": [(*_WATER, 2900), (*_LIPID, 40)]}, "4 % of its mass is not water, ions, protein or nucleic acid"),
    ({"size": 1.04, "barostat": False}, r"the contents of the box have a volume of about \d\d\.\d\d nm\^3 at 1 bar, but the box has 9\d\.\d\d nm\^3"),
])
def test_an_offset_that_is_not_known_is_refused_with_the_reason(settings, reason):
    simulation = _boxed(*settings.pop("contents", ()), **settings)
    with pytest.raises(ValueError, match=f"The offset of the simulation box is not known, because .*{reason}"):
        boxOffset(simulation)
    assert _boxOfRun(simulation)[0] is None                           # and its logs do not record one


@pytest.mark.parametrize("other", [(*_LIPID, 9), (*_SODIUM, 300), (*_PROTEIN, 400), (*_CAP, 40), (*_NUCLEOTIDE, 400)])
def test_ligands_ions_and_chains_leave_the_offset_known(other):
    simulation = _boxed((*_WATER, 2900), other)
    offset = pytest.approx(0.38954 * (32.3 - 2900 / simulation.volume), abs=1e-3)
    assert boxOffset(simulation) == offset and boxOffset(_boxed((*_WATER, 2900), other, barostat=False)) == offset
    assert boxOffset(simulation) > boxOffset(_boxed())                            # they take the place of water


@pytest.mark.parametrize("contents", [((*_WATER, 2900),), ((*_WATER, 1000), (*_PROTEIN, 1000)), ((*_WATER, 1000), (*_SODIUM, 5000)),
                                      ((*_WATER, 1000), (*_NUCLEOTIDE, 1000)), ((*_WATER, 1000), (*_CAP, 1000))])
def test_box_offset_is_refused_for_implausible_volume(contents):
    """The formula applies to missing water, not to water at a lower density, nor to a volume in
    another unit."""
    simulation = _boxed(*contents)
    for size, known in ((0.001, False), (0.975, False), (0.985, True), (1.015, True), (1.025, False), (1000.0, False)):
        if known:
            assert boxOffset(simulation, volume=size * simulation.volume) == pytest.approx(boxOffset(_boxed(*contents, size=size)))
            continue
        with pytest.raises(ValueError, match="because the contents of the box have a volume of about"):
            boxOffset(simulation, volume=size * simulation.volume)
    for nothing in (0.0, -88.0, math.nan):
        with pytest.raises(ValueError, match=rf"but the box has {nothing:g} nm.*Relax the box at constant pressure\.$"):
            boxOffset(simulation, volume=nothing)
    # The volume at a single moment is further from the mean. Three standard deviations are 1.2 to
    # 1.6 % in these boxes, and 2.3 to 2.6 % together with the 2 %.
    far = math.hypot(0.02, 3 * math.sqrt(0.0024 / simulation.volume))
    for size, known in ((0.998 - far, False), (1.002 - far, True), (0.998 + far, True), (1.002 + far, False)):
        held = _boxed(*contents, size=size, barostat=False)
        assert (_boxOfRun(held)[0] is not None) == known
        assert _boxOfRun(_boxed(*contents, size=size))[0] is not None                      # a barostat lets the box relax
        assert boxOffset(held, volume=simulation.volume) == boxOffset(simulation)          # for example the mean volume
        if known:
            assert boxOffset(held) == pytest.approx(0.38954 * (32.3 - contents[0][3] / held.volume), abs=1e-3)
        else:
            with pytest.raises(ValueError, match=r"because the contents of the box have a volume of about.*mean volume of a run that did this "
                                                 r"\(volume=\)"):
                boxOffset(held)


def test_box_volume_check_allows_for_temperature():
    warm, cold = (_boxed(size=1.025, temperature=temperature) for temperature in (340.0, 298.15))
    assert boxOffset(warm, volume=warm.volume) == pytest.approx(0.38954 * 298.15 / 340 * (32.3 - 2900 / warm.volume), abs=1e-3)
    with pytest.raises(ValueError, match="because the contents of the box have a volume of about"):
        boxOffset(cold, volume=cold.volume)
    # The water models differ in how much they expand. At 340 K TIP3P takes up 3.8 % more than at
    # 298 K, and OPC 1.2 %. Each value may be off by 2 %.
    for size, known in ((0.997, True), (1.012, True), (1.038, True), (1.055, True), (0.985, False), (1.065, False)):
        if known:
            boxOffset(warm, volume=size * warm.volume / 1.025)
            continue
        with pytest.raises(ValueError, match="because the contents of the box have a volume of about"):
            boxOffset(warm, volume=size * warm.volume / 1.025)

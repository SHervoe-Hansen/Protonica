"""
Tests for OpenCpH.calibration -- the reference-energy calibration machinery.

The deterministic pieces are exercised here: the Bennett acceptance-ratio estimator (against
analytic offset-Gaussian work), the channel/state-pair identification (single-pKa sites and
histidine's two channels referenced to the fully protonated form), the finite-size
correction, the self-consistent refine step, the JSON writer, and the charging-free-energy
plumbing end-to-end on a fixed configuration (where the free energy is exactly the energy
difference). The actual solvated-residue Delta G_ref values need converged explicit-solvent
MD and are not computed here.
"""
import json
import math
import os

import numpy as np
import pytest
import openmm as mm
from openmm import Platform, unit as u

from OpenCpH.cphforcefield import CpHForceField
from OpenCpH.cphsimulation import CpHSimulation
from OpenCpH.integrator import createCpHMDIntegrator
from OpenCpH.ncmc import LinearPerturbation
from OpenCpH.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite
from OpenCpH.calibration import (
    CalibrationProtocol,
    ChannelCalibration,
    bar,
    build_solvated_model_compound,
    calibrate_reference_energies,
    calibrate_site,
    charging_free_energy,
    discover_model_compounds,
    identify_transformations,
    refine_reference_energy,
    write_reference_energies,
)
from ._amber_inputs import amber_input

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_XML = os.path.join(_ROOT, "data", "amber10-constph.xml")
_HDEF = os.path.join(_ROOT, "data", "carboxylprotons.xml")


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

    estimate, std = bar(w_f, w_r, n_bootstrap=100, rng=rng)
    assert estimate == pytest.approx(dF, abs=0.1)
    assert 0.0 < std < 0.1


def test_bar_symmetric_distributions_give_zero():
    rng = np.random.default_rng(1)
    w = rng.normal(0.5, 1.0, size=4000)         # identical forward/reverse -> dF = 0
    estimate, _ = bar(w, w, n_bootstrap=0)
    assert estimate == pytest.approx(0.0, abs=0.05)


def test_bar_deterministic_work_returns_the_work_value():
    # Zero-variance work (single deterministic sample each way): dF is exactly the work.
    estimate, _ = bar([3.5], [-3.5], n_bootstrap=0)
    assert estimate == pytest.approx(3.5, abs=1e-6)


# ---------------------------------------------------------------------------
# Transformation identification
# ---------------------------------------------------------------------------

def _atom(name, index, charge):
    return Atom(name, index, NonBondedParams(charge, 0.1, 0.0))


def _single_proton_site():
    # LYS-like: state 0 protonated (HZ1 on), state 1 deprotonated (HZ1 off).
    return TitrationSite(
        residue_index=0, residue_name="LYS", current_state=0,
        protonation_states=[
            ProtonationState(atoms=[_atom("NZ", 0, -0.3), _atom("HZ1", 1, 0.34)], proton_count=1),
            ProtonationState(atoms=[_atom("NZ", 0, -0.8), _atom("HZ1", 1, 0.0)], proton_count=0),
        ],
    )


def _histidine_site():
    # HIP (both on) / HID (HD1 on, HE2 off) / HIE (HD1 off, HE2 on).
    return TitrationSite(
        residue_index=0, residue_name="HIP", current_state=0,
        protonation_states=[
            ProtonationState(atoms=[_atom("ND1", 0, -0.4), _atom("HD1", 1, 0.39),
                                    _atom("NE2", 2, -0.4), _atom("HE2", 3, 0.39)], proton_count=2),
            ProtonationState(atoms=[_atom("ND1", 0, -0.4), _atom("HD1", 1, 0.36),
                                    _atom("NE2", 2, -0.5), _atom("HE2", 3, 0.0)], proton_count=1),
            ProtonationState(atoms=[_atom("ND1", 0, -0.5), _atom("HD1", 1, 0.0),
                                    _atom("NE2", 2, -0.4), _atom("HE2", 3, 0.33)], proton_count=1),
        ],
    )


def test_identify_transformations_single_pka_channel():
    site = _single_proton_site()
    (transform,) = identify_transformations(site, ["default"])
    assert transform.key == "default"
    assert transform.protonated_state == 0        # HZ1 on
    assert transform.deprotonated_state == 1       # HZ1 off
    assert transform.toggling == ("HZ1",)


def test_identify_transformations_histidine_references_fully_protonated():
    site = _histidine_site()
    transforms = {t.key: t for t in identify_transformations(site, ["HD1", "HE2"])}
    # Every channel is referenced to HIP (state 0), removing exactly one proton.
    assert transforms["HD1"].protonated_state == 0
    assert transforms["HD1"].deprotonated_state == 2      # HIP -> HIE removes HD1
    assert transforms["HD1"].toggling == ("HD1",)
    assert transforms["HE2"].protonated_state == 0
    assert transforms["HE2"].deprotonated_state == 1      # HIP -> HID removes HE2
    assert transforms["HE2"].toggling == ("HE2",)


def test_identify_transformations_unresolvable_channel_raises():
    site = _single_proton_site()
    with pytest.raises(ValueError):
        identify_transformations(site, ["HZ9"])   # no state removes a proton named HZ9


# ---------------------------------------------------------------------------
# Refine, JSON output
# ---------------------------------------------------------------------------

def test_refine_reference_energy_direction_and_fixed_point():
    T = 298.15 * u.kelvin
    rt = (u.MOLAR_GAS_CONSTANT_R * T).value_in_unit(u.kilojoule_per_mole)
    # Already balanced -> no change.
    assert refine_reference_energy(5.0, 0.5, T) == pytest.approx(5.0)
    # Over-protonated (f > 0.5) -> increase Delta G_ref (disfavour A- more).
    up = refine_reference_energy(5.0, 0.6, T)
    assert up > 5.0
    assert up == pytest.approx(5.0 + rt * math.log(0.6 / 0.4), rel=1e-12)
    # Under-protonated -> decrease.
    assert refine_reference_energy(5.0, 0.4, T) < 5.0
    with pytest.raises(ValueError):
        refine_reference_energy(5.0, 0.0, T)


def test_discover_model_compounds_finds_the_six(tmp_path):
    compounds = discover_model_compounds(os.path.join(_ROOT, "data", "pdbs"))
    assert set(compounds) == {"ASP", "CYS", "GLU", "HIS", "LYS", "TYR"}
    assert all(path.endswith("-NME.pdb") for path in compounds.values())

    # Custom directory + no matches -> empty (does not raise).
    (tmp_path / "ACE-XYZ-NME.pdb").write_text("")
    assert set(discover_model_compounds(str(tmp_path))) == {"XYZ"}


def test_write_reference_energies_roundtrips(tmp_path):
    path = str(tmp_path / "gref.json")
    write_reference_energies(
        path,
        {"AS4": {"default": -12.3}, "HIP": {"HD1": 4.5, "HE2": 6.7}},
        forcefield="amber10", water_model="tip3p", model="charge_accumulation",
    )
    with open(path) as handle:
        data = json.load(handle)
    assert data["metadata"]["units"] == "kJ/mol"
    assert data["metadata"]["model"] == "charge_accumulation"
    assert data["residues"]["AS4"]["default"] == pytest.approx(-12.3)
    assert data["residues"]["HIP"] == {"HD1": pytest.approx(4.5), "HE2": pytest.approx(6.7)}


# ---------------------------------------------------------------------------
# Charging free energy end-to-end on a fixed configuration
# ---------------------------------------------------------------------------

def _toy_charge_sim(q_prot=(0.5, -0.5), q_deprot=(0.0, 0.0), r=0.3):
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
        residue_index=0, residue_name="AS4", current_state=0,
        protonation_states=[
            ProtonationState(atoms=[_atom("A", 0, q_prot[0]), _atom("B", 1, q_prot[1])], proton_count=1),
            ProtonationState(atoms=[_atom("A", 0, q_deprot[0]), _atom("B", 1, q_deprot[1])], proton_count=0),
        ],
    )
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                        Platform.getPlatformByName("Reference"))
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(r, 0, 0)] * u.nanometer)
    return sim, nb


def _direct_energy_difference(sim, nb):
    """U(deprotonated) - U(protonated) at the current fixed configuration."""
    pert = LinearPerturbation()
    site = sim.titrationSites[0]
    a_from, a_to = site.protonation_states[0].atoms, site.protonation_states[1].atoms

    def energy(lam):
        pert.apply(nb, a_from, a_to, lam)
        nb.updateParametersInContext(sim.context)
        return sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    diff = energy(1.0) - energy(0.0)
    pert.apply(nb, a_from, a_to, 0.0)                       # restore protonated charges
    nb.updateParametersInContext(sim.context)
    return diff


def _fixed_config_protocol():
    # No MD: sample the fixed initial configuration once per window, so the charging free
    # energy is exactly the (telescoping) energy difference between the endpoints.
    return CalibrationProtocol(n_windows=6, equilibration_steps=0, production_steps=1,
                               sample_interval=0, n_bootstrap=0)


def test_charging_free_energy_recovers_energy_difference_on_fixed_config():
    sim, nb = _toy_charge_sim(q_prot=(0.5, -0.5), q_deprot=(0.0, 0.0), r=0.3)
    expected = _direct_energy_difference(sim, nb)          # +0.25 * k / r > 0
    assert expected > 0.0

    delta_g, _ = charging_free_energy(sim, 0, 1, _fixed_config_protocol())
    assert delta_g == pytest.approx(expected, abs=1e-3)


def test_charging_free_energy_restores_context_charges():
    sim, nb = _toy_charge_sim()
    q_before = nb.getParticleParameters(0)[0].value_in_unit(u.elementary_charge)
    charging_free_energy(sim, 0, 1, _fixed_config_protocol())
    q_after = nb.getParticleParameters(0)[0].value_in_unit(u.elementary_charge)
    assert q_after == pytest.approx(q_before)              # snapshot/restore left it untouched


def test_calibrate_site_orchestrates_default_channel():
    sim, nb = _toy_charge_sim(q_prot=(0.6, -0.6), q_deprot=(0.0, 0.0), r=0.35)
    expected = _direct_energy_difference(sim, nb)

    result = calibrate_site(sim, _fixed_config_protocol(), keys=["default"])
    assert set(result) == {"default"}
    delta_g, _ = result["default"]
    assert delta_g == pytest.approx(expected, abs=1e-3)


# ---------------------------------------------------------------------------
# End-to-end: build a real solvated model compound and run the estimator
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_build_solvated_model_compound_and_calibrate(tmp_path):
    # The whole runnable pipeline on a real explicit-solvent box (Reference platform, tiny
    # unconverged protocol): build ACE-CYS-NME -> solvate (PME) -> minimise -> charging FE.
    cph_ff = CpHForceField(_XML)
    sim = build_solvated_model_compound(
        amber_input("CYS"), cph_ff, hydrodef_xml=_HDEF,
        extra_forcefield_files=["tip3p.xml"],
        padding_nm=1.2, nonbonded_cutoff_nm=1.0, minimize_iterations=25,
    )
    assert sim.titrationSites[0].residue_name == "CYS"
    assert sim.system.getNumParticles() > 100          # actually solvated

    protocol = CalibrationProtocol(n_windows=3, equilibration_steps=2, production_steps=4,
                                   sample_interval=2, n_bootstrap=0)
    result = calibrate_site(sim, protocol)
    assert set(result) == {"default"}
    delta_g, _ = result["default"]
    assert math.isfinite(delta_g)

    write_reference_energies(str(tmp_path / "cys.json"), {"CYS": {"default": delta_g}},
                             forcefield="amber10", water_model="tip3p",
                             model="charge_accumulation")
    assert (tmp_path / "cys.json").exists()


@pytest.mark.slow
def test_calibrate_reference_energies_driver_end_to_end(tmp_path):
    # The top-level driver: from a data/pdbs structure straight to a written JSON, keyed by the
    # built site's constant-pH residue name. One residue (CYS) with a tiny protocol.
    pdbs = discover_model_compounds(os.path.join(_ROOT, "data", "pdbs"))
    out = str(tmp_path / "gref.json")
    protocol = CalibrationProtocol(n_windows=3, equilibration_steps=2, production_steps=4,
                                   sample_interval=2, n_bootstrap=0)
    result = calibrate_reference_energies(
        {"CYS": pdbs["CYS"]},
        forcefield_files=[_XML, "tip3p.xml"],
        hydrodef_xml=_HDEF, protocol=protocol,
        solvation={"padding_nm": 1.0, "nonbonded_cutoff_nm": 1.0, "minimize_iterations": 15},
        output_path=out, verbose=False,
    )
    assert set(result) == {"CYS"}                      # keyed by the built residue name
    cal = result["CYS"]["default"]
    assert isinstance(cal, ChannelCalibration)
    assert math.isfinite(cal.delta_g)
    assert cal.delta_g_refined is None                 # estimator-only (validate not set)
    assert cal.value == cal.delta_g

    data = json.load(open(out))
    assert data["residues"]["CYS"]["default"] == pytest.approx(cal.value)
    assert data["metadata"]["model"] == "charge_accumulation"


@pytest.mark.slow
def test_calibrate_reference_energies_with_validation(tmp_path):
    # Both steps: estimator (B) + validation/refine (A). Tiny protocol -> this checks the B+A
    # wiring populates the result (not convergence).
    pdbs = discover_model_compounds(os.path.join(_ROOT, "data", "pdbs"))
    protocol = CalibrationProtocol(n_windows=3, equilibration_steps=2, production_steps=4,
                                   sample_interval=2, n_bootstrap=0,
                                   validation_iterations=6, validation_md_steps=5)
    result = calibrate_reference_energies(
        {"CYS": pdbs["CYS"]},
        forcefield_files=[_XML, "tip3p.xml"],
        hydrodef_xml=_HDEF, protocol=protocol,
        validate=True, refine_rounds=1,
        solvation={"padding_nm": 1.0, "nonbonded_cutoff_nm": 1.0, "minimize_iterations": 15},
        verbose=False,
    )
    cal = result["CYS"]["default"]
    assert math.isfinite(cal.delta_g)                                    # B
    assert cal.fraction_protonated is not None and 0.0 <= cal.fraction_protonated <= 1.0  # A
    assert cal.delta_g_refined is not None and math.isfinite(cal.delta_g_refined)
    assert cal.pKa == pytest.approx(8.3)                                 # CYS pKa
    assert cal.value == cal.delta_g_refined                             # refined is the answer

"""
CUDA platform smoke + precision tests for the Week-31 pre-merge inspection.

These tests only run when the CUDA platform is available, so they are skipped on CPU-only /
CI machines. Run them on the GPU box before merging::

    pytest protonica/tests/test_cuda_platform.py -v -s        # -s to see the precision numbers

What they check, and why it matters
-----------------------------------
* End-to-end runnability on CUDA (build -> solvate -> minimize -> run -> short
  calibration) at ``Precision="mixed"``, asserting finite energies, a valid protonation
  trajectory, a sane acceptance rate, and a finite charging free energy.

* PRECISION. The NCMC work accumulates *small differences* of large PME energies
  (``U_new - U_old`` per lambda segment; the calibration BAR reduced energies are differences
  too). On CUDA's default single precision those differences are dominated by round-off, which
  biases the work and hence the acceptance and the calibrated Delta G_ref. The precision test
  quantifies this: it compares a small-lambda-step energy difference at single / mixed / double
  precision on one fixed configuration, and asserts that mixed tracks double. The single-vs-
  double gap it prints is the discussion point -- it is why production and calibration should
  use ``platformProperties={"Precision": "mixed"}`` (or double).

* PARAMETER OFFSETS. The production switch drives NonbondedForce global parameters
  (``Context.setParameter``) rather than rewriting per-particle charges, so it is not bit-identical
  to a direct build. On the GPU it must nonetheless land on each state's energy (matching a fresh
  direct build to platform precision) and accumulate protocol work that telescopes to Delta U with
  no propagation. Those two tests are the offset-path analogs of the direct-write PME check.
"""
import math
import os
import warnings

import pytest
import openmm as mm
import openmm.app as app
from openmm import unit as u

from protonica.cphforcefield import CpHForceField
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import NCMC_INTEGRATOR_INDEX, createCpHMDIntegrator, ncmcOnDeviceSwitch
from protonica.modeller import CpHModeller
from protonica.ncmc import NCMCDriver, PropagationKernel, NCMCEngine
from protonica.moves import Proposal
from protonica.referenceenergies import ReferenceEnergies
from protonica.calibration import (
    CalibrationProtocol,
    buildSolvatedModelCompound,
    calibrateSite,
    identifyTransformations,
)
from ._amber_inputs import amber_input
from ._direct_writes import writeInterpolated

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_XML = os.path.join(_ROOT, "protonica", "data", "amber10-constph.xml")


def _cuda_platform():
    try:
        return mm.Platform.getPlatformByName("CUDA")
    except Exception:
        return None


CUDA = _cuda_platform()

# Skip the whole module without CUDA; every test here is also a (multi-second) MD run.
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(CUDA is None, reason="CUDA platform not available"),
]


def _cys_model_compound(precision="mixed", padding=1.0, **switch_kwargs):
    """A small solvated ACE-CYS-NME model compound on CUDA at the given precision.

    Extra keyword arguments go on to ``buildSolvatedModelCompound``, which is how a test picks
    the switching protocol (``perturbationSteps`` / ``propagationSteps`` / ``ncmcDriver``).
    That has to be settled here rather than afterwards: :class:`CpHSimulation` builds the
    propagator's switching program to match the driver it is given, and the program is unrolled
    for one ``stepsPerSegment``, so a driver reassigned later would disagree with it.
    """
    cphFF = CpHForceField(_XML)
    sim = buildSolvatedModelCompound(
        amber_input("CYS"), cphFF,
        extraForcefieldFiles=["tip3p.xml"], padding=padding,
        platform=CUDA, platformProperties={"Precision": precision},
        **switch_kwargs,
    )
    sim.pH = 8.5                                          # CYS pKa
    return sim


# ---------------------------------------------------------------------------
# End-to-end runnability on CUDA
# ---------------------------------------------------------------------------

def test_cuda_build_and_run_is_finite_and_sane():
    sim = _cys_model_compound(precision="mixed")
    energy = (sim.context.getState(getEnergy=True).getPotentialEnergy()
              .value_in_unit(u.kilojoule_per_mole))
    assert math.isfinite(energy)

    site = sim.titrationSites[0]
    sim.resetTitrationStatistics()
    for _ in range(30):                                     # 30 sweeps, 50 MD steps before each
        sim.step(50)
        sim.titrate()
    final = sim.getProtonationStates()

    # A valid protonation trajectory and a sane acceptance rate (moves were attempted, and the
    # rate is a real fraction -- not nan, which is what noisy/NaN work would produce).
    assert all(0 <= s < site.getNumStates() for s in final)
    assert sim.getTitrationStatistics().numAttempts > 0
    assert 0.0 <= sim.getTitrationStatistics().acceptanceRate <= 1.0
    # Energy is still finite after the run (no NaN blow-up from the switching).
    post = (sim.context.getState(getEnergy=True).getPotentialEnergy()
            .value_in_unit(u.kilojoule_per_mole))
    assert math.isfinite(post)


def test_cuda_short_calibration_is_finite():
    sim = _cys_model_compound(precision="mixed")
    protocol = CalibrationProtocol(numWindows=6, equilibrationSteps=200, productionSteps=1000,
                                   sampleInterval=100, numBootstrap=50, seed=1)
    result = calibrateSite(sim, protocol)
    assert set(result) == {"default"}
    deltaG, std = result["default"]
    assert math.isfinite(deltaG)
    assert math.isfinite(std) and std >= 0.0
    print(f"\n[CUDA mixed] CYS charging Delta G_ref = {deltaG:.2f} +/- {std:.2f} kJ/mol "
          f"(SHORT/unconverged -- scale the protocol for production)")


# ---------------------------------------------------------------------------
# Precision: the reason to use mixed (not single) for NCMC + calibration
# ---------------------------------------------------------------------------

def test_cuda_campaign_is_calibrated_and_titrated_by_the_command(tmp_path, capsys):
    """The command as a job calls it, with the GPU by its number. (Too short for a value: that everything goes together.)"""
    from protonica.calibration._campaign import main
    from protonica.calibration import CalibrationCampaign
    (tmp_path / "small.toml").write_text(
        'forcefieldFiles = ["amber10-constph.xml", "tip3p.xml"]\nstructures = ["CYS", "HIS"]\n'
        '[protocol]\npreset = "quick"\nproductionSteps = 5000\nvalidationIterations = 6\nvalidationMDSteps = 500\n[solvation]\nequilibrationSteps = 5000\n')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main([str(tmp_path / "small.toml"), "--gpus-per-node", "1", "--validate"]) == 0
    print("\n" + capsys.readouterr().out)
    campaign = CalibrationCampaign(tmp_path / "small")
    results = [campaign._read(campaign._folder(task), "result.json") for task in campaign.tasks]
    assert [result["platform"] for result in results] == ["CUDA"] * 3 and all(math.isfinite(result["deltaG"]) for result in results)
    assert len(campaign.getValidation()) == 3


def test_cuda_switch_obeys_crooks_theorem():
    """The switch in both directions at constant pressure, 10 ps long: the slope is 1 within an error of some tenths."""
    from protonica.calibration import crooksTest
    simulation = buildSolvatedModelCompound(
        app.PDBFile(os.path.join(_ROOT, "protonica", "data", "pdbs", "ACE-CYS-NME.pdb")), CpHForceField(_XML), extraForcefieldFiles=["tip3p.xml"],
        pressure=1.0 * u.bar, equilibrationSteps=25000, engine=NCMCEngine(perturbationSteps=100), platform=CUDA)
    works = crooksTest(simulation, 0, 1, chains=4, numSamples=10, sampleInterval=1000, equilibrationSteps=10000)
    works.printReport()
    assert works.numFailed == 0 and works.obeyed is not False and abs(works.deltaG + 382.0) < 6.0


def test_cuda_switch_that_comes_apart_is_counted():
    """A step of 12 fs in the switch alone: OpenMM finds a coordinate that is no number in the middle of it, and the dynamics goes on from where it was."""
    from protonica.calibration import crooksTest
    base, forcefield = _cys_model_compound(precision="mixed"), CpHForceField(_XML, "tip3p.xml")
    state = base.context.getState(getPositions=True)
    base.topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())
    modeller = CpHModeller(base.topology, state.getPositions())
    modeller.addTitratableHydrogens(forcefield, pH=None)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    simulation = CpHSimulation(modeller.topology, system, createCpHMDIntegrator(langevinStepSize=2.0 * u.femtoseconds, vvStepSize=12.0 * u.femtoseconds),
                               modeller.getTitrationSites(), engine=NCMCEngine(perturbationSteps=20, propagationSteps=20), platform=CUDA)
    simulation.context.setPositions(modeller.positions)
    works = crooksTest(simulation, 0, 1, chains=2, numSamples=2, sampleInterval=50, equilibrationSteps=100)
    works.printReport()
    assert works.numFailed == 8 and works.acceptance == 0.0
    simulation.step(100)
    energy = simulation.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    assert math.isfinite(energy) and energy < 0.0


def test_cuda_precision_energy_difference_mixed_tracks_double():
    # Build one solvated, minimized configuration; then evaluate a small-lambda-step energy
    # difference (one NCMC-like perturbation) at each precision on the SAME configuration and
    # SAME system, so the only variable is the platform precision.
    sim = _cys_model_compound(precision="mixed")
    system = sim.system
    positions = sim.context.getState(getPositions=True).getPositions()
    site = sim.titrationSites[0]
    lambdas = sim._lambdas

    transform = identifyTransformations(site, ["default"])[0]

    def energy_difference(precision, lam_step=0.1):
        context = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtoseconds),
                             CUDA, {"Precision": precision})
        context.setPositions(positions)

        def energy(lam):
            # the production path: the site's globals a fraction lam along the edge
            for name, value in lambdas.interpolated(0, transform.protonatedState,
                                                    transform.deprotonatedState, lam).items():
                context.setParameter(name, value)
            return (context.getState(getEnergy=True).getPotentialEnergy()
                    .value_in_unit(u.kilojoule_per_mole))

        return energy(lam_step) - energy(0.0)

    d_single = energy_difference("single")
    d_mixed = energy_difference("mixed")
    d_double = energy_difference("double")

    print(f"\nsmall-lambda-step dU (kJ/mol): single={d_single:+.4f}  mixed={d_mixed:+.4f}  "
          f"double={d_double:+.4f}")
    print(f"|single - double| = {abs(d_single - d_double):.4f} kJ/mol   "
          f"|mixed - double| = {abs(d_mixed - d_double):.6f} kJ/mol")

    assert all(math.isfinite(x) for x in (d_single, d_mixed, d_double))
    # Mixed precision must reproduce double closely -- this is the recommended setting. (Tune
    # the tolerance to your system if needed; the printed single-double gap is the reason to
    # avoid single precision for NCMC work and calibration.)
    assert abs(d_mixed - d_double) < 1.0


@pytest.mark.parametrize("asked, precision", [
    ({}, "mixed"), ({"platform": CUDA}, "mixed"), ({"platform": CUDA, "platformProperties": {"DeviceIndex": "0"}}, "mixed"),
    *(({"platform": CUDA, "platformProperties": {"Precision": each}}, each) for each in ("single", "mixed", "double"))])
def test_cuda_simulation_computes_in_mixed_precision_unless_another_is_named(asked, precision):
    # What the tests above are the reason for. A Context that is reinitialized is made anew from the
    # properties that it was given, and takes a checkpoint of the same precision only.
    from protonica.moves import MoveSet
    from protonica.tests.test_cphsimulation import _as4_pieces
    system, topology, site = _as4_pieces()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim = CpHSimulation(topology, system, createCpHMDIntegrator(), [site], pH=4.0,
                            moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies(), **asked)
    said = [str(w.message) for w in caught if "computes in single precision" in str(w.message)]
    assert len(said) == (precision == "single")
    for preserve in (True, False):
        platform = sim.context.getPlatform()
        assert platform.getName() == "CUDA" and platform.getPropertyValue(sim.context, "Precision") == precision
        sim.context.reinitialize(preserveState=preserve)
    assert platform.getPropertyValue(sim.context, "Precision") == precision


@pytest.mark.parametrize("own", [
    {}, {"platform": CUDA}, {"platform": CUDA, "platformProperties": {"DeviceIndex": "0"}}])
def test_cuda_gb_model_computes_in_mixed_precision(own):
    # The moves of the hybrid engine are decided in this Context.
    from protonica.hybrid import HybridGBEngine
    from protonica.tests.test_hybrid import _vacuum_compound
    system, topology, _, sites = _vacuum_compound("AS4")
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, pH=4.0, platform=CUDA,
                        engine=HybridGBEngine(**own), referenceEnergies=ReferenceEnergies({"AS4": 0.0}))
    context = sim.titration.move.gbModel.context
    assert context.getPlatform().getPropertyValue(context, "Precision") == "mixed"


def test_cuda_charge_update_matches_fresh_pme_context():
    # The PME reciprocal-update guarantee (verified exactly on Reference in
    # test_pme_charge_update.py) must also hold on CUDA, on the real solvated model compound
    # for the net-charge-changing deprotonation: updating charges via the production path must
    # match a FRESH CUDA context carrying those charges (to platform precision).
    sim = _cys_model_compound(precision="mixed")
    system = sim.system
    positions = sim.context.getState(getPositions=True).getPositions()
    site = sim.titrationSites[0]

    transform = identifyTransformations(site, ["default"])[0]

    # Switch to the deprotonated state via the production path: the site's globals.
    sim._lambdas.setState(sim.context, 0, transform.deprotonatedState)
    updated = (sim.context.getState(getEnergy=True).getPotentialEnergy()
               .value_in_unit(u.kilojoule_per_mole))

    # A fresh CUDA context on the same system, put at the same vertex.
    fresh_context = mm.Context(system, mm.VerletIntegrator(1.0 * u.femtoseconds),
                               CUDA, {"Precision": "mixed"})
    fresh_context.setPositions(positions)
    sim._lambdas.setState(fresh_context, 0, transform.deprotonatedState)
    fresh = (fresh_context.getState(getEnergy=True).getPotentialEnergy()
             .value_in_unit(u.kilojoule_per_mole))

    print(f"\n[CUDA mixed] deprotonated energy: updated={updated:.4f}  fresh={fresh:.4f}  "
          f"|dE|={abs(updated - fresh):.4f} kJ/mol")
    assert math.isfinite(updated) and math.isfinite(fresh)
    assert abs(updated - fresh) < 2.0      # match to platform precision (tune per system)


# ---------------------------------------------------------------------------
# Parameter-offset switch on CUDA (the migrated production path)
#
# Protonica switches protonation states by driving NonbondedForce GLOBAL parameters
# (Context.setParameter on parameter offsets), never by rewriting per-particle charges. That is
# arithmetically different from the old direct write -- the effective charge is base_ref +
# global*offset rather than a stored base_state -- so the two are NOT bit-identical, and (like any
# single/mixed-precision change) neither is reproducible bit-for-bit across platforms. What must
# hold, and is all that matters for a Monte Carlo + MD method, is that at a fixed configuration the
# offset path lands on each state's energy to platform precision, and that the switch's protocol
# work is a correct estimator. These tests pin both on the GPU.
# ---------------------------------------------------------------------------

def _energy_kJ(context):
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)


def _fresh_context_energy_in_state(system, positions, site, stateIndex, platform, precision):
    """
    Ground-truth energy of a protonation state, built the direct way (no offset globals driven).

    Deserializes a clean copy of the system, zeroes the default of every offset global (registration
    set them to encode the state each site was in at build time, which need not be the reference),
    writes the state's charges/1-4s straight into the NonbondedForce base parameters via
    :func:`~protonica.tests._direct_writes.writeInterpolated`, and reads the energy on a fresh
    Context -- so the effective parameters are exactly the state's, reached without driving any global.
    """
    clean = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    for force in clean.getForces():
        if hasattr(force, "setGlobalParameterDefaultValue"):
            for j in range(force.getNumGlobalParameters()):
                if force.getGlobalParameterName(j).startswith("protonica_lambda_"):
                    force.setGlobalParameterDefaultValue(j, 0.0)
    nonbonded = next(f for f in clean.getForces() if isinstance(f, mm.NonbondedForce))
    reference = site.protonationStates[0]
    target = site.protonationStates[stateIndex]
    writeInterpolated(nonbonded, reference.atoms, target.atoms, 1.0,
                      reference.exceptions, target.exceptions)     # every global is zero: base is what runs
    context = mm.Context(clean, mm.VerletIntegrator(1.0 * u.femtoseconds), platform,
                         {"Precision": precision})
    context.setPositions(positions)
    return _energy_kJ(context)


@pytest.mark.parametrize("precision,tol", [("single", 1.5), ("mixed", 0.5), ("double", 1e-2)])
def test_cuda_offset_switch_matches_direct_build_per_state(precision, tol):
    # Selecting each protonation state through the offset globals must give the same PME energy as a
    # fresh context with that state's charges written directly into the base parameters -- on CUDA,
    # at each precision, for the same fixed configuration. This is the offset-vs-direct comparison
    # the flag-based A/B used to make; it now runs against a direct reference built in the test.
    sim = _cys_model_compound(precision=precision)
    positions = sim.context.getState(getPositions=True).getPositions()
    site = sim.titrationSites[0]

    worst = 0.0
    for stateIndex in range(site.getNumStates()):
        sim.protonation.setStateVector([stateIndex])              # drive the switch via offset globals
        offset_energy = _energy_kJ(sim.context)
        direct_energy = _fresh_context_energy_in_state(
            sim.system, positions, site, stateIndex, CUDA, precision)
        gap = abs(offset_energy - direct_energy)
        worst = max(worst, gap)
        assert math.isfinite(offset_energy) and math.isfinite(direct_energy)
        assert gap < tol, (f"state {stateIndex} at {precision}: offset {offset_energy:.4f} vs "
                           f"direct {direct_energy:.4f} kJ/mol (gap {gap:.4f})")
    print(f"\n[CUDA {precision}] offset-vs-direct energy: worst per-state gap = {worst:.6f} kJ/mol "
          f"(tol {tol})")


def test_cuda_offset_switch_work_telescopes_to_delta_U():
    # The sharpest correctness check of the switch on the GPU: with no MD propagation the coordinates
    # are fixed, so the offset switch's accumulated protocol work must equal Delta U = U(new) - U(old)
    # for that configuration. This exercises the real production switch (Context.setParameter per
    # segment) and the work accumulation together, on CUDA mixed precision.
    # The protocol is chosen at construction, not by reassigning the driver afterwards: the
    # propagator's switching program is built to match the driver and unrolled for its
    # stepsPerSegment, so the two cannot be made to disagree on a live Context.
    sim = _cys_model_compound(precision="mixed", engine=NCMCEngine(perturbationSteps=50, propagationSteps=0))

    old, new = 0, 1
    sim.protonation.setStateVector([old])
    u_old = _energy_kJ(sim.context)
    sim.protonation.setStateVector([new])
    u_new = _energy_kJ(sim.context)
    sim.protonation.setStateVector([old])                          # back to old before the switch
    delta_u = u_new - u_old

    work = sim.titration.ncmcMove.run(Proposal(sites=[0], oldStates=[old], newStates=[new]))[0]
    work_kJ = work.value_in_unit(u.kilojoule_per_mole)
    print(f"\n[CUDA mixed] offset switch work = {work_kJ:.4f} kJ/mol, Delta U = {delta_u:.4f} "
          f"kJ/mol (|diff| = {abs(work_kJ - delta_u):.6f})")
    assert math.isfinite(work_kJ)
    assert abs(work_kJ - delta_u) < 1.0      # telescoping is exact in exact arithmetic; FP round-off only


# ---------------------------------------------------------------------------
# Production scale: the offset switch on solvated HEWL
#
# Every other offset check here drives a single-site model compound. A real protein carries many
# titratable sites, each owning its own global parameters (a carboxylate owns four), and builds them
# through the whole pipeline: PDB, hydrogen placement, solvation, PME. This is the production-scale
# integration check, and it is why it lives with the other slow GPU tests.
# ---------------------------------------------------------------------------

_HEWL_PDB = os.path.join(_ROOT, "examples", "anniversary_hewl", "4LYT_cphmd.pdb")


@pytest.mark.skipif(not os.path.exists(_HEWL_PDB), reason="HEWL structure not available")
def test_cuda_offset_switch_on_solvated_hewl_telescopes():
    # The propagator carries the switch, and reuses each segment's final energy as the next one's
    # starting energy. So the sum cancels term by term and does not collect the round-off of mixed
    # precision, and the tolerance is a tight one.
    tol = 1e-2
    cphFF = CpHForceField(_XML)
    cphFF.loadFile("tip3p.xml")
    pdb = app.PDBFile(_HEWL_PDB)
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller.addTitratableHydrogens(cphFF)                 # every side chain that can titrate
    sites = modeller.getTitrationSites()                   # the protein's, which stays first in the solvent

    modeller.addSolvent(cphFF, model="tip3p", padding=1.0 * u.nanometer, neutralize=False)
    system = cphFF.createSystem(modeller.topology, nonbondedMethod=app.PME,
                                 nonbondedCutoff=1.0 * u.nanometer,
                                 constraints=app.HBonds, rigidWater=True)

    sim = CpHSimulation(
        modeller.topology, system, createCpHMDIntegrator(langevinTemperature=298.15 * u.kelvin),
        sites, platform=CUDA, platformProperties={"Precision": "mixed"},
        engine=NCMCEngine(perturbationSteps=50, propagationSteps=0, freeze="solute"))
    sim.context.setPositions(modeller.positions)
    assert ncmcOnDeviceSwitch(sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)) is not None

    assert len(sim.titrationSites) > 1, "expected HEWL to carry several titratable sites"
    # Many sites, and the carboxylates are multi-state, so the map owns well more than one global.
    assert len(sim._lambdas.names()) > len(sim.titrationSites)

    site0 = sim.titrationSites[0]
    old = site0.currentState
    new = (old + 1) % site0.getNumStates()
    before = sim.protonation.getStateVector()
    switched = list(before)
    switched[0] = new

    # Delta U at the (fixed) starting coordinates, read by selecting each state vector.
    sim._lambdas.setStateVector(sim.context, before)
    u_old = _energy_kJ(sim.context)
    sim._lambdas.setStateVector(sim.context, switched)
    u_new = _energy_kJ(sim.context)
    sim._lambdas.setStateVector(sim.context, before)          # back to the pre-switch state
    delta_u = u_new - u_old

    work = sim.titration.ncmcMove.run(
        Proposal(sites=[0], oldStates=[old], newStates=[new]))[0]
    work_kJ = work.value_in_unit(u.kilojoule_per_mole)

    print(f"\n[CUDA mixed] solvated HEWL: {system.getNumParticles()} atoms, "
          f"{len(sim.titrationSites)} sites, {len(sim._lambdas.names())} globals\n"
          f"  switch work = {work_kJ:.6f} kJ/mol, Delta U = {delta_u:.6f} kJ/mol "
          f"(|diff| = {abs(work_kJ - delta_u):.3e}, tol {tol})")

    assert math.isfinite(work_kJ)
    # With no propagation the work telescopes to Delta U exactly in exact arithmetic; the tolerance
    # covers mixed-precision round-off on a system of this size (tune it to your hardware).
    assert abs(work_kJ - delta_u) < tol
    # The sites that were not proposed must be untouched by the switch.
    assert sim.protonation.getStateVector()[1:] == before[1:]
    # lambda = ncmc_index/ncmc_nseg lands on the target vertex exactly, not a few ulp short.
    assert sim.context.getParameter(sim._lambdas.globalName(0, new)) == 1.0


def test_cuda_takes_one_seed_for_the_integrators_and_an_andersen_thermostat():
    """
    What :func:`protonica.integrator.compoundRandomSeed` rests on, on this platform: OpenMM creates
    no Context whose integrators and Andersen thermostat ask for different random number seeds,
    zero (a fresh seed) counting as a seed like any other. A simulation built from a seeded
    structural integrator must therefore have the seed on the propagator and on the thermostat too,
    or its Context could not be created here.
    """
    from protonica.integrator import MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX
    from protonica.moves import MoveSet
    from protonica.tests.test_cphsimulation import _as4_pieces

    def pieces():
        system, topology, site = _as4_pieces()
        system.addForce(mm.AndersenThermostat(300 * u.kelvin, 1 / u.picosecond))    # seed 0
        return system, topology, site

    # OpenMM's own rule, with a plain integrator.
    seeded = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 1 * u.femtosecond)
    seeded.setRandomNumberSeed(12345)
    with pytest.raises(mm.OpenMMException, match="two different values for the random number seed"):
        mm.Context(pieces()[0], seeded, CUDA)

    # The simulation, from a seed set on the structural integrator alone.
    system, topology, site = pieces()
    integrator = createCpHMDIntegrator()
    integrator.getIntegrator(MD_INTEGRATOR_INDEX).setRandomNumberSeed(12345)
    sim = CpHSimulation(topology, system, integrator, [site], platform=CUDA,
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    assert [sim.compoundIntegrator.getIntegrator(i).getRandomNumberSeed()
            for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)] == [12345, 12345]
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0), mm.Vec3(0.8, 0, 0)] * u.nanometer)
    sim.step(10)

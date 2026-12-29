"""
Smoke and precision tests on the CUDA platform.

The tests run only if CUDA is available, so they are skipped on machines without a GPU, such as CI.
Run them on a GPU machine before merging::

    pytest protonica/tests/test_cuda_platform.py -v -s        # -s to see the precision numbers

What they check, and why it matters
-----------------------------------
* The whole pipeline runs on CUDA with ``Precision="mixed"`` (build, solvate, minimize, run and a
  short calibration). The energies must be finite, the protonation trajectory valid, the acceptance
  rate sensible and the charging free energy finite.

* PRECISION. The NCMC work accumulates *small differences* of large PME energies (``U_new - U_old``
  for each lambda segment, and the reduced energies of the calibration BAR are differences too).
  With the default single precision of CUDA, round-off dominates these differences. This biases the
  work and therefore the acceptance and the calibrated Delta G_ref. The precision test measures the
  effect. It compares the energy difference of a small lambda step in single, mixed and double
  precision on one fixed configuration and checks that mixed agrees with double. The gap between
  single and double that it prints is the reason why production and calibration should use
  ``platformProperties={"Precision": "mixed"}`` (or double).

* PARAMETER OFFSETS. The production switch drives global parameters of the NonbondedForce
  (``Context.setParameter``) instead of rewriting the charge of each particle, so it is not
  bit-identical to a direct build. On the GPU it must still give the energy of each state, matching
  a new direct build to platform precision. Without propagation its protocol work must telescope to
  Delta U. These two tests are the offset versions of the direct-write PME check.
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

# Skip the whole module without CUDA. Every test here is also an MD run of several seconds.
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(CUDA is None, reason="CUDA platform not available"),
]


def _cys_model_compound(precision="mixed", padding=1.0, **switch_kwargs):
    """Return a small solvated ACE-CYS-NME model compound on CUDA with the given precision.

    Extra keyword arguments are passed to ``buildSolvatedModelCompound``. This is how a test chooses
    the switching protocol (``perturbationSteps``, ``propagationSteps`` or ``ncmcDriver``). It must
    be done here and not later. :class:`CpHSimulation` builds the switching program of the
    propagator to match the driver, and the program is unrolled for one ``stepsPerSegment``. A
    driver assigned later would not match it.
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

def test_cuda_titration_runs_with_finite_energy():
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

    # A valid protonation trajectory and a sensible acceptance rate. Moves were attempted, and the
    # rate is a real fraction and not nan, which noisy or NaN work would produce.
    assert all(0 <= s < site.getNumStates() for s in final)
    assert sim.getTitrationStatistics().numAttempts > 0
    assert 0.0 <= sim.getTitrationStatistics().acceptanceRate <= 1.0
    # The energy is still finite after the run, so the switching caused no NaN blow-up.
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
          f"(a short test that is not converged)")


# ---------------------------------------------------------------------------
# Precision, or why NCMC and calibration should use mixed and not single
# ---------------------------------------------------------------------------

def test_cuda_campaign_command_calibrates_and_validates(tmp_path, capsys):
    """Run the campaign command as a job would, with the GPU given by its number.

    The run is too short for meaningful values. It only checks that all parts work together."""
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
    """Check the switch in both directions at constant pressure, 10 ps long. The slope is 1 within
    an error of some tenths.

    The backbone and the side chain are held, because the free energy depends on the conformation. A
    test as short as this one could otherwise call a correct switch wrong."""
    from protonica.calibration import crooksTest
    simulation = buildSolvatedModelCompound(
        app.PDBFile(os.path.join(_ROOT, "protonica", "data", "pdbs", "ACE-CYS-NME.pdb")), CpHForceField(_XML), extraForcefieldFiles=["tip3p.xml"],
        pressure=1.0 * u.bar, engine=NCMCEngine(perturbationSteps=100), platform=CUDA)
    before, residue, after = [{atom.name: atom.index for atom in one.atoms()} for one in list(simulation.topology.residues())[:3]]
    hold = mm.CustomTorsionForce("100*(1 - cos(theta - target))")
    hold.addPerTorsionParameter("target")
    for atoms, target in (((before["C"], residue["N"], residue["CA"], residue["C"]), -75), ((residue["N"], residue["CA"], residue["C"], after["N"]), 145),
                          ((residue["N"], residue["CA"], residue["CB"], residue["SG"]), -65)):
        hold.addTorsion(*atoms, [math.radians(target)])
    simulation.system.addForce(hold)
    simulation.context.reinitialize(preserveState=True)
    simulation.step(25000)
    works = crooksTest(simulation, 0, 1, chains=8, numSamples=5, sampleInterval=1000, equilibrationSteps=10000)
    works.printReport()
    # In this conformation, the free energy is -383.6 kJ/mol. In the trans rotamer it is -377.1.
    assert works.numFailed == 0 and works.obeyed is not False and abs(works.deltaG + 383.6) < 4.0


def test_cuda_failed_switch_is_counted():
    """Check that a switch that fails is counted.

    A step of 12 fs in the switch alone makes OpenMM find a NaN coordinate in the middle of it, and
    the dynamics continues from where it was."""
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


def test_cuda_mixed_energy_difference_matches_double():
    # Build one solvated, minimized configuration. Then compute the energy difference of a small
    # lambda step (one NCMC-like perturbation) at each precision on the SAME configuration and SAME
    # system, so that only the platform precision differs.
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
    # Mixed precision, the recommended setting, must agree closely with double. The tolerance may
    # need to be tuned to the system. The printed gap between single and double is the reason to
    # avoid single precision for NCMC work and calibration.
    assert abs(d_mixed - d_double) < 1.0


@pytest.mark.parametrize("asked, precision", [
    ({}, "mixed"), ({"platform": CUDA}, "mixed"), ({"platform": CUDA, "platformProperties": {"DeviceIndex": "0"}}, "mixed"),
    *(({"platform": CUDA, "platformProperties": {"Precision": each}}, each) for each in ("single", "mixed", "double"))])
def test_cuda_simulation_computes_in_mixed_precision_unless_another_is_named(asked, precision):
    # This is why the tests above matter. A reinitialized Context is rebuilt from the properties it
    # was given, and it accepts only a checkpoint of the same precision.
    from protonica.moves import MoveSet
    from protonica.tests.test_cphsimulation import _as4_pieces
    system, topology, site = _as4_pieces()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim = CpHSimulation(topology, system, createCpHMDIntegrator(), [site], pH=4.0,
                            moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies(), **asked)
    said = [str(w.message) for w in caught if "uses single precision" in str(w.message)]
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
    # PME reciprocal updates must also be correct on CUDA. test_pme_charge_update.py checks them
    # exactly on Reference. Here the real solvated model compound is used for the deprotonation,
    # which changes the net charge. Charges updated on the production path must match a FRESH CUDA
    # context with these charges to platform precision.
    sim = _cys_model_compound(precision="mixed")
    system = sim.system
    positions = sim.context.getState(getPositions=True).getPositions()
    site = sim.titrationSites[0]

    transform = identifyTransformations(site, ["default"])[0]

    # Switch to the deprotonated state on the production path, through the globals of the site.
    sim._lambdas.setState(sim.context, 0, transform.deprotonatedState)
    updated = (sim.context.getState(getEnergy=True).getPotentialEnergy()
               .value_in_unit(u.kilojoule_per_mole))

    # A new CUDA context on the same system, set to the same state.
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
# Protonica switches protonation states through GLOBAL parameters of the NonbondedForce
# (Context.setParameter on parameter offsets) and never rewrites the charge of each particle. The
# arithmetic differs from a direct write, because the effective charge is base_ref + global*offset
# and not a stored base_state. The two are therefore NOT bit-identical. As with any change in single
# or mixed precision, neither is reproducible bit by bit across platforms. What a method that
# combines Monte Carlo and MD needs is different. At a fixed configuration the offsets must give the
# energy of each state to platform precision, and the protocol work of the switch must be a correct
# estimator. These tests check both on the GPU.
# ---------------------------------------------------------------------------

def _energy_kJ(context):
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)


def _fresh_context_energy_in_state(system, positions, site, stateIndex, platform, precision):
    """
    Return the reference energy of a protonation state, built directly without driving any offset
    global.

    A clean copy of the system is deserialized and the default of every offset global is set to
    zero. Registration had set these defaults to the state each site was in at build time, which
    need not be the reference. The charges and 1-4 parameters of the state are then written into the
    base parameters of the NonbondedForce with
    :func:`~protonica.tests._direct_writes.writeInterpolated`, and the energy is read from a new
    Context. The effective parameters are therefore exactly those of the state.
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
                      reference.exceptions, target.exceptions)     # every global is zero, so the base parameters apply
    context = mm.Context(clean, mm.VerletIntegrator(1.0 * u.femtoseconds), platform,
                         {"Precision": precision})
    context.setPositions(positions)
    return _energy_kJ(context)


@pytest.mark.parametrize("precision,tol", [("single", 1.5), ("mixed", 0.5), ("double", 1e-2)])
def test_cuda_offset_switch_matches_direct_build_per_state(precision, tol):
    # Selecting each protonation state through the offset globals must give the same PME energy as a
    # new context with the charges of that state written into the base parameters. This is checked
    # on CUDA for each precision and the same fixed configuration, against a direct reference built
    # in the test.
    sim = _cys_model_compound(precision=precision)
    positions = sim.context.getState(getPositions=True).getPositions()
    site = sim.titrationSites[0]

    worst = 0.0
    for stateIndex in range(site.getNumStates()):
        sim.protonation.setStateVector([stateIndex])              # switch through the offset globals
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
    # This is the sharpest check of the switch on the GPU. Without MD propagation the coordinates
    # are fixed, so the protocol work of the offset switch must equal Delta U = U(new) - U(old) for
    # that configuration. The test runs the real production switch (Context.setParameter at each
    # segment) and the work accumulation together, with CUDA mixed precision. The protocol is chosen
    # at construction and not by assigning another driver later. The switching program of the
    # propagator is built to match the driver and unrolled for its stepsPerSegment, so the two
    # cannot disagree on a live Context.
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
    assert abs(work_kJ - delta_u) < 1.0      # telescoping is exact in exact arithmetic, only round-off remains


# ---------------------------------------------------------------------------
# Production scale: the offset switch on solvated HEWL
#
# The other offset checks use a model compound with one site. A real protein has many titratable
# sites, each with its own global parameters (a carboxylate has four), and they are built through
# the whole pipeline of PDB, hydrogen placement, solvation and PME. This integration test at
# production scale therefore belongs with the other slow GPU tests.
# ---------------------------------------------------------------------------

_HEWL_PDB = os.path.join(_ROOT, "examples", "anniversary_hewl", "4LYT_cphmd.pdb")


@pytest.mark.skipif(not os.path.exists(_HEWL_PDB), reason="HEWL structure not available")
def test_cuda_offset_switch_on_solvated_hewl_telescopes():
    # The propagator carries out the switch and uses the final energy of each segment as the
    # starting energy of the next. The sum therefore cancels term by term and does not collect the
    # round-off of mixed precision, so the tolerance can be tight.
    tol = 1e-2
    cphFF = CpHForceField(_XML)
    cphFF.loadFile("tip3p.xml")
    pdb = app.PDBFile(_HEWL_PDB)
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller.addTitratableHydrogens(cphFF)                 # every side chain that can titrate
    sites = modeller.getTitrationSites()                   # those of the protein, which stays first in the solvated system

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
    # There are many sites and the carboxylates have several states, so there are clearly more
    # globals than sites.
    assert len(sim._lambdas.names()) > len(sim.titrationSites)

    site0 = sim.titrationSites[0]
    old = site0.currentState
    new = (old + 1) % site0.getNumStates()
    before = sim.protonation.getStateVector()
    switched = list(before)
    switched[0] = new

    # Delta U at the fixed starting coordinates, obtained by selecting each state vector.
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
    # Without propagation the work telescopes to Delta U in exact arithmetic. The tolerance covers
    # the round-off of mixed precision on a system of this size and may need tuning to the hardware.
    assert abs(work_kJ - delta_u) < tol
    # The switch must not change the sites that were not proposed.
    assert sim.protonation.getStateVector()[1:] == before[1:]
    # lambda = ncmc_index/ncmc_nseg reaches the target state exactly and not a few ulp short.
    assert sim.context.getParameter(sim._lambdas.globalName(0, new)) == 1.0


def test_cuda_refuses_unequal_integrator_and_andersen_seeds():
    """
    Check the property that :func:`protonica.integrator.compoundRandomSeed` relies on.

    On this platform OpenMM creates no Context whose integrators and Andersen thermostat ask for
    different random number seeds. Zero, which means a new seed, counts like any other value. A
    simulation built from a seeded structural integrator must therefore set the seed on the
    propagator and on the thermostat too, or its Context could not be created here.
    """
    from protonica.integrator import MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX
    from protonica.moves import MoveSet
    from protonica.tests.test_cphsimulation import _as4_pieces

    def pieces():
        system, topology, site = _as4_pieces()
        system.addForce(mm.AndersenThermostat(300 * u.kelvin, 1 / u.picosecond))    # seed 0
        return system, topology, site

    # OpenMM applies this rule to a plain integrator too.
    seeded = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 1 * u.femtosecond)
    seeded.setRandomNumberSeed(12345)
    with pytest.raises(mm.OpenMMException, match="two different values for the random number seed"):
        mm.Context(pieces()[0], seeded, CUDA)

    # The simulation, with a seed set on the structural integrator only.
    system, topology, site = pieces()
    integrator = createCpHMDIntegrator()
    integrator.getIntegrator(MD_INTEGRATOR_INDEX).setRandomNumberSeed(12345)
    sim = CpHSimulation(topology, system, integrator, [site], platform=CUDA,
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    assert [sim.compoundIntegrator.getIntegrator(i).getRandomNumberSeed()
            for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)] == [12345, 12345]
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0), mm.Vec3(0.8, 0, 0)] * u.nanometer)
    sim.step(10)

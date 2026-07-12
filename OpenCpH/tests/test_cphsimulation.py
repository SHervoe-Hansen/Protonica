import pytest
import openmm as mm
import openmm.app as app
from openmm import Platform, unit

from OpenCpH.cphsimulation import CpHSimulation
from OpenCpH.integrator import createCpHMDIntegrator, NCMC_INTEGRATOR_INDEX
from OpenCpH.titration_data import ProtonationState, TitrationSite, Atom, NonBondedParams


def _charge(nonbonded_force, index):
    charge, _, _ = nonbonded_force.getParticleParameters(index)
    return charge.value_in_unit(unit.elementary_charge)


@pytest.fixture
def dummy_system():
    # 4 particles, each registered with a real NonbondedForce so that
    # CpHSimulation can locate it and OpenMM can build a valid Context.
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(4):
        system.addParticle(1.0)
        nonbonded.addParticle(0.0, 1.0, 0.0)
    system.addForce(nonbonded)
    return system


@pytest.fixture
def dummy_titration_sites():
    # 2 atoms per site, 2 states each
    state0 = ProtonationState(
        atoms=[
            Atom(name="N", index=0, nonbonded_params=NonBondedParams(charge=-0.5, sigma=1.0, epsilon=0.0)),
            Atom(name="CA", index=1, nonbonded_params=NonBondedParams(charge=0.5, sigma=1.0, epsilon=0.0)),
        ],
        reference_energy=0.0,
        proton_count=0,
    )
    state1 = ProtonationState(
        atoms=[
            Atom(name="N", index=0, nonbonded_params=NonBondedParams(charge=0.3, sigma=1.0, epsilon=0.0)),
            Atom(name="CA", index=1, nonbonded_params=NonBondedParams(charge=-0.3, sigma=1.0, epsilon=0.0)),
        ],
        reference_energy=0.0,
        proton_count=1,
    )
    site = TitrationSite(
        residue_index=0,
        residue_name="ASP",
        protonation_states=[state0, state1],
        current_state=0,
    )
    return [site]


@pytest.fixture
def dummy_simulation(dummy_system, dummy_titration_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    return CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform)


def test_setProtonationStateVector(dummy_simulation):
    sim = dummy_simulation

    # Initial charges come straight from the raw NonbondedForce (state 0
    # has not been pushed into the context yet).
    assert _charge(sim.nonbonded_force, 0) == pytest.approx(0.0)
    assert _charge(sim.nonbonded_force, 1) == pytest.approx(0.0)

    # Switch site 0 to state index 1
    sim.protonation.setStateVector([1])

    assert _charge(sim.nonbonded_force, 0) == pytest.approx(0.3)
    assert _charge(sim.nonbonded_force, 1) == pytest.approx(-0.3)
    assert sim.protonation.getState(0) == 1


def _solute_water_topology():
    # ASP (titratable, res 0, atoms 0,1) + ALA (non-titratable, res 1, atom 2)
    # + HOH (res 2, atom 3) -> 4 atoms, matching dummy_system. Titratable (ASP) is a
    # strict subset of solute (ASP + ALA), so the two freeze modes are distinguishable.
    top = app.Topology()
    chain = top.addChain()
    asp = top.addResidue("ASP", chain)
    top.addAtom("N", app.element.nitrogen, asp)
    top.addAtom("CA", app.element.carbon, asp)
    ala = top.addResidue("ALA", chain)
    top.addAtom("CA", app.element.carbon, ala)
    hoh = top.addResidue("HOH", chain)
    top.addAtom("O", app.element.oxygen, hoh)
    return top


def test_freeze_none_raises_not_implemented(dummy_system, dummy_titration_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    with pytest.raises(NotImplementedError):
        CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform, freeze=None)


def test_freeze_solute_masks_non_water(dummy_system, dummy_titration_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform, freeze="solute")
    assert sim.frozen_atoms == {0, 1, 2}       # ASP + ALA frozen; water (3) relaxes


def test_freeze_titratable_masks_only_titratable_residue(dummy_system, dummy_titration_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform, freeze="titratable")
    assert sim.frozen_atoms == {0, 1}          # only ASP; ALA (2) and water (3) relax


def test_freeze_defaults_to_solute(dummy_system, dummy_titration_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform)
    assert sim.freeze == "solute"
    assert sim.frozen_atoms == {0, 1, 2}


def test_freeze_applies_mask_to_the_ncmc_integrator(dummy_system, dummy_titration_sites):
    # End-to-end: the resolved frozen set is actually written onto NCMC integrator index 1.
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform, freeze="solute")
    mask = integrator.getIntegrator(NCMC_INTEGRATOR_INDEX).getPerDofVariableByName("mobile")
    for i in range(dummy_system.getNumParticles()):
        want = 0.0 if i in sim.frozen_atoms else 1.0        # frozen -> (0,0,0), mobile -> (1,1,1)
        assert (mask[i].x, mask[i].y, mask[i].z) == (want, want, want)


# ---------------------------------------------------------------------------
# pH handling + construction error branches
# ---------------------------------------------------------------------------

def test_getpH_before_setpH_raises(dummy_simulation):
    with pytest.raises(AttributeError):
        dummy_simulation.getpH()


def test_setpH_getpH_roundtrip_and_RT(dummy_simulation):
    dummy_simulation.setpH(6.5)
    assert dummy_simulation.getpH() == 6.5
    rt = dummy_simulation._RT()
    assert rt.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(8.314462618e-3 * 298.15, rel=1e-3)


def test_missing_nonbonded_force_raises(dummy_titration_sites):
    system = mm.System()
    for _ in range(4):
        system.addParticle(1.0)                             # particles but NO NonbondedForce
    with pytest.raises(ValueError):
        CpHSimulation(None, system, createCpHMDIntegrator(), dummy_titration_sites,
                      Platform.getPlatformByName("Reference"))


def test_md_integrator_without_temperature_raises(dummy_system, dummy_titration_sites):
    compound = mm.CompoundIntegrator()
    compound.addIntegrator(mm.VerletIntegrator(1 * unit.femtosecond))   # index 0: NVE, no getTemperature
    compound.addIntegrator(mm.VerletIntegrator(1 * unit.femtosecond))
    with pytest.raises(RuntimeError):
        CpHSimulation(None, dummy_system, compound, dummy_titration_sites,
                      Platform.getPlatformByName("Reference"))


def test_propagation_temperature_mismatch_raises(dummy_system, dummy_titration_sites):
    compound = mm.CompoundIntegrator()
    compound.addIntegrator(
        mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond))
    compound.addIntegrator(
        mm.LangevinMiddleIntegrator(310 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond))
    with pytest.raises(ValueError):
        CpHSimulation(None, dummy_system, compound, dummy_titration_sites,
                      Platform.getPlatformByName("Reference"))


def test_rejection_velocities_forwarded_to_ncmc_move(dummy_system, dummy_titration_sites):
    sim = CpHSimulation(None, dummy_system, createCpHMDIntegrator(), dummy_titration_sites,
                        Platform.getPlatformByName("Reference"), rejection_velocities="reinitialize")
    assert sim.titration.ncmc_move.rejection_velocities == "reinitialize"
    assert sim.titration.ncmc_move.temperature is not None      # temperature threaded for the MB draw

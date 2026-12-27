import copy
import dataclasses
import gc
import math
import random
import warnings
import weakref
from io import StringIO

import numpy as np
import pytest
import openmm as mm
import openmm.app as app
from openmm import Platform, unit

from protonica.cphsimulation import CpHSimulation
from protonica.integrator import (createCpHMDIntegrator, hasFreezeMask, isOwnPropagator, ncmcOnDeviceSwitch,
                                  setFrozenAtoms, MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)
from protonica.ncmc import NCMCDriver, PropagationKernel, NCMCEngine
from protonica.titration import TitrationStatistics
from protonica.titration_data import ProtonationState, TitrationSite, Atom, NonBondedParams
from protonica.moves import MoveSet
from protonica.prescreen import InherentPKaPrescreen
from protonica.referenceenergies import ReferenceEnergies


from protonica.tests._offset_reads import effective_charge as _effective_charge
from protonica.tests._one_water import bundledEnergies
from protonica.tests._site_changes import changeAtoms, changeStates, setIndex


@pytest.fixture
def dummy_system():
    # 4 particles, each registered with a real NonbondedForce, so that CpHSimulation can find it and
    # OpenMM can build a valid Context.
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
            Atom(name="N", index=0, nonbondedParams=NonBondedParams(charge=-0.5, sigma=1.0, epsilon=0.0)),
            Atom(name="CA", index=1, nonbondedParams=NonBondedParams(charge=0.5, sigma=1.0, epsilon=0.0)),
        ],
        referenceEnergy=0.0,
        protonCount=0,
    )
    state1 = ProtonationState(
        atoms=[
            Atom(name="N", index=0, nonbondedParams=NonBondedParams(charge=0.3, sigma=1.0, epsilon=0.0)),
            Atom(name="CA", index=1, nonbondedParams=NonBondedParams(charge=-0.3, sigma=1.0, epsilon=0.0)),
        ],
        referenceEnergy=0.0,
        protonCount=1,
    )
    site = TitrationSite(
        residueIndex=0,
        residueName="ASP",
        protonationStates=[state0, state1],
        currentState=0,
    )
    return [site]


@pytest.fixture
def dummy_simulation(dummy_system, dummy_titration_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    return CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform=platform,
                         referenceEnergies=ReferenceEnergies())


def test_set_protonation_state_vector_writes_charges(dummy_simulation):
    sim = dummy_simulation
    nb, ctx = sim.nonbondedForce, sim.context

    # Construction registers the offsets and pushes the current state. Reference state 0 is the
    # base, so the context starts in state 0: (-0.5, 0.5).
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.5)
    assert _effective_charge(nb, ctx, 1) == pytest.approx(0.5)

    # Switch site 0 to state index 1
    sim.protonation.setStateVector([1])

    assert _effective_charge(nb, ctx, 0) == pytest.approx(0.3)
    assert _effective_charge(nb, ctx, 1) == pytest.approx(-0.3)
    assert sim.protonation.getState(0) == 1


def _solute_water_topology():
    # ASP (titratable, res 0, atoms 0,1) + ALA (non-titratable, res 1, atom 2) + HOH (res 2, atom 3)
    # gives 4 atoms, which matches dummy_system. The titratable residue (ASP) is a strict subset of
    # the solute (ASP + ALA), so the two freeze modes give different results.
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


def test_pair_moves_are_refused_without_frozen_atoms(dummy_system, dummy_titration_sites):
    # With freeze=None the titrating hydrogens move during the switch. The neighbor graph of the
    # MoveSet then differs between the forward and reverse moves, and so does the pairing
    # probability of a transfer. The default engine freezes nothing, so asking only for transfers is
    # an easy mistake. Construction must then fail. Otherwise the wrong ensemble would be sampled
    # without any message.
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    for engine in (None, NCMCEngine(), NCMCEngine(freeze=None)):
        with pytest.raises(ValueError, match=r"pairProbability=0\.25.*use an engine with freeze='titratable'"):
            CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform=platform,
                          engine=engine, moveSet=MoveSet(pairProbability=0.25))


def test_freeze_none_allowed_for_a_pure_single_site_titration(dummy_system,
                                                              dummy_titration_sites):
    # Without transfers no proposal depends on the geometry. Nothing is frozen, and the whole system
    # relaxes around the changing charges.
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform=platform,
                        engine=NCMCEngine(freeze=None), moveSet=MoveSet(pairProbability=0.0),
                        referenceEnergies=ReferenceEnergies())
    assert sim.engine.freeze is None
    assert not sim.frozenAtoms                            # nothing pinned


def test_freeze_none_rejects_a_transfer_proposed_at_run_time(dummy_system,
                                                             dummy_titration_sites):
    # The check at construction reads only the move set it receives. It cannot see a pairProbability
    # that is raised later, or a move set of the user that pairs sites by another rule. The
    # proposals are therefore checked in every sweep.
    from protonica.moves import Proposal

    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform=platform,
                        engine=NCMCEngine(freeze=None), moveSet=MoveSet(pairProbability=0.0),
                        referenceEnergies=ReferenceEnergies())
    sim.titration.moveSet.pairProbability = 0.25        # a case that the check at construction misses

    single = Proposal(sites=[0], oldStates=[0], newStates=[0])
    sim.titration._checkProposalsAgainstFreeze([single])   # a single-site move does not depend on the geometry
    pair = Proposal(sites=[0, 1], oldStates=[0, 0], newStates=[0, 0])
    with pytest.raises(ValueError, match="freeze=None") as refused:
        sim.titration._checkProposalsAgainstFreeze([single, pair])
    # The message names the fix for the engine of the simulation. Both engines accept
    # freeze='titratable'.
    assert "use an engine with freeze='titratable'" in str(refused.value)
    assert "NCMCEngine" not in str(refused.value)


def test_freeze_titratable_still_allows_transfers(dummy_system, dummy_titration_sites):
    # Only freeze=None must trigger the error. 'titratable' freezes the residues that host a site,
    # so the neighbor graph does not change and pairing is allowed.
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform=platform,
                  engine=NCMCEngine(freeze="titratable"), moveSet=MoveSet(pairProbability=0.25),
                  referenceEnergies=ReferenceEnergies())


def test_invalid_freeze_token_rejected_without_topology(dummy_system, dummy_titration_sites):
    # An unknown freeze value must be rejected in the same way with and without a topology. Without
    # this, a simulation with no topology would accept any value and freeze nothing.
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    with pytest.raises(ValueError):
        CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform=platform,
                      engine=NCMCEngine(freeze="protein"))


def test_buildLogHeader_metadata_topology_less(dummy_simulation):
    # The header is built from the sites. Without a topology the chain is empty and resSeq is the
    # residue index. Check the metadata and the residue entry of each site.
    header = dummy_simulation._buildLogHeader("MySystem", 0.15)
    assert header["format"] == "CpHMD_protonation_states_v1"
    assert header["system_name"] == "MySystem"
    assert header["ionic_strength_M"] == pytest.approx(0.15)
    assert header["temperature_K"] == pytest.approx(
        dummy_simulation.temperature)
    assert set(header["residues"]) == {str(s.residueIndex) for s in dummy_simulation.titrationSites}
    for site in dummy_simulation.titrationSites:
        entry = header["residues"][str(site.residueIndex)]
        assert entry["name"] == site.residueName
        assert entry["chain"] == ""                          # fallback without a topology
        assert entry["resSeq"] == site.residueIndex
        assert entry["possible_states"] == list(range(site.getNumStates()))


def test_freeze_solute_masks_non_water(dummy_system, dummy_titration_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform=platform, engine=NCMCEngine(freeze="solute"),
                        referenceEnergies=ReferenceEnergies())
    assert sim.frozenAtoms == {0, 1, 2}       # ASP and ALA are frozen, the water (3) relaxes


def test_freeze_titratable_masks_only_titratable_residue(dummy_system, dummy_titration_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform=platform, engine=NCMCEngine(freeze="titratable"),
                        referenceEnergies=ReferenceEnergies())
    assert sim.frozenAtoms == {0, 1}          # only ASP is frozen, ALA (2) and water (3) relax


@pytest.mark.parametrize("engine, held", [({}, set()), ({"engine": NCMCEngine(freeze="solute")}, {0, 1, 2})])
def test_nothing_is_held_fixed_by_default(dummy_system, dummy_titration_sites, engine, held):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform=platform, referenceEnergies=ReferenceEnergies(), **engine)
    assert sim.engine.freeze == ("solute" if held else None)
    assert set(sim.frozenAtoms or ()) == held


def test_freeze_applies_mask_to_the_ncmc_integrator(dummy_system, dummy_titration_sites):
    # End to end: the frozen set must be written to the NCMC integrator at index 1. It is read from
    # the simulation and not from the integrator that was passed in. The switch runs with the
    # propagator that CpHSimulation rebuilds for the protocol.
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform=platform, engine=NCMCEngine(freeze="solute"),
                        referenceEnergies=ReferenceEnergies())
    mask = sim.compoundIntegrator.getIntegrator(
        NCMC_INTEGRATOR_INDEX).getPerDofVariableByName("mobile")
    for i in range(dummy_system.getNumParticles()):
        want = 0.0 if i in sim.frozenAtoms else 1.0        # (0,0,0) if frozen, (1,1,1) if mobile
        assert (mask[i].x, mask[i].y, mask[i].z) == (want, want, want)


# ---------------------------------------------------------------------------
# Handling of the pH and errors at construction
# ---------------------------------------------------------------------------

def test_reading_unset_ph_raises(dummy_simulation):
    with pytest.raises(AttributeError):
        dummy_simulation.pH


def test_ph_is_a_keyword_and_a_property(dummy_system, dummy_titration_sites):
    simulation = CpHSimulation(None, dummy_system, createCpHMDIntegrator(), dummy_titration_sites,
                               platform=Platform.getPlatformByName("Reference"), pH=4,
                               referenceEnergies=ReferenceEnergies())
    assert simulation.pH == 4.0 and isinstance(simulation.pH, float)
    simulation.pH = 6.5
    assert simulation.pH == 6.5
    simulation.pH = None                                   # unset again, so a run has no pH to use
    with pytest.raises(AttributeError, match="pH has not been set"):
        simulation.titrate()
    assert not hasattr(simulation, "setpH") and not hasattr(simulation, "getpH")


def test_ph_round_trip_and_rt(dummy_simulation):
    dummy_simulation.pH = 6.5
    assert dummy_simulation.pH == 6.5
    rt = dummy_simulation._RT()
    assert rt.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(8.314462618e-3 * 298.15, rel=1e-3)


def test_missing_nonbonded_force_raises(dummy_titration_sites):
    system = mm.System()
    for _ in range(4):
        system.addParticle(1.0)                             # particles but NO NonbondedForce
    with pytest.raises(ValueError, match="The system has no NonbondedForce"):
        CpHSimulation(None, system, createCpHMDIntegrator(), dummy_titration_sites,
                      platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())


def test_md_integrator_without_temperature_raises(dummy_system, dummy_titration_sites):
    compound = mm.CompoundIntegrator()
    compound.addIntegrator(mm.VerletIntegrator(1 * unit.femtosecond))   # index 0: NVE, no getTemperature
    compound.addIntegrator(mm.VerletIntegrator(1 * unit.femtosecond))
    untouched = mm.XmlSerializer.serialize(dummy_system)
    with pytest.raises(RuntimeError, match=r"must expose getTemperature\(\)"):
        CpHSimulation(None, dummy_system, compound, dummy_titration_sites,
                      platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    assert mm.XmlSerializer.serialize(dummy_system) == untouched


def test_propagation_temperature_mismatch_raises(dummy_system, dummy_titration_sites):
    compound = mm.CompoundIntegrator()
    compound.addIntegrator(
        mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond))
    compound.addIntegrator(
        mm.LangevinMiddleIntegrator(310 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond))
    untouched = mm.XmlSerializer.serialize(dummy_system)
    with pytest.raises(ValueError, match="temperature for the propagation integrator does not match"):
        CpHSimulation(None, dummy_system, compound, dummy_titration_sites,
                      platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    assert mm.XmlSerializer.serialize(dummy_system) == untouched


def test_rejection_velocities_forwarded_to_ncmc_move(dummy_system, dummy_titration_sites):
    sim = CpHSimulation(None, dummy_system, createCpHMDIntegrator(), dummy_titration_sites,
                        platform=Platform.getPlatformByName("Reference"),
                        engine=NCMCEngine(rejectionVelocities="reinitialize"), referenceEnergies=ReferenceEnergies())
    assert sim.titration.ncmcMove.rejectionVelocities == "reinitialize"
    assert sim.titration.ncmcMove.temperature is not None      # temperature threaded for the MB draw


# ---------------------------------------------------------------------------
# A running simulation with dynamics and titration sweeps (the verbs are tested in test_verbs.py)
# ---------------------------------------------------------------------------

def _live_as4_sim(pH=7.0, seed=None):
    """Return a small CpH simulation that can run.

    It has one AS4 site with 2 states, one water and a real topology, on the Reference platform.
    This is enough to run MD steps and titration sweeps."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(3):                                      # OD1, HD11, water O
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)

    top = app.Topology()
    chain = top.addChain(id="A")
    res = top.addResidue("AS4", chain, id="1")
    top.addAtom("OD1", app.element.oxygen, res)
    top.addAtom("HD11", app.element.hydrogen, res)
    hoh = top.addResidue("HOH", chain, id="2")
    top.addAtom("O", app.element.oxygen, hoh)

    site = TitrationSite(
        residueIndex=0, residueName="AS4", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.8, 0.3, 0.5)),
                                    Atom("HD11", 1, NonBondedParams(0.0, 0.3, 0.5))], protonCount=0),
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.5, 0.3, 0.5)),
                                    Atom("HD11", 1, NonBondedParams(0.4, 0.3, 0.5))], protonCount=1),
        ],
    )
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site],
                        platform=Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0), seed=seed,
                        referenceEnergies=bundledEnergies())
    sim.pH = pH
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0), mm.Vec3(0.4, 0, 0)] * unit.nanometer)
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, 7)
    return sim


# ---------------------------------------------------------------------------
# CpHSimulation builds the on-device switching propagator
#
# The program unrolls the propagation and gives every switching global its own step. It can
# therefore only be written once the sites and the protocol are known. Neither can change after the
# Context exists. For this reason CpHSimulation rebuilds the propagator it receives, before it
# creates the Context. The caller never has to ask for the on-device switch or keep an integrator
# consistent with a driver.
# ---------------------------------------------------------------------------

def _as4_pieces():
    """Return the system, topology and site of ``_live_as4_sim``, before the simulation is built."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(3):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)
    top = app.Topology()
    chain = top.addChain(id="A")
    res = top.addResidue("AS4", chain, id="1")
    top.addAtom("OD1", app.element.oxygen, res)
    top.addAtom("HD11", app.element.hydrogen, res)
    hoh = top.addResidue("HOH", chain, id="2")
    top.addAtom("O", app.element.oxygen, hoh)
    site = TitrationSite(
        residueIndex=0, residueName="AS4", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.8, 0.3, 0.5)),
                                    Atom("HD11", 1, NonBondedParams(0.0, 0.3, 0.5))],
                             protonCount=0),
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.5, 0.3, 0.5)),
                                    Atom("HD11", 1, NonBondedParams(0.4, 0.3, 0.5))],
                             protonCount=1),
        ],
    )
    return system, top, site


@pytest.mark.parametrize("freeze, joined, refused", [
    ("titratable", (0, 2), True), ("titratable", (2, 0), True),      # an atom of the site's residue and one that moves
    ("titratable", (0, 1), False), (None, (0, 2), False), ("solute", (0, 1), False)])
def test_a_constraint_between_an_atom_that_is_held_and_one_that_moves_is_refused(freeze, joined, refused):
    # Such a constraint would move the frozen atom, by an amount that depends on the direction of
    # the switch. The switch would then not be reversible. AllBonds joins a residue to its neighbors
    # in this way.
    system, top, site = _as4_pieces()
    system.addConstraint(*joined, 0.1)
    before = mm.XmlSerializer.serialize(system)

    def build():
        return CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                             engine=NCMCEngine(freeze=freeze), moveSet=MoveSet(pairProbability=0.0),
                             referenceEnergies=ReferenceEnergies())

    if refused:
        with pytest.raises(ValueError, match="OD1 of AS4 1 and O of HOH 2.*constraints=HBonds.*freeze='solute'"):
            build()
        assert mm.XmlSerializer.serialize(system) == before
    else:
        build()


def _forceOfCharges(kind, charges):
    """Return a second force, besides the NonbondedForce, that contains ``charges``.

    It acts on the particles of ``dummy_system``."""
    if kind == "wells":                                   # a second Lennard-Jones part, without charges
        force = mm.NonbondedForce()
        add = lambda q: force.addParticle(0.0, 1.0, abs(q))
    elif kind == "NonbondedForce":
        force = mm.NonbondedForce()
        add = lambda q: force.addParticle(q, 1.0, 0.0)
    elif kind == "GBSAOBCForce":
        force = mm.GBSAOBCForce()
        add = lambda q: force.addParticle(q, 0.15, 0.8)
    else:
        force = mm.CustomGBForce() if kind == "CustomGBForce" else mm.CustomNonbondedForce("charge1*charge2/r")
        force.addPerParticleParameter("radius")           # a parameter that no state changes
        force.addPerParticleParameter("charge" if kind == "CustomNonbondedForce" else "q")
        add = lambda q: force.addParticle([0.15, q])
    for charge in charges:
        add(charge)
    return force


@pytest.mark.parametrize("kind, advice", [
    ("GBSAOBCForce", "Implicit solvent is not supported"), ("CustomGBForce", "Implicit solvent is not supported"),
    ("NonbondedForce", "into one NonbondedForce"), ("CustomNonbondedForce", "into one NonbondedForce"),
    ("wells", "into one NonbondedForce")])
def test_a_second_force_that_holds_the_charges_of_a_site_is_refused(dummy_system, dummy_titration_sites, kind, advice):
    # The simulation switches only the NonbondedForce. Another force with charges would keep the
    # states that the System was built with, and no error would show it.
    def build(system):
        return CpHSimulation(None, system, createCpHMDIntegrator(), dummy_titration_sites,
                             platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())

    system = copy.deepcopy(dummy_system)
    system.addForce(_forceOfCharges(kind, [0.0, -0.4, 0.0, 0.0]))       # atom 1 belongs to the site
    before = mm.XmlSerializer.serialize(system)
    with pytest.raises(NotImplementedError, match=f"a {'NonbondedForce' if kind == 'wells' else kind} that contains.*{advice}"):
        build(system)
    assert mm.XmlSerializer.serialize(system) == before
    dummy_system.addForce(_forceOfCharges(kind, [0.0, 0.0, 0.3, -0.3]))  # and these atoms do not
    build(dummy_system)


def test_stock_integrator_gets_on_device_switch():
    # The default path: createCpHMDIntegrator receives no arguments, and the switch still runs on
    # the device. It is unrolled for the propagation length of this simulation and can set its
    # globals.
    system, top, site = _as4_pieces()
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site],
                        platform=Platform.getPlatformByName("Reference"),
                        engine=NCMCEngine(propagationSteps=4), moveSet=MoveSet(pairProbability=0.0),
                        referenceEnergies=ReferenceEnergies())
    switch = ncmcOnDeviceSwitch(sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX))
    assert switch is not None
    assert switch.stepsPerSegment == 4
    assert switch.segmentOrder == "symmetric"             # the default: a time-symmetric segment
    assert set(sim._lambdas.names()) <= switch.driveable


def test_symmetric_order_refuses_odd_propagation_count():
    # Half of the steps come before the perturbation and half after it, so the count must be even.
    # The ``shortcut`` argument is checked when the driver is built, before a Context exists.
    system, top, site = _as4_pieces()
    with pytest.raises(ValueError, match="odd"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site],
                      platform=Platform.getPlatformByName("Reference"),
                      engine=NCMCEngine(propagationSteps=5), moveSet=MoveSet(pairProbability=0.0))


def test_rebuild_keeps_integrator_settings():
    # The rebuilt compound takes its configuration from the integrator that was passed in, so every
    # setting of the user is kept.
    system, top, site = _as4_pieces()
    integrator = createCpHMDIntegrator(langevinTemperature=310.0 * unit.kelvin,
                                       langevinFrictionCoefficient=5.0 / unit.picosecond,
                                       langevinStepSize=1.5 * unit.femtosecond,
                                       langevinConstraintTolerance=1e-7,
                                       vvStepSize=0.5 * unit.femtosecond,
                                       vvConstraintTolerance=1e-8)
    sim = CpHSimulation(top, system, integrator, [site],
                        platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    md = sim.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX)
    ncmc = sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
    assert md.getTemperature() == 310.0 * unit.kelvin
    assert md.getFriction() == 5.0 / unit.picosecond
    assert md.getStepSize() == 1.5 * unit.femtosecond
    assert md.getConstraintTolerance() == 1e-7
    assert ncmc.getStepSize() == 0.5 * unit.femtosecond
    assert ncmc.getConstraintTolerance() == 1e-8
    assert sim.temperature == 310.0


_LINE = [mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0), mm.Vec3(0.8, 0, 0)] * unit.nanometer


def test_stock_langevin_integrator_is_accepted():
    # The integrator is created as in any OpenMM script. The simulation puts it into a compound
    # together with the propagator of the switches, and the propagator takes over all of its
    # settings.
    system, top, site = _as4_pieces()
    stock = mm.LangevinMiddleIntegrator(310.0 * unit.kelvin, 5.0 / unit.picosecond, 1.5 * unit.femtosecond)
    stock.setConstraintTolerance(1e-7)
    stock.setRandomNumberSeed(12345)
    stock.setIntegrationForceGroups({0, 3})
    sim = CpHSimulation(top, system, stock, [site], platform=Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0),
                        engine=NCMCEngine(perturbationSteps=2, propagationSteps=2), pH=7.0,
                        referenceEnergies=ReferenceEnergies())
    assert sim.integrator is stock and isinstance(sim.compoundIntegrator, mm.CompoundIntegrator)
    md, ncmc = (sim.compoundIntegrator.getIntegrator(i) for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX))
    assert md.getTemperature() == 310.0 * unit.kelvin and md.getFriction() == 5.0 / unit.picosecond
    assert md.getStepSize() == ncmc.getStepSize() == 1.5 * unit.femtosecond
    assert md.getConstraintTolerance() == ncmc.getConstraintTolerance() == 1e-7
    assert md.getRandomNumberSeed() == ncmc.getRandomNumberSeed() == 12345
    assert md.getIntegrationForceGroups() == ncmc.getIntegrationForceGroups() == 0b1001
    assert sim.temperature == 310.0
    assert ncmcOnDeviceSwitch(ncmc) is not None              # the switch runs on the device
    sim.setReferenceEnergy("AS4", 0.0)
    sim.context.setPositions(_LINE)
    sim.context.setVelocitiesToTemperature(310.0 * unit.kelvin, 3)
    sim.titrationInterval = 2
    sim.run(4)                                               # and it runs
    assert sim.currentStep == 4


def test_stock_integrator_matches_factory_compound():
    def trajectory(make):
        system, top, site = _as4_pieces()
        sim = CpHSimulation(top, system, make(), [site], platform=Platform.getPlatformByName("Reference"),
                            moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
        sim.context.setPositions(_LINE)
        sim.context.setVelocitiesToTemperature(300 * unit.kelvin, 7)
        sim.step(50)
        return sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
            unit.nanometer)

    def stock():
        integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond)
        integrator.setRandomNumberSeed(99)
        return integrator

    def factory():
        compound = createCpHMDIntegrator(langevinTemperature=300 * unit.kelvin,
                                         langevinFrictionCoefficient=1 / unit.picosecond,
                                         langevinStepSize=2 * unit.femtosecond)
        compound.getIntegrator(MD_INTEGRATOR_INDEX).setRandomNumberSeed(99)
        return compound

    assert np.array_equal(trajectory(stock), trajectory(factory))


def test_switch_step_size_matches_integrator_or_factory():
    # The two routes agree at 2 fs, which is the default of the factory for both step sizes. At
    # other step sizes they agree only if vvStepSize is passed. A stock integrator has one step size
    # for both the dynamics and the switches.
    def steps(integrator):
        system, top, site = _as4_pieces()
        sim = CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName("Reference"),
                            moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
        assert (sim.integrator is sim.compoundIntegrator) == isinstance(integrator, mm.CompoundIntegrator)
        sim.pH = 7.0
        sim.run(0)                                           # (run() reads the integrators again)
        return tuple(sim.compoundIntegrator.getIntegrator(i).getStepSize().value_in_unit(unit.femtosecond)
                     for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX))

    four = 4 * unit.femtosecond
    assert steps(mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, four)) == (4.0, 4.0)
    assert steps(createCpHMDIntegrator(langevinStepSize=four)) == (4.0, 2.0)
    assert steps(createCpHMDIntegrator(langevinStepSize=four, vvStepSize=four)) == (4.0, 4.0)


def test_stock_integrator_works_by_keyword_and_with_hybrid():
    from protonica.hybrid import HybridGBEngine
    from protonica.tests.test_hybrid import _vacuum_compound
    system, topology, positions, sites = _vacuum_compound("AS4")
    table = ReferenceEnergies({"AS4": 0.0})
    sim = CpHSimulation(topology, system, titrationSites=sites,
                        integrator=mm.LangevinMiddleIntegrator(310 * unit.kelvin, 7.5 / unit.picosecond,
                                                               1 * unit.femtosecond),
                        platform=Platform.getPlatformByName("Reference"),
                        engine=HybridGBEngine(relaxationSteps=2), referenceEnergies=table, pH=4.0, seed=5)
    md, relaxation = (sim.compoundIntegrator.getIntegrator(i) for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX))
    assert md.getTemperature() == 310 * unit.kelvin and md.getFriction() == 7.5 / unit.picosecond
    assert md.getStepSize() == relaxation.getStepSize() == 1 * unit.femtosecond
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(sim.temperature, 3)
    sim.titrationInterval = 2
    sim.run(6)
    assert sim.currentStep == 6 and sim.titration.numAttempts > 0


def _on_a_stock_integrator(kelvin=300.0, integrator=None, platform="Reference", **settings):
    """Return a simulation of the AS4 pieces on a stock integrator, ready to run."""
    system, top, site = _as4_pieces()
    if integrator is None:
        integrator = mm.LangevinMiddleIntegrator(kelvin * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond)
    settings = {"moveSet": MoveSet(pairProbability=0.0), "pH": 7.0, "titrationInterval": 2, "seed": 1,
                "referenceEnergies": ReferenceEnergies({"AS4": 0.0}),
                "engine": NCMCEngine(perturbationSteps=2, propagationSteps=2, rejectionVelocities="reinitialize"),
                **settings}
    sim = CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName(platform), **settings)
    sim.context.setPositions(_LINE)
    return sim


@pytest.mark.parametrize("verb", ["titrate", "run", "runForClockTime"])
def test_integrator_settings_changed_by_script_are_used(verb):
    # As in OpenMM, a script may change the temperature or the step size between two calls or from a
    # reporter.
    sim = _on_a_stock_integrator(kelvin=50.0)
    integrator, compound = sim.integrator, sim.compoundIntegrator
    propagator = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    seen, sweep = [], sim.titration.runNCMCStage

    def looking():
        seen.append((propagator.getStepSize(), propagator.getConstraintTolerance(),
                     sim.titration.ncmcMove.temperature, sim._RT() / unit.MOLAR_GAS_CONSTANT_R))
        return sweep()

    def change(kelvin, femtoseconds, tolerance):
        integrator.setTemperature(kelvin * unit.kelvin)
        integrator.setStepSize(femtoseconds * unit.femtosecond)
        integrator.setConstraintTolerance(tolerance)
        return (femtoseconds * unit.femtosecond, tolerance, kelvin * unit.kelvin, kelvin * unit.kelvin)

    class Heater:                                            # (at every step, by a reporter)
        kelvin = 310.0

        def describeNextReport(self, simulation):
            return {"steps": 1, "periodic": None, "include": []}

        def report(self, simulation, state):
            self.kelvin += 10.0
            self.set = change(self.kelvin, 0.5 + self.kelvin / 1000, 1e-6)

    sim.titration.runNCMCStage = looking
    expected = [change(310.0, 1.0, 1e-7)]
    if verb == "titrate":
        sim.titrate()
    else:
        heater = Heater()
        sim.reporters.append(heater)
        sim.titrationInterval = 1
        if verb == "run":
            sim.run(1)
        else:
            sim.runForClockTime(1e-9)                        # the limit is in hours, so only one block runs
        expected = [heater.set]
        assert heater.kelvin == 320.0
    assert [tuple(found) for found in seen] == expected
    # The dynamics run with this integrator, and the log and the seeds read the temperature from it.
    kelvin = expected[-1][-1].value_in_unit(unit.kelvin)
    assert compound.getIntegrator(MD_INTEGRATOR_INDEX).getTemperature() == kelvin * unit.kelvin
    assert sim.temperature == kelvin and type(sim.temperature) is float
    assert sim._buildLogHeader("s", 0.0)["temperature_K"] == kelvin
    before = sim.currentStep
    integrator.step(3)
    assert sim.currentStep == before + 3
    with pytest.raises(AttributeError, match=r"Change it with integrator\.setTemperature\(temperature\)"):
        sim.temperature = 300 * unit.kelvin


def test_hybrid_relaxation_follows_thermostat():
    from protonica.hybrid import HybridGBEngine
    from protonica.integrator import NCMC_FRICTION_VARIABLE
    from protonica.tests.test_hybrid import _vacuum_compound

    def build(salt, **known):
        system, topology, positions, sites = _vacuum_compound("CYS")
        sim = CpHSimulation(topology, system, mm.LangevinMiddleIntegrator(
            300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond), sites,
            platform=Platform.getPlatformByName("Reference"), pH=8.0, seed=5,
            engine=HybridGBEngine(relaxationSteps=2, saltConcentration=salt),
            referenceEnergies=ReferenceEnergies({"CYS": 0.0}, **known))
        sim.context.setPositions(positions)
        return sim, sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)

    def thermostat(propagator):
        return [propagator.getGlobalVariableByName(name) for name in (NCMC_FRICTION_VARIABLE, "kT")]

    def kT(kelvin):
        return (unit.MOLAR_GAS_CONSTANT_R * kelvin * unit.kelvin).value_in_unit(unit.kilojoule_per_mole)

    sim, propagator = build(salt=0.1)
    assert thermostat(propagator) == [1.0, kT(300.0)]
    sim.integrator.setFriction(7 / unit.picosecond)
    sim.integrator.setTemperature(302 * unit.kelvin)         # close enough to count as the same temperature
    sim.titrate()
    assert thermostat(propagator) == [7.0, kT(302.0)]
    # The salt screening in the GB model is set for the temperature at which the model was built.
    sim.integrator.setTemperature(302.1 * unit.kelvin)
    with pytest.raises(RuntimeError, match=r"The integrator is at 302\.1 K, but the salt screening in the Generalized Born model of the hybrid "
                                           r"engine was calculated for 300 K"):
        sim.titrate()
    sim, propagator = build(salt=0.1, temperature=290 * unit.kelvin)       # the temperature of the table does not matter here
    with pytest.warns(UserWarning, match="The reference energies of this simulation were"):
        sim.titrate()
    sim, propagator = build(salt=0.0)                        # without salt nothing is written into the GB model
    sim.integrator.setTemperature(350 * unit.kelvin)
    sim.titrate()
    assert thermostat(propagator) == [1.0, kT(350.0)]


def test_changed_force_groups_are_refused_when_the_simulation_titrates():
    # The switch program integrates and measures its work in the force groups it was built for.
    sim = _on_a_stock_integrator()
    sim.integrator.setIntegrationForceGroups({0})
    sim.step(2)                                              # the dynamics use the new groups
    changed = pytest.raises(RuntimeError, match="The force groups of the integrator were changed after")
    with changed:
        sim.titrate()
    sim.compoundIntegrator.setIntegrationForceGroups(1)      # set on both integrators
    with changed:
        sim.titrate()
    sim.integrator.setIntegrationForceGroups(-1)             # all groups again, but the switches still have the old ones
    with changed:
        sim.titrate()
    sim.compoundIntegrator.setIntegrationForceGroups(-1)
    for _ in range(8):
        sim.titrate()
    assert sim.titration.numAttempts > 0                     # this also holds after moves were made
    sim.integrator.setIntegrationForceGroups({0})
    with changed:
        sim.titrate()


def test_integrator_is_refused_by_second_simulation():
    import copy
    import gc
    refused = r"The integrator belongs to another simulation, which may no longer exist or may not have been completed"
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)

    def refuses(integrator):
        with pytest.raises(ValueError, match=f"{refused}\\. .* Create a new {type(integrator).__name__} for this one"):
            CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName("Reference"),
                          referenceEnergies=ReferenceEnergies())
        assert mm.XmlSerializer.serialize(system) == untouched

    first = _on_a_stock_integrator()
    integrator = first.integrator
    refuses(integrator)
    copied = copy.deepcopy(integrator)                       # a copy is a separate integrator
    del first
    gc.collect()
    refuses(integrator)                                      # also after the simulation is gone
    assert _on_a_stock_integrator(integrator=copied).integrator is copied
    # Also refused are the integrator of a plain Simulation, one from a compound, and one whose
    # simulation could not be created.
    plain = app.Simulation(top, system, mm.LangevinMiddleIntegrator(300, 1, 0.002), Platform.getPlatformByName("Reference"))
    refuses(plain.integrator)
    compound = mm.CompoundIntegrator()
    compound.addIntegrator(mm.LangevinMiddleIntegrator(300, 1, 0.002))
    refuses(compound.getIntegrator(0))
    # A compound that the user assembled is used directly. If this package made the compound, a new
    # one is made.
    others = _on_a_stock_integrator(integrator=_compound_of(_langevin(), _masked_leapfrog()))
    refuses(others.compoundIntegrator)
    second = _on_a_stock_integrator(integrator=createCpHMDIntegrator())
    assert _on_a_stock_integrator(integrator=second.compoundIntegrator).compoundIntegrator is not second.compoundIntegrator
    failed = mm.LangevinMiddleIntegrator(300, 1, 0.002)
    broken, itsTop, itsSite = _as4_pieces()
    broken.addForce(mm.CustomExternalForce("no_such_parameter*x"))
    broken.getForce(1).addParticle(0, [])
    with pytest.raises(mm.OpenMMException, match="no_such_parameter"):
        CpHSimulation(itsTop, broken, failed, [itsSite], platform=Platform.getPlatformByName("Reference"),
                      referenceEnergies=ReferenceEnergies())
    refuses(failed)
    # A refusal before a Context of the System exists leaves the integrator unchanged. This includes
    # a wrong platform property.
    integrator = mm.LangevinMiddleIntegrator(300, 1, 0.002)
    with pytest.raises(mm.OpenMMException, match="(?i)property"):
        _on_a_stock_integrator(integrator=integrator, platformProperties={"NoSuchProperty": "1"})
    assert _on_a_stock_integrator(integrator=integrator).integrator is integrator
    # The integrator of a deleted plain Simulation looks free until OpenMM creates the Context.
    # OpenMM recognizes the old Context by its address in memory and takes a new Context at the same
    # address for it. The test therefore creates another Context at that address.
    used, place = plain.integrator, int(plain.context.this)
    del plain
    gc.collect()
    particle, contexts = mm.System(), []
    particle.addParticle(1.0)
    while place not in [int(context.this) for context in contexts] and len(contexts) < 100:
        contexts.append(mm.Context(particle, mm.VerletIntegrator(0.001), Platform.getPlatformByName("Reference")))
    with pytest.raises(ValueError, match="The integrator belongs to a simulation that no longer exists,.*the integrator and the System"):
        _on_a_stock_integrator(integrator=used)


def test_script_integrator_outlives_simulation():
    # OpenMM transfers ownership of an integrator to the compound it is added to, and deletes both
    # together.
    import gc
    import weakref
    integrator = mm.LangevinMiddleIntegrator(310 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond)
    sim = _on_a_stock_integrator(integrator=integrator)
    sim.run(2)
    compound = weakref.ref(sim.compoundIntegrator)
    del sim
    gc.collect()
    assert compound() is not None                            # the integrator keeps the compound alive
    assert integrator.getTemperature() == 310 * unit.kelvin
    integrator.setTemperature(320 * unit.kelvin)
    with pytest.raises(mm.OpenMMException, match="not bound to a context"):
        integrator.step(1)
    del integrator
    gc.collect()
    assert compound() is None                                # deleted together with the integrator


def test_script_integrator_survives_reload_and_atexit():
    # The script runs in a separate process that overwrites freed memory (MALLOC_PERTURB_, with
    # glibc). A deleted integrator then returns meaningless values instead of its old numbers.
    import os
    import pathlib
    import subprocess
    import sys
    script = '''
import atexit
import gc

def tell():
    gc.collect()
    print(integrator.getTemperature(), "|", integrator.getFriction(), "|", integrator.getStepSize())

atexit.register(tell)                # the first to be registered is the last to run

import importlib
import openmm as mm
from openmm import unit
import protonica.integrator
from protonica.tests.test_cphsimulation import _on_a_stock_integrator

integrator = mm.LangevinMiddleIntegrator(310 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond)
_on_a_stock_integrator(integrator=integrator).run(2)
importlib.reload(protonica.integrator)
tell()
'''
    done = subprocess.run([sys.executable, "-B", "-c", script], cwd=pathlib.Path(__file__).parents[2],
                          capture_output=True, text=True, env={**os.environ, "MALLOC_PERTURB_": "170"})
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["310.0 K | 1.0 /ps | 0.002 ps"] * 2


def test_copied_integrator_does_not_keep_derived_seed():
    # A derived seed must be distinguished from one that the script set. Otherwise two runs with the
    # same dynamics seed would add the same noise.
    import copy
    import pickle

    def seeds(sim):
        return [sim.compoundIntegrator.getIntegrator(i).getRandomNumberSeed()
                for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)]

    first = _on_a_stock_integrator(seed=1)
    assert first.integrator.getRandomNumberSeed() < -2**30
    for copied in (copy.deepcopy(first.integrator), pickle.loads(pickle.dumps(first.integrator))):
        assert copied.getRandomNumberSeed() == first.integrator.getRandomNumberSeed()
        second = _on_a_stock_integrator(integrator=copied, seed=2)
        assert seeds(second) == seeds(_on_a_stock_integrator(seed=2)) and seeds(second) != seeds(first)
    # A seed that the script set may be repeated, whatever its sign.
    for seed in (5, -5, -2**30):
        integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond)
        integrator.setRandomNumberSeed(seed)
        assert seeds(_on_a_stock_integrator(integrator=copy.deepcopy(integrator))) == [seed, seed]
    # The same holds for a thermostat and a barostat that were part of a run, and for those on which
    # a script set a seed.
    from protonica.integrator import compoundRandomSeed, seedBarostats
    derived = first.integrator.getRandomNumberSeed()
    for seed, ofTheThermostat, ofTheBarostat in ((derived, 0, 11), (-2**30 - 1, 0, 11), (-7, -7, -7), (7, 7, 7), (0, 0, 11)):
        system = mm.System()
        barostat, thermostat = mm.MonteCarloBarostat(1, 300), mm.AndersenThermostat(300, 1)
        for force in (barostat, thermostat):
            force.setRandomNumberSeed(seed)
            system.addForce(force)
        assert compoundRandomSeed(createCpHMDIntegrator(), system) == ofTheThermostat
        seedBarostats(system, 11)
        assert barostat.getRandomNumberSeed() == ofTheBarostat


def test_titration_sites_are_refused_by_second_simulation():
    import copy
    import gc
    from protonica.cphsimulation import _TAKEN

    def build(sites, **settings):
        system, top, _site = _as4_pieces()
        untouched = mm.XmlSerializer.serialize(system)
        try:
            return CpHSimulation(top, system, createCpHMDIntegrator(), sites, moveSet=MoveSet(pairProbability=0.0),
                                 platform=Platform.getPlatformByName("Reference"),
                                 referenceEnergies=ReferenceEnergies(), **settings)
        except ValueError:
            assert mm.XmlSerializer.serialize(system) == untouched
            raise

    gc.collect()
    there = len(_TAKEN)
    _system, _top, site = _as4_pieces()
    refused = (r"The titration site AS4 \(residue index 0\) belongs to another simulation, whose moves change its state\. Every simulation needs "
               r"its own sites\. modeller\.getTitrationSites\(\) returns new sites")
    with pytest.raises(Exception, match="(?i)property"):     # a simulation that could not be created does not claim a site
        build([site], platformProperties={"NoSuchProperty": "1"})
    first = build([site])
    with pytest.raises(ValueError, match=refused):
        build([site])
    # A copy is a separate site, also a shallow copy. Its states are the same objects, and no
    # simulation changes them.
    states, twin = list(site.protonationStates), copy.copy(site)
    second = build([twin])
    second.setProtonationState(twin, 1)
    assert site.currentState == 0 and all(a is b for a, b in zip(site.protonationStates, states))
    build(copy.deepcopy([site]))
    del first, second, twin
    gc.collect()
    with pytest.raises(ValueError, match=refused):           # because the earlier simulation left the states changed
        build([site])
    del site
    gc.collect()
    assert len(_TAKEN) == there                              # no reference is kept for deleted sites


def test_simulation_without_titration_sites_warns():
    topology, system, _sites = _by_hand()
    with pytest.warns(UserWarning, match="has no titration sites, so its sweeps do nothing") as warned:
        sim = _made(topology, system, [], pH=7.0, titrationInterval=1)
    assert len(warned) == 1 and warned[0].filename == __file__
    sim.context.setPositions([mm.Vec3(0.3 * i, 0, 0) for i in range(system.getNumParticles())])
    sim.run(2)
    assert sim.getProtonationStates() == [] and sim.currentStep == 2


def test_stock_integrator_simulation_saves_and_loads(tmp_path):
    def build():
        system, top, site = _as4_pieces()
        sim = CpHSimulation(top, system, mm.LangevinMiddleIntegrator(
            300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond), [site],
            platform=Platform.getPlatformByName("Reference"), moveSet=MoveSet(pairProbability=0.0), pH=7.0,
            referenceEnergies=ReferenceEnergies())
        sim.context.setPositions(_LINE)
        return sim

    first = build()
    first.protonation.setStateVector([1])
    first.context.setVelocitiesToTemperature(300 * unit.kelvin, 3)
    first.step(5)
    first.saveState(str(tmp_path / "state.xml"))
    first.saveCheckpoint(str(tmp_path / "state.chk"))
    expected = first.context.getState(getPositions=True).getPositions(asNumpy=True)
    for load, name in (("loadState", "state.xml"), ("loadCheckpoint", "state.chk")):
        other = build()
        assert other.protonation.getStateVector() == [0]
        getattr(other, load)(str(tmp_path / name))
        assert other.protonation.getStateVector() == [1] and other.currentStep == 5
        assert np.array_equal(other.context.getState(getPositions=True).getPositions(asNumpy=True), expected)


@pytest.mark.parametrize("pH", ["seven", [2, 3, 4], 7 * unit.kelvin, "7", b"7", True, 10**400,
                                float("nan"), float("inf"), "nan", np.True_, bytearray(b"7")])
def test_invalid_ph_is_refused_and_system_unchanged(pH):
    # float() alone would accept "7" and True. It would also accept a pH that is not a number (NaN),
    # and a run then accepts no move without any message.
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises((TypeError, ValueError), match="pH must be a.*number"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                      moveSet=MoveSet(pairProbability=0.0), pH=pH)
    assert mm.XmlSerializer.serialize(system) == untouched
    # The same objects can still be used to build a simulation, and assigning the bad value is
    # refused in the same way.
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0), pH=7, referenceEnergies=ReferenceEnergies())
    with pytest.raises((TypeError, ValueError), match="pH must be a.*number"):
        sim.pH = pH
    assert sim.pH == 7.0
    sim.pH = np.float64(3.5)                               # numbers are accepted
    assert sim.pH == 3.5 and type(sim.pH) is float


def test_seed_and_generator_are_read_only():
    # The moves keep a reference to the generator. A new generator assigned to the simulation would
    # decide the acceptance, while the old one would still seed the velocity redraws. A seed
    # assigned later would have no effect.
    sim = _seeded_as4_sim({}, seed=4, engine=NCMCEngine(rejectionVelocities="reinitialize"))
    generator = sim.random
    for name, value in (("random", random.Random(1)), ("seed", 5)):
        with pytest.raises(AttributeError):
            setattr(sim, name, value)
    assert sim.random is generator is sim.titration.ncmcMove.rng and sim.seed == 4
    sim.random.seed(9)                                     # the way to restart the random sequence
    assert sim.random.random() == random.Random(9).random()


def test_seed_gives_same_numbers_across_versions():
    # A seed recorded with a result must reproduce the same run later. This test therefore fixes the
    # numbers of the generator and the dynamics seed derived from it, for a small and a very large
    # seed.
    from protonica.cphsimulation import _seedStreams
    for seed, first, second, dynamics in ((0, 0.34677533022523543, 89564001, -1746970544),
                                          (12345, 0.4975890142922851, 1669557520, -1457248424),
                                          (2**200, 0.2119904277509731, 1217564949, -1195789694)):
        generator, dynamicsSeed = _seedStreams(seed)
        assert (generator.random(), generator.randrange(1, 2**31), dynamicsSeed) == (first, second, dynamics)


def test_subclass_may_define_other_spelling_of_ph():
    class Lower(CpHSimulation):
        ph = property(lambda self: self.pH, lambda self, value: setattr(self, "pH", value))

    system, top, site = _as4_pieces()
    sim = Lower(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    sim.ph = 5.0
    assert sim.pH == 5.0 and sim.ph == 5.0
    with pytest.raises(AttributeError, match=r"with simulation\.pH"):
        sim.PH = 4.0


@pytest.mark.parametrize("name", ["ph", "PH", "Ph"])
def test_misspelled_ph_assignment_is_refused(name):
    # A misspelled setter method would raise an error. A misspelled property would silently create a
    # new attribute, and the run would continue at the old pH.
    sim = _live_as4_sim(pH=7.0)
    with pytest.raises(AttributeError, match=r"with simulation\.pH"):
        setattr(sim, name, 4.0)
    assert sim.pH == 7.0 and not hasattr(sim, name)
    sim.pH = 4.0
    assert sim.pH == 4.0


@pytest.mark.parametrize("name, value, advice", [
    ("referenceEnergies", ReferenceEnergies({"AS4": 0.0}), r"setReferenceEnergy\(\)"),
    ("moveSet", MoveSet(pairProbability=0.0), "move set that it was created with"), ("prescreen", None, "pre-screen that it was created with"),
    ("platform", None, "platform that it was created on"), ("platformProperties", {}, "platform properties that it was created with"),
    ("state", "run.xml", r"loadState\(\)")])
def test_assigning_constructor_only_argument_is_refused(name, value, advice):
    # The attribute would be created, nothing would read it, and the run would continue unchanged.
    sim = _live_as4_sim()
    with pytest.raises(AttributeError, match=rf"^{name} is an argument of the constructor \({name}=\), and assigning simulation\.{name} would have "
                                             rf"no effect\..*{advice}.*A subclass that needs an attribute with this name must declare it in the "
                                             rf"class\.$"):
        setattr(sim, name, value)
    assert not hasattr(sim, name)

    class Own(CpHSimulation):
        pass

    setattr(Own, name, None)                               # a subclass may use the name
    system, top, site = _as4_pieces()
    own = Own(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
              moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    setattr(own, name, 3)
    assert getattr(own, name) == 3


@pytest.mark.parametrize("virtual, most", [(False, 1), (True, 50)])
def test_switch_is_run_in_small_step_calls(monkeypatch, virtual, most):
    # Python handles Ctrl-C only between two calls of OpenMM. A switch of 40 ps in a single call
    # takes minutes on a CPU.
    system, top, site = _as4_pieces()
    if virtual:
        system.addParticle(0.0)
        system.getForce(0).addParticle(0.0, 1.0, 0.0)
        system.setVirtualSite(3, mm.TwoParticleAverageSite(0, 2, 0.5, 0.5))
        top.addAtom("M", None, list(top.residues())[-1])
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies({"AS4": 0.0}),
                        engine=NCMCEngine(perturbationSteps=60, propagationSteps=2, freeze=None), pH=4.0)
    sim.context.setPositions([[0, 0, 0], [0.1, 0, 0], [1, 0, 0]] + virtual * [[0.5, 0, 0]])
    asked, step = [], mm.CompoundIntegrator.step
    monkeypatch.setattr(mm.CompoundIntegrator, "step", lambda self, n: (asked.append(n), step(self, n))[1])
    while not asked:                                        # a move may propose the state that the site is in
        sim.titrate()
    switch = ncmcOnDeviceSwitch(sim.compoundIntegrator.getIntegrator(1))
    assert switch.stepped is virtual
    assert max(asked) == most and sum(asked) == switch.calls(60)


def test_unreferenced_simulation_is_freed_at_once():
    # A live simulation keeps its Context and the GPU memory. A script that creates many simulations
    # one after another would keep all of them until the Python garbage collector breaks the
    # reference cycles.
    sim = _live_as4_sim()
    sim.titrate()
    assert sim.titration.simulation is sim
    seen, titration = weakref.ref(sim), sim.titration
    gc.disable()
    try:
        del sim
        assert seen() is None
    finally:
        gc.enable()
    # An object that outlives the simulation raises a clear error instead of asking None for its
    # Context.
    with pytest.raises(ReferenceError, match=r"^The simulation of this TitrationManager no longer exists\. Keep a"):
        titration.runNCMCStage()


@pytest.mark.parametrize("place, value, message", [
    (3, Platform.getPlatformByName("Reference"), "fourth argument of CpHSimulation must be the titration sites.*platform="),
    (1, "system.xml", r"system must be an openmm\.System, not 'system\.xml'\. Use XmlSerializer\.deserialize"),
    (1, None, r"system must be an openmm\.System, not None\.$"),
    ("platform", "CPU", r"platform must be an openmm\.Platform, not 'CPU'\. Use Platform\.getPlatformByName\('CPU'\)"),
    ("platform", 3, r"platform must be an openmm\.Platform, not 3\.$")])
def test_argument_of_wrong_type_raises_clear_error(place, value, message):
    # Arguments that a script for the OpenMM Simulation might pass, such as the platform in the
    # fourth position or a file name.
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    given, named = [top, system, createCpHMDIntegrator(), [site]], {"moveSet": MoveSet(pairProbability=0.0)}
    if isinstance(place, int):
        given[place] = value
    else:
        named[place] = value
    with pytest.raises(TypeError, match=message):
        CpHSimulation(*given, **named)
    assert mm.XmlSerializer.serialize(system) == untouched


def test_failed_state_load_leaves_sites_unused(tmp_path, monkeypatch):
    saved = str(tmp_path / "run.xml")
    _on_a_stock_integrator().saveState(saved)
    _system, _top, site = _as4_pieces()

    def build():
        system, top, _site = _as4_pieces()
        return CpHSimulation(top, system, mm.LangevinMiddleIntegrator(300, 1, 0.002), [site], state=saved,
                             platform=Platform.getPlatformByName("Reference"), moveSet=MoveSet(pairProbability=0.0),
                             referenceEnergies=ReferenceEnergies({"AS4": 0.0}))

    def outOfMemory(self, *state):
        raise mm.OpenMMException("no memory")

    with monkeypatch.context() as patch, pytest.raises(mm.OpenMMException, match="no memory"):
        patch.setattr(CpHSimulation, "_setState", outOfMemory)
        build()
    sim = build()
    with pytest.raises(ValueError, match="belongs to another simulation"):
        build()
    assert sim.titrationSites == [site]


def test_arguments_after_titration_sites_are_keyword_only():
    # Only the topology, System, integrator and sites are positional. The other arguments are passed
    # by keyword. A platform then cannot be mistaken for a pH or a move set, and the order of the
    # keywords can still change before the release.
    import inspect
    parameters = list(inspect.signature(CpHSimulation.__init__).parameters.values())[1:]
    assert [p.name for p in parameters[:4]] == ["topology", "system", "integrator", "titrationSites"]
    assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in parameters[:4])
    assert parameters[4:] and all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters[4:])
    # The keywords are in the agreed order. The settings of the run come first and the hardware
    # comes last.
    assert [p.name for p in parameters[4:]] == [
        "pH", "titrationInterval", "engine", "moveSet", "prescreen", "referenceEnergies", "seed", "platform",
        "platformProperties", "state"]
    # Each parameter is also documented, in the order of the signature.
    import re
    section = inspect.getdoc(CpHSimulation.__init__).split("Parameters\n")[1].split("Raises\n")[0]
    assert re.findall(r"^(\w+) : ", section, flags=re.M) == [p.name for p in parameters]
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(TypeError, match="positional"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], Platform.getPlatformByName("Reference"))
    assert mm.XmlSerializer.serialize(system) == untouched


def test_wrong_integrator_type_is_refused_and_system_unchanged():
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    # LangevinIntegrator is not used here, because from OpenMM 8.5 on it is a
    # LangevinMiddleIntegrator.
    for other in (mm.VerletIntegrator(1 * unit.femtosecond),
                  mm.BrownianIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond)):
        with pytest.raises(TypeError, match="LangevinMiddleIntegrator"):
            CpHSimulation(top, system, other, [site], platform=Platform.getPlatformByName("Reference"))
    assert mm.XmlSerializer.serialize(system) == untouched


# ---------------------------------------------------------------------------
# The sites must match the topology
#
# A site stores the atom indices of the structure it was built for. If the structure was changed
# after the sites were created, the indices point to other atoms. The simulation would then switch
# the charges of those atoms without any message. The states of a site name every atom of its
# residue. A residue with additional atoms therefore does not match the site either. An example is
# the same residue at a chain end, where the extra atom would keep the charge of another residue
# template.
# ---------------------------------------------------------------------------

def _built(system, top, sites):
    return CpHSimulation(top, system, createCpHMDIntegrator(), sites, platform=Platform.getPlatformByName("Reference"),
                         moveSet=MoveSet(pairProbability=0.0))


def _move_atoms(site, by):
    changeAtoms(site, lambda _state, _place, atom: dataclasses.replace(atom, index=atom.index + by))


def _with_another_atom(top, name):
    """Return ``top`` with one more oxygen at the end of its first residue.

    The atoms before it keep their positions in the order."""
    longer = app.Topology()
    for chain in top.chains():
        copy = longer.addChain(chain.id)
        for residue in chain.residues():
            into = longer.addResidue(residue.name, copy, residue.id)
            for atom in residue.atoms():
                longer.addAtom(atom.name, atom.element, into)
            if residue.index == 0:
                longer.addAtom(name, app.element.oxygen, into)
    return longer


@pytest.mark.parametrize("change, message", [
    # an atom was inserted before those of the site, so every index is one too low
    (lambda top, site: _move_atoms(site, by=1),
     r"The titration site AS4 of the residue with index 0 does not fit the topology\. Its atom 'OD1' has the "
     r"index 1, but this residue of the topology \(AS4 1\) has this atom at index 0\. "),
    # a residue was inserted before the site, so its index points to another residue
    (lambda top, site: setattr(site, "residueIndex", 1),
     r"The titration site AS4 of the residue with index 1 does not fit the topology\. Its atom 'OD1' has the "
     r"index 0, but this residue of the topology \(HOH 2\) has no atom with this name\. "),
    # the residue of the site no longer exists
    (lambda top, site: setattr(site, "residueIndex", 2),
     r"The titration site AS4 belongs to the residue with index 2, but the topology has only 2 residues\. "),
    (lambda top, site: setattr(site, "residueIndex", -1),             # a negative index does not mean the last residue
     "belongs to the residue with index -1, but the topology has only 2 residues"),
    (lambda top, site: setattr(site, "residueIndex", 0.0), r"belongs to the residue with index 0\.0"),
    (lambda top, site: setattr(site, "residueIndex", None), "belongs to the residue with index None"),
    (lambda top, site: setattr(site, "residueIndex", True),           # True does not mean the residue with index 1
     "belongs to the residue with index True, but the topology has only 2 residues"),
    # a single wrong atom in a single state is enough, also outside the first state
    (lambda top, site: setIndex(site, 1, 1, 2),
     r"Its atom 'HD11' has the index 2, but this residue of the topology \(AS4 1\) has this atom at index 1"),
    (lambda top, site: setIndex(site, 1, 0, None),
     r"Its atom 'OD1' has no index, but this residue of the topology \(AS4 1\) has this atom at index 0"),
    # the atom at this index has another name in the topology
    (lambda top, site: setattr(list(top.atoms())[1], "name", "HD2"),
     r"Its atom 'HD11' has the index 1, but this residue of the topology \(AS4 1\) has no atom with this name"),
    # also when the atom of the site has no index, because two missing values do not match
    (lambda top, site: [setattr(list(top.atoms())[1], "name", "HD2"), setIndex(site, 0, 1, None)],
     r"Its atom 'HD11' has no index, but this residue of the topology \(AS4 1\) has no atom with this name\. "),
    # an index must be an integer: 1.0 and True compare equal to 1 but are not accepted
    (lambda top, site: setIndex(site, 1, 1, 1.0),
     r"Its atom 'HD11' has the index 1\.0, but this residue of the topology \(AS4 1\) has this atom at index 1"),
    (lambda top, site: setIndex(site, 0, 1, True),
     r"Its atom 'HD11' has the index True, but this residue of the topology \(AS4 1\) has this atom at index 1"),
    # The residue contains an atom that no state names. It is therefore a different residue,
    # although it fits the site atom by atom (the same residue at the end of a chain, with the
    # second oxygen).
    (lambda top, site: _with_another_atom(top, "OXT"),
     r"The titration site AS4 of the residue with index 0 does not fit the topology\. This residue of the "
     r"topology \(AS4 1\) has the atoms \['OXT'\], which are not in the states of the site\. The states of a site "
     r"must list all atoms of its residue, even those that are the same in every state\. "),
    # a name that occurs twice in the residue does not identify the atom of the site
    (lambda top, site: _with_another_atom(top, "OD1"),
     r"The titration site AS4 of the residue with index 0 does not fit the topology\. This residue of the topology \(AS4 1\) has two atoms with "
     r"the name 'OD1', but a site finds its atoms by their names\.$"),
    # a state that names an atom twice gives it two charges, and only the second would be written
    (lambda top, site: changeStates(site, atoms=lambda number: site.protonationStates[number].atoms
                                    + site.protonationStates[number].atoms[:number]),
     r"^State 1 of the titration site AS4 \(residue index 0\) contains the atoms \['OD1'\] more than once\. A state must give one charge for each atom of its "
     r"residue\.$"),
], ids=["atoms moved", "another residue", "no such residue", "a negative index", "no whole number", "no index",
        "a truth value", "a later state", "an atom without an index", "another name", "another name and no index",
        "an index that is no whole number", "an index that is a truth value", "an atom no state names",
        "a name twice", "an atom twice in a state"])
def test_sites_that_do_not_fit_topology_are_refused(change, message):
    def build(system, top, site):
        changed = change(top, site)
        return _built(system, changed if isinstance(changed, app.Topology) else top, [site])
    _refused(build, message + r"(.*\. )?A site contains the indices of its atoms from the time when it was created\. Take the "
                              r"sites after the last change to the structure \(modeller\.getTitrationSites\(\)\), and pass "
                              r"the topology of the same modeller \(modeller\.topology\)\.$"
             if message.endswith(r"\. ") else message)


def test_site_check_needs_topology_and_accepts_numpy_ints():
    from protonica.cphsimulation import _checkSitesAgainstTopology
    system, top, site = _as4_pieces()
    _move_atoms(site, by=1)
    # without a topology the sites cannot be compared with anything
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    assert [a.index for a in sim.titration.titrationData.titrationSites[0].protonationStates[0].atoms] == [1, 2]
    # sites that fit are accepted, also with numpy integers
    system, top, site = _as4_pieces()
    site.residueIndex = np.int64(0)
    changeAtoms(site, lambda _state, _place, atom: dataclasses.replace(atom, index=np.int64(atom.index)))
    _checkSitesAgainstTopology(top, [site])
    _checkSitesAgainstTopology(top, [])
    # the second site is checked like the first
    system, top, site = _as4_pieces()
    other = _as4_pieces()[2]
    other.residueIndex = 1
    with pytest.raises(ValueError, match=r"index 1 does not fit the topology"):
        _checkSitesAgainstTopology(top, [site, other])


def _seeded_as4_sim(seeds, platform="Reference", thermostat_seed=None, seed=None, **kwargs):
    """
    Return the AS4 pieces as a simulation on a compound integrator, with given seeds.

    The integrators of the compound get the seeds in ``seeds`` ({index: seed}). If
    ``thermostat_seed`` is given, the System contains an Andersen thermostat. ``seed`` is the seed
    of the simulation. The CPU platform runs on one thread, so that its arithmetic is reproducible.
    """
    system, top, site = _as4_pieces()
    if thermostat_seed is not None:
        thermostat = mm.AndersenThermostat(300 * unit.kelvin, 50 / unit.picosecond)
        thermostat.setRandomNumberSeed(thermostat_seed)
        system.addForce(thermostat)
    integrator = createCpHMDIntegrator()
    for index, integrator_seed in seeds.items():
        integrator.getIntegrator(index).setRandomNumberSeed(integrator_seed)
    kwargs.setdefault("referenceEnergies", ReferenceEnergies())
    return CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName(platform),
                         platformProperties={"Threads": "1"} if platform == "CPU" else None,
                         moveSet=MoveSet(pairProbability=0.0), seed=seed, **kwargs)


@pytest.mark.parametrize("index", [MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX])
def test_rebuild_keeps_seed_on_both_integrators(index):
    # A seed set on the integrator asks for a reproducible run, so the rebuild must keep it. The two
    # integrators cannot be seeded separately. On the Reference platform the integrator initialized
    # last seeds the generator that both use, and the GPU platforms refuse two different seeds. The
    # seed is therefore set on the structural integrator and on the propagator.
    sim = _seeded_as4_sim({index: 12345})
    assert [sim.compoundIntegrator.getIntegrator(i).getRandomNumberSeed()
            for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)] == [12345, 12345]


@pytest.mark.parametrize("platform", ["Reference", "CPU"])
@pytest.mark.parametrize("seeded", ["structural", "propagator", "thermostat"])
def test_run_repeats_from_seed_set_anywhere(platform, seeded):
    # The getters do not show whether a seed is used or only stored, so the test runs the
    # simulations. The same seed must give the same trajectory bit for bit, and another seed a
    # different one. This is checked for a seed on the structural integrator, on the propagator and
    # on an Andersen thermostat. Each simulation is built and run before the next one is built. On
    # the Reference platform a new Context seeds the one generator that all Contexts share.
    def trajectory(seed):
        sim = _seeded_as4_sim(
            {"structural": {MD_INTEGRATOR_INDEX: seed}, "propagator": {NCMC_INTEGRATOR_INDEX: seed},
             "thermostat": {}}[seeded],
            platform, thermostat_seed=seed if seeded == "thermostat" else 0)
        sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0), mm.Vec3(0.8, 0, 0)] * unit.nanometer)
        sim.context.setVelocitiesToTemperature(300 * unit.kelvin, 7)
        sim.step(50)
        return sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
            unit.nanometer)

    first, again, other = trajectory(12345), trajectory(12345), trajectory(54321)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def _periodic(system):
    """Give a System a box and a periodic cutoff, as a barostat requires."""
    system.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
            force.setCutoffDistance(1.0 * unit.nanometer)
    return system


def _protocol(seed, platform="Reference", scramble=None, **kwargs):
    """Run twelve sweeps with dynamics between them, using only the ``seed`` of the simulation.

    Return the states after each sweep, the final positions and the number of switches run.
    ``scramble`` first seeds the module-level generator of Python, which must have no effect."""
    if scramble is not None:
        random.seed(scramble)
    pH = kwargs.pop("pH", 7.0)
    sim = _seeded_as4_sim({}, platform, seed=seed, **kwargs)
    sim.pH = pH
    sim.setReferenceEnergy("AS4", 0.0)
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0), mm.Vec3(0.8, 0, 0)] * unit.nanometer)
    # The script draws the starting velocities. With the generator of the simulation they are
    # reproducible.
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, sim.random.randrange(1, 2**31))
    states = []
    for _ in range(12):
        sim.step(5)
        sim.titrate()
        states.append(sim.protonation.getStateVector()[0])
    positions = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
        unit.nanometer)
    return states, positions.tobytes(), sim.titration.numSwitches


@pytest.mark.parametrize("platform", ["Reference", "CPU"])
@pytest.mark.parametrize("rejectionVelocities", ["reverse", "reinitialize"])
def test_whole_protocol_repeats_from_simulation_seed(platform, rejectionVelocities):
    # A run combines dynamics, switches, Monte Carlo decisions and velocities redrawn after a
    # rejection. On a platform with reproducible arithmetic, seed= alone must fix such a run,
    # whatever the state of the Python generator is.
    first = _protocol(12345, platform, scramble=1, engine=NCMCEngine(rejectionVelocities=rejectionVelocities))
    again = _protocol(12345, platform, scramble=2, engine=NCMCEngine(rejectionVelocities=rejectionVelocities))
    other = _protocol(54321, platform, engine=NCMCEngine(rejectionVelocities=rejectionVelocities))
    assert first == again
    assert first[2] > 0                                    # switches were run, not only dynamics
    assert first[1] != other[1]


def test_run_repeats_under_another_hash_seed(tmp_path):
    # The iteration order of a set of strings changes from one process to the next with the hash
    # seed. No computed result may depend on it. Four processes prepare one structure, build its
    # System and run it with the same seeds. They must agree to the last bit, also in the log of the
    # states. ff19SB is used because its states differ in bonded terms.
    import os
    import pathlib
    import subprocess
    import sys
    script = '''
import dataclasses, hashlib, pathlib, random, sys
import numpy as np
import openmm as mm
from openmm import unit
from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.modeller import CpHModeller
from protonica.ncmc import NCMCEngine
from protonica.reporters import ProtonationReporter
from protonica.tests._amber_inputs import amber_input
from protonica.tests._one_water import bundledEnergies

def tell(what, content):
    print(what, hashlib.sha256(content if isinstance(content, bytes) else repr(content).encode()).hexdigest())

reference = mm.Platform.getPlatformByName("Reference")
forcefield = CpHForceField(str(DATA_DIR / "ff19SB-constph.xml"))
acid = amber_input("AS4", strip={"HD11", "HD12", "HD21", "HD22"}, rename_to="ASP", as_pdb=True)
base = amber_input("HIP", strip={"HD1", "HE2"}, rename_to="HIS", as_pdb=True)
modeller = CpHModeller(acid.topology, acid.positions)
modeller.add(base.topology, [p + mm.Vec3(1.2, 0, 0) * unit.nanometer for p in base.positions])
random.seed(5)
modeller.addTitratableHydrogens(forcefield, platform=reference)
sites = modeller.getTitrationSites()
system = forcefield.createSystem(modeller.topology)
tell("atoms", [(atom.name, atom.residue.name) for atom in modeller.topology.atoms()])
tell("placed", np.array(modeller.positions.value_in_unit(unit.nanometer)).tobytes())
tell("sites", [dataclasses.asdict(site) for site in sites])        # (repr() leaves the atoms out)
tell("system", mm.XmlSerializer.serialize(system).encode())
simulation = CpHSimulation(modeller.topology, system, createCpHMDIntegrator(), sites, platform=reference, pH=5.0, seed=5,
                           engine=NCMCEngine(perturbationSteps=5, propagationSteps=2),
                           referenceEnergies=bundledEnergies(), titrationInterval=5)
simulation.reporters.append(ProtonationReporter(sys.argv[1], 5))
simulation.context.setPositions(modeller.positions)
simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, 5)
simulation.run(60)
state = simulation.context.getState(getPositions=True, getVelocities=True)
tell("ran", [np.array(x.value_in_unit(x.unit)).tobytes() for x in (state.getPositions(asNumpy=True), state.getVelocities(asNumpy=True))])
simulation.reporters.pop().close()
tell("log", pathlib.Path(sys.argv[1]).read_bytes())
assert simulation.titration.numAccepted > 0
print(list({"HD11", "HD12", "HD21", "HD22"}), list({"HD1", "HE2"}), file=sys.stderr)
'''
    runs = [subprocess.Popen([sys.executable, "-B", "-W", "ignore", "-c", script, str(tmp_path / f"{hashSeed}.pro")],
                             cwd=pathlib.Path(__file__).parents[2], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             env={**os.environ, "PYTHONHASHSEED": hashSeed}) for hashSeed in ("0", "1", "6", "14")]
    told, orders = zip(*[run.communicate() for run in runs])
    assert [run.returncode for run in runs] == [0] * 4, orders
    assert len(set(orders)) > 1                             # (the hash seeds do change the order of a set)
    assert len(told[0].splitlines()) == 6
    assert told[1:] == told[:1] * 3


def test_seed_is_recorded_or_drawn_when_not_given():
    assert _seeded_as4_sim({}, seed=42).seed == 42
    assert _seeded_as4_sim({}, seed=np.int64(42)).seed == 42          # any integer
    assert _seeded_as4_sim({}, seed=0).seed == 0                       # zero is a valid seed
    simulations = []
    for _ in range(2):
        random.seed(0)                                     # the Python generator has no influence
        simulations.append(_seeded_as4_sim({}))
    first, second = simulations
    assert first.seed != second.seed and 0 <= first.seed < 2**48
    assert first.random.random() != second.random.random()
    # The seed that a simulation drew is enough to reproduce its random numbers.
    again = _seeded_as4_sim({}, seed=second.seed)
    assert again.random.getstate() != second.random.getstate()        # second has drawn one number
    again.random.random()
    assert again.random.getstate() == second.random.getstate()
    assert (again.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).getRandomNumberSeed()
            == second.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).getRandomNumberSeed() != 0)


@pytest.mark.parametrize("seed, error", [(-1, ValueError), (1.5, TypeError), ("7", TypeError),
                                         (True, TypeError), (7.0, TypeError)])
def test_non_integer_seed_is_refused_and_system_unchanged(seed, error):
    system, top, site = _as4_pieces()
    before = mm.XmlSerializer.serialize(system)
    with pytest.raises(error, match="seed must be"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                      moveSet=MoveSet(pairProbability=0.0), seed=seed)
    assert mm.XmlSerializer.serialize(system) == before


def test_seed_reaches_integrators_thermostat_and_barostat():
    # The caller sets no seed here. One seed derived from the simulation seed must go to both
    # integrators, to the Andersen thermostat and to the barostat. The GPU platforms refuse
    # different seeds. Without a seed, the box moves of the barostat would come from a new seed
    # wherever nothing reseeds the generator it draws from.
    def seeds(seed):
        system, top, site = _as4_pieces()
        _periodic(system)
        thermostat = mm.AndersenThermostat(300 * unit.kelvin, 50 / unit.picosecond)
        barostat = mm.MonteCarloBarostat(1 * unit.bar, 300 * unit.kelvin)
        system.addForce(thermostat)
        system.addForce(barostat)
        sim = CpHSimulation(top, system, mm.LangevinMiddleIntegrator(
            300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtoseconds), [site],
            platform=Platform.getPlatformByName("Reference"), moveSet=MoveSet(pairProbability=0.0), seed=seed,
            referenceEnergies=ReferenceEnergies())
        return [sim.compoundIntegrator.getIntegrator(i).getRandomNumberSeed()
                for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)] + [
                    thermostat.getRandomNumberSeed(), barostat.getRandomNumberSeed()]

    first, again, other = seeds(7), seeds(7), seeds(8)
    assert len(set(first)) == 1 and -2**31 < first[0] < 0           # negative, so it was not set by a user
    assert first == again and first != other


def test_seeds_set_by_caller_are_kept():
    # The seed of the integrator decides the dynamics and is also given to a barostat without a
    # seed. A seed set on a barostat stays. The seed of the simulation then only controls the Monte
    # Carlo part.
    system, top, site = _as4_pieces()
    _periodic(system)
    unseeded, seeded = (mm.MonteCarloBarostat(1 * unit.bar, 300 * unit.kelvin) for _ in range(2))
    seeded.setRandomNumberSeed(99)
    system.addForce(unseeded)
    system.addForce(seeded)
    integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtoseconds)
    integrator.setRandomNumberSeed(12345)
    sim = CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0), seed=7, referenceEnergies=ReferenceEnergies())
    assert [sim.compoundIntegrator.getIntegrator(i).getRandomNumberSeed()
            for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)] == [12345, 12345]
    assert (unseeded.getRandomNumberSeed(), seeded.getRandomNumberSeed()) == (12345, 99)
    assert sim.seed == 7
    assert sim.random.random() == _seeded_as4_sim({}, seed=7).random.random()


def test_velocities_differ_between_redraws_after_rejection():
    # With the same seed for every redraw, each rejection would give the same velocities. A test
    # that only compares two seeded runs would still pass.
    from protonica.ncmc import cacheState

    def redraws(seed):
        sim = _seeded_as4_sim({}, seed=seed, engine=NCMCEngine(rejectionVelocities="reinitialize"))
        sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0), mm.Vec3(0.8, 0, 0)] * unit.nanometer)
        drawn = []
        for _ in range(3):
            sim.titration.ncmcMove.reject(cacheState(sim.context))
            drawn.append(sim.context.getState(getVelocities=True).getVelocities(asNumpy=True)
                         .value_in_unit(unit.nanometer / unit.picosecond).copy())
        return drawn

    first, again, other = redraws(5), redraws(5), redraws(6)
    assert not np.array_equal(first[0], first[1]) and not np.array_equal(first[1], first[2])
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert not np.array_equal(first[0], other[0])


@pytest.mark.parametrize("settings", [
    {}, {"engine": NCMCEngine(rejectionVelocities="reinitialize")},
    # A pre-screen that rejects some moves at its first stage, which needs an extra random number
    {"prescreen": InherentPKaPrescreen(leniencyKT=0.5), "pH": 5.0}])
def test_run_does_not_use_global_python_random(settings):
    random.seed(99)
    expected = random.random()
    random.seed(99)
    states, _positions, switches = _protocol(12345, **settings)
    assert random.random() == expected
    assert switches > 0


def test_seed_reaches_andersen_thermostat():
    # The GPU platforms refuse to create a Context if the thermostat and the integrators request
    # different seeds. A thermostat seed of 0 counts as different from that of a seeded integrator.
    for seeds, thermostat_seed in (({MD_INTEGRATOR_INDEX: 12345}, 0), ({}, 12345),
                                   ({NCMC_INTEGRATOR_INDEX: 12345}, 12345)):
        sim = _seeded_as4_sim(seeds, thermostat_seed=thermostat_seed)
        thermostat = next(force for force in sim.system.getForces()
                          if isinstance(force, mm.AndersenThermostat))
        assert [thermostat.getRandomNumberSeed()] + [
            sim.compoundIntegrator.getIntegrator(i).getRandomNumberSeed()
            for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)] == [12345] * 3
    # If no seed is set on any of them, the seed derived from the simulation is set on all three.
    sim = _seeded_as4_sim({}, thermostat_seed=0, seed=3)
    derived = sim.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).getRandomNumberSeed()
    assert derived != 0
    assert [force.getRandomNumberSeed() for force in sim.system.getForces()
            if isinstance(force, mm.AndersenThermostat)] == [derived]
    assert sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX).getRandomNumberSeed() == derived


def test_propagator_gets_structural_force_groups():
    # A switch moves the atoms under the forces in the force groups of the propagator. The on-device
    # program also counts the energy of these groups as work. They must therefore equal the groups
    # of the dynamics.
    for propagator_groups in (None, {0, 3}):                 # left at the default, or set the same
        system, top, site = _as4_pieces()
        integrator = createCpHMDIntegrator()
        md, ncmc = (integrator.getIntegrator(i) for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX))
        md.setIntegrationForceGroups({0, 3})
        if propagator_groups is not None:
            ncmc.setIntegrationForceGroups(propagator_groups)
        ncmc.setKineticEnergyExpression("0.25*m*v*v")
        sim = CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName("Reference"),
                            referenceEnergies=ReferenceEnergies())
        md, ncmc = (sim.compoundIntegrator.getIntegrator(i)
                    for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX))
        assert md.getIntegrationForceGroups() == ncmc.getIntegrationForceGroups() == 0b1001
        assert ncmc.getKineticEnergyExpression() == "0.25*m*v*v"


def _refused(build, match, prepare=lambda system: None):
    """Check that ``build(system, top, site)`` raises before it changes the System that ``prepare``
    set up."""
    system, top, site = _as4_pieces()
    prepare(system)
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(ValueError, match=match):
        build(system, top, site)
    assert mm.XmlSerializer.serialize(system) == untouched


def test_other_propagator_force_groups_are_refused():
    def build(system, top, site):
        integrator = createCpHMDIntegrator()
        integrator.getIntegrator(MD_INTEGRATOR_INDEX).setIntegrationForceGroups({0, 3})
        integrator.getIntegrator(NCMC_INTEGRATOR_INDEX).setIntegrationForceGroups({0, 2})
        CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName("Reference"))

    _refused(build, r"force groups \{0, 3\}, but the switching propagator uses \{0, 2\}")


def test_two_different_seeds_are_refused():
    def integrators(system, top, site):
        integrator = createCpHMDIntegrator()
        integrator.getIntegrator(MD_INTEGRATOR_INDEX).setRandomNumberSeed(5)
        integrator.getIntegrator(NCMC_INTEGRATOR_INDEX).setRandomNumberSeed(6)
        CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName("Reference"))

    def with_thermostat(system):
        force = mm.AndersenThermostat(300 * unit.kelvin, 1 / unit.picosecond)
        force.setRandomNumberSeed(31)
        system.addForce(force)

    def seeded_structural(system, top, site):
        integrator = createCpHMDIntegrator()
        integrator.getIntegrator(MD_INTEGRATOR_INDEX).setRandomNumberSeed(5)
        CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName("Reference"))

    _refused(integrators, "integrator 0: 5, integrator 1: 6")
    _refused(seeded_structural, r"integrator 0: 5, the Andersen thermostat \(force 1\): 31",
             prepare=with_thermostat)


def test_user_compound_keeps_seeds_and_force_groups(dummy_system,
                                                                      dummy_titration_sites):
    # The rules above apply to the compound that this package builds and rebuilds. A compound
    # assembled by the user is used as it is. OpenMM interprets its seeds, and two different seeds
    # run and reproduce on the Reference and CPU platforms.
    compound = mm.CompoundIntegrator()
    compound.addIntegrator(
        mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond))
    compound.addIntegrator(mm.VerletIntegrator(1 * unit.femtosecond))
    compound.getIntegrator(MD_INTEGRATOR_INDEX).setRandomNumberSeed(5)
    compound.getIntegrator(MD_INTEGRATOR_INDEX).setIntegrationForceGroups({0})
    compound.getIntegrator(NCMC_INTEGRATOR_INDEX).setIntegrationForceGroups({0, 1})
    thermostat = mm.AndersenThermostat(300 * unit.kelvin, 1 / unit.picosecond)
    thermostat.setRandomNumberSeed(6)
    dummy_system.addForce(thermostat)
    barostat = mm.MonteCarloBarostat(1 * unit.bar, 300 * unit.kelvin)
    _periodic(dummy_system).addForce(barostat)
    sim = CpHSimulation(None, dummy_system, compound, dummy_titration_sites, engine=NCMCEngine(freeze="solute"),
                        platform=Platform.getPlatformByName("Reference"), seed=7, referenceEnergies=ReferenceEnergies())
    assert sim.compoundIntegrator is compound
    assert compound.getIntegrator(MD_INTEGRATOR_INDEX).getRandomNumberSeed() == 5
    assert thermostat.getRandomNumberSeed() == 6
    assert barostat.getRandomNumberSeed() == 0             # the simulation seed is not set on it
    assert sim.seed == 7                                   # the seed still controls the Monte Carlo part
    assert compound.getIntegrator(MD_INTEGRATOR_INDEX).getIntegrationForceGroups() == 0b01
    assert compound.getIntegrator(NCMC_INTEGRATOR_INDEX).getIntegrationForceGroups() == 0b11


def test_rebuild_keeps_every_setting_of_both_integrators():
    # The rebuild copies the settings one by one, so a setting that is not listed gets lost. This
    # test lists them all, sets every one and reads each back from the compound that the simulation
    # runs. Every setter of the two OpenMM classes is either carried over by rebuildWithNCMCSwitch
    # or belongs to the program, which is written anew for the protocol. A setter added by a later
    # OpenMM makes the test fail until someone assigns it to one of the two.
    carried = {
        mm.LangevinMiddleIntegrator: {
            "Temperature": 310.0 * unit.kelvin, "Friction": 5.0 / unit.picosecond,
            "StepSize": 1.5 * unit.femtosecond, "ConstraintTolerance": 1e-7,
            "RandomNumberSeed": 77, "IntegrationForceGroups": 0b1001},
        mm.CustomIntegrator: {
            "StepSize": 0.5 * unit.femtosecond, "ConstraintTolerance": 1e-8,
            "RandomNumberSeed": 77, "IntegrationForceGroups": 0b1001,
            "KineticEnergyExpression": "0.25*m*v*v"},
    }
    program = {"GlobalVariable", "GlobalVariableByName", "PerDofVariable", "PerDofVariableByName"}
    for cls, known in carried.items():
        setters = {name[3:] for name in dir(cls) if name.startswith("set") and callable(getattr(cls, name))}
        assert setters - set(known) - program == set(), f"{cls.__name__}: unaccounted for"

    system, top, site = _as4_pieces()
    integrator = createCpHMDIntegrator()
    indices = {mm.LangevinMiddleIntegrator: MD_INTEGRATOR_INDEX, mm.CustomIntegrator: NCMC_INTEGRATOR_INDEX}
    for cls, settings in carried.items():
        for name, value in settings.items():
            assert getattr(integrator.getIntegrator(indices[cls]), "get" + name)() != value   # not a default
            getattr(integrator.getIntegrator(indices[cls]), "set" + name)(value)
    sim = CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName("Reference"),
                        referenceEnergies=ReferenceEnergies())
    assert sim.compoundIntegrator is not integrator                      # it was rebuilt
    for cls, settings in carried.items():
        for name, value in settings.items():
            assert getattr(sim.compoundIntegrator.getIntegrator(indices[cls]), "get" + name)() == value, name


def test_propagator_for_another_protocol_is_rebuilt():
    # The propagation is written into the program. An integrator built for another stepsPerSegment
    # cannot run the switch of this driver. It is therefore rebuilt for the driver and not rejected.
    # The driver defines the protocol, and the integrator argument has no influence on it.
    system, top, site = _as4_pieces()
    sim = CpHSimulation(top, system,
                        createCpHMDIntegrator(titrationSites=[site], stepsPerSegment=4),
                        [site], platform=Platform.getPlatformByName("Reference"),
                        engine=NCMCEngine(propagationSteps=8), referenceEnergies=ReferenceEnergies())
    assert ncmcOnDeviceSwitch(
        sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)).stepsPerSegment == 8


def test_propagator_for_other_sites_is_rebuilt():
    # The program has one addComputeGlobal for each switching global. An integrator built before a
    # third protonation state was added cannot drive the global of that state, and the switch would
    # never reach it. The rebuild takes the sites from the simulation, so it is always complete.
    system, top, site = _as4_pieces()
    two_state = TitrationSite(residueIndex=0, residueName="AS4", currentState=0,
                              protonationStates=list(site.protonationStates))
    site.protonationStates.append(
        ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.6, 0.3, 0.5)),
                                Atom("HD11", 1, NonBondedParams(0.3, 0.3, 0.5))],
                         protonCount=1))
    sim = CpHSimulation(top, system,
                        createCpHMDIntegrator(titrationSites=[two_state], stepsPerSegment=50),
                        [site], platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    driveable = ncmcOnDeviceSwitch(
        sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)).driveable
    assert set(sim._lambdas.names()) <= driveable
    assert len(sim._lambdas.names()) == 2               # the site with three states, not the one with two


def test_user_compound_is_not_replaced(dummy_system,
                                                                dummy_titration_sites):
    # An arbitrary compound cannot be read back and reproduced, so it is used as it is and its
    # switches are driven from Python. There is no topology, because a propagator without the freeze
    # mask cannot use one.
    compound = mm.CompoundIntegrator()
    compound.addIntegrator(
        mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond))
    compound.addIntegrator(mm.VerletIntegrator(1 * unit.femtosecond))
    sim = CpHSimulation(None, dummy_system, compound, dummy_titration_sites, engine=NCMCEngine(freeze="solute"),
                        platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    assert sim.compoundIntegrator is compound
    assert ncmcOnDeviceSwitch(compound.getIntegrator(NCMC_INTEGRATOR_INDEX)) is None


def _compound_of(*integrators):
    compound = mm.CompoundIntegrator()
    for integrator in integrators:
        compound.addIntegrator(integrator)
    return compound


def _langevin():
    return mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond)


def _another_propagator():
    """Return a propagator with a per-atom variable that is not the mask of the frozen atoms."""
    propagator = mm.CustomIntegrator(0.001)
    propagator.addPerDofVariable("x1", 0.0)
    propagator.addComputePerDof("x", "x+dt*v")
    return propagator


def _masked_leapfrog():
    """Return a propagator of a user that can freeze atoms and counts its steps."""
    propagator = mm.CustomIntegrator(0.001)
    propagator.addPerDofVariable("mobile", 1.0)
    propagator.addGlobalVariable("steps", 0.0)
    propagator.addComputeGlobal("steps", "steps + 1")
    propagator.addComputePerDof("v", "v + mobile*dt*f/m")
    propagator.addComputePerDof("x", "x + mobile*dt*v")
    return propagator


def test_user_propagator_with_freeze_mask_is_unchanged(tmp_path):
    # This propagator has the same mask variable as the propagator of the package, which is needed
    # to freeze atoms. It must not be mistaken for the package's own, which would replace its
    # velocity Verlet program.
    compound = _compound_of(_langevin(), _masked_leapfrog())
    propagator = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    program = [propagator.getComputationStep(i) for i in range(propagator.getNumComputations())]
    sim = _on_a_stock_integrator(integrator=compound, engine=NCMCEngine(
        perturbationSteps=2, propagationSteps=2, freeze="solute", rejectionVelocities="reinitialize"))
    assert sim.compoundIntegrator is compound
    assert [propagator.getComputationStep(i) for i in range(propagator.getNumComputations())] == program
    assert sim.frozenAtoms == {0, 1}                         # the solute
    held = propagator.getPerDofVariableByName("mobile")
    assert held == [mm.Vec3(0, 0, 0), mm.Vec3(0, 0, 0), mm.Vec3(1, 1, 1)]

    def places():
        return sim.context.getState(positions=True).getPositions(asNumpy=True)._value

    before = places()
    while sim.titration.numAttempts < 3:                     # a sweep may leave the site unchanged
        sim.titrate()
    after = places()
    steps = propagator.getGlobalVariableByName("steps")
    assert steps == 4 * sim.titration.numAttempts            # two segments of two steps each
    assert (after[:2] == before[:2]).all() and (after[2] != before[2]).any()

    # Loading restores the variables of the propagator, but the frozen atoms stay those of this
    # simulation.
    sim.saveCheckpoint(str(tmp_path / "a.chk"))
    sim.saveState(str(tmp_path / "a.xml"))
    for load, name in ((sim.loadCheckpoint, "a.chk"), (sim.loadState, "a.xml")):
        setFrozenAtoms(propagator, {2}, 3)
        propagator.setGlobalVariableByName("steps", 0.0)
        load(str(tmp_path / name))
        assert propagator.getGlobalVariableByName("steps") == steps
        assert propagator.getPerDofVariableByName("mobile") == [mm.Vec3(1, 1, 1), mm.Vec3(1, 1, 1), mm.Vec3(0, 0, 0)]


@pytest.mark.parametrize("settings, own", [
    ({}, True), ({"propagatorFriction": 5 / unit.picosecond}, True), ({"stepsPerSegment": 4}, True), (None, False)])
def test_own_propagator_is_recognized_by_its_program(settings, own):
    # The package's propagator is recognized by its switch if it has sites, or by its thermostat if
    # it has a friction. Otherwise it contains only its steps.
    if settings is None:
        compound = _compound_of(_langevin(), _masked_leapfrog())
    else:
        if "stepsPerSegment" in settings:
            settings = {**settings, "titrationSites": [_as4_pieces()[2]]}
        compound = createCpHMDIntegrator(vvStepSize=3 * unit.femtosecond, vvConstraintTolerance=1e-7, **settings)
    propagator = compound.getIntegrator(NCMC_INTEGRATOR_INDEX)
    assert hasFreezeMask(propagator)
    assert isOwnPropagator(propagator) is own


@pytest.mark.parametrize("make, reason", [
    (lambda: _compound_of(), "with 0 integrators, but CpHSimulation needs one with two"),
    (lambda: _compound_of(_langevin()), "with 1 integrator, but CpHSimulation"),
    (lambda: _compound_of(_langevin(), _langevin(), _langevin()), "with 3 integrators, but CpHSimulation"),
    (lambda: _compound_of(_langevin(), mm.VerletIntegrator(0.001)), r"a VerletIntegrator\) cannot keep atoms fixed"),
    (lambda: _compound_of(_langevin(), _another_propagator()), r"a CustomIntegrator\) cannot keep atoms fixed")])
def test_unusable_compound_is_refused_and_system_unchanged(make, reason):
    system, topology, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)

    def simulation(integrator):
        return CpHSimulation(topology, system, integrator, [site], pH=7.0, engine=NCMCEngine(freeze="solute"),
                             platform=Platform.getPlatformByName("Reference"),
                             referenceEnergies=ReferenceEnergies({"AS4": 0.0}))

    with pytest.raises(ValueError, match=reason):
        simulation(make())
    assert mm.XmlSerializer.serialize(system) == untouched
    simulation(_langevin())                                  # the same call then works with a valid integrator


def test_user_propagator_runs_without_frozen_atoms():
    # freeze=None needs no mask, also with a topology.
    sim = _on_a_stock_integrator(
        integrator=_compound_of(_langevin(), mm.VerletIntegrator(0.001)),
        engine=NCMCEngine(perturbationSteps=2, propagationSteps=2, freeze=None, rejectionVelocities="reinitialize"))
    for _ in range(8):                                       # a sweep may leave the site unchanged
        sim.titrate()
    assert sim.frozenAtoms == set() and sim.titration.numAttempts > 0


def test_run_syncs_current_state_into_context(dummy_simulation):
    # run() first writes currentState into the Context. The dynamics then use the correct charges,
    # even if an interrupted switch left a global away from its committed value.
    sim = dummy_simulation
    sim.pH = 7.0
    nb, ctx = sim.nonbondedForce, sim.context
    # Desynchronize by setting the state-1 global of site 0 without updating the bookkeeping, so
    # currentState stays 0.
    ctx.setParameter(sim._lambdas.globalName(0, 1), 1.0)
    assert _effective_charge(nb, ctx, 0) == pytest.approx(0.3)       # the context is now in state 1
    # The Context is now in a state that the simulation did not set. A state loaded directly into
    # the Context looks the same. The bookkeeping still takes precedence, and a warning is given.
    with pytest.warns(UserWarning, match="did not set"):
        sim.run(0)                                                   # only synchronizes, with no step and no sweep
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.5)      # state 0 is written into the Context again


def test_run_actually_propagates_dynamics():
    sim = _live_as4_sim(pH=7.0)
    before = (sim.context.getState(getPositions=True)
              .getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    sim.titrationInterval = 20
    sim.run(60)
    after = (sim.context.getState(getPositions=True)
             .getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    assert not np.allclose(before, after)                 # the MD blocks moved the atoms


def test_run_pushes_nonzero_current_state_into_context(dummy_simulation):
    # The synchronization also covers a starting state other than zero. Here the bookkeeping is in
    # state 1 and the Context still in state 0, which must be reconciled before the dynamics.
    sim = dummy_simulation
    sim.pH = 7.0
    nb, ctx = sim.nonbondedForce, sim.context
    sim.titrationSites[0].currentState = 1                        # desynchronize, only the bookkeeping changes
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.5)    # Context still in state 0
    sim.run(0)
    assert _effective_charge(nb, ctx, 0) == pytest.approx(0.3)     # state 1 written into the Context


def test_reporters_fire_at_md_step_counts():
    # A standard OpenMM reporter in self.reporters fires during the dynamics between the sweeps, at
    # the step count that NCMC restores. This checks the documented integration and that NCMC does
    # not change what reporters see.
    sim = _live_as4_sim(pH=7.0)
    buf = StringIO()
    sim.reporters.append(app.StateDataReporter(buf, 10, step=True))
    sim.titrationInterval = 10
    sim.run(40)

    reported = [int(line) for line in buf.getvalue().splitlines()
                if line and not line.startswith("#")]
    assert reported == [10, 20, 30, 40]


# ---------------------------------------------------------------------------
# A run under a barostat: NPT structural sampling, fixed-volume switches
# ---------------------------------------------------------------------------

def _volume(context):
    a, b, c = context.getState().getPeriodicBoxVectors()
    return (a[0] * b[1] * c[2]).value_in_unit(unit.nanometer ** 3)


class _VolumeRecordingDriver(NCMCDriver):
    """Run switches like an NCMCDriver and record the box volume before and after each one."""

    def __post_init__(self):
        super().__post_init__()
        self.volumes = []

    def run(self, context, compoundIntegrator, applyAt, arm=None):
        before = _volume(context)
        try:
            return super().run(context, compoundIntegrator, applyAt, arm)
        finally:
            self.volumes.append((before, _volume(context)))


def _npt_as4_sim(pH=7.0, ncmcDriver=None, barostat_frequency=25, box=2.5, n_solvent=60, seed=None):
    """
    Return the live AS4 site, in a periodic box with a MonteCarloBarostat.

    The solvent is a dilute Lennard-Jones gas of HOH residues with one site each. It is far from its
    equilibrium density, so the barostat readily expands the box during the MD part of a run. The
    check that the volume never changes during a switch is therefore meaningful.
    """
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.6 * unit.nanometer)

    top = app.Topology()
    chain = top.addChain(id="A")
    res = top.addResidue("AS4", chain, id="1")
    top.addAtom("OD1", app.element.oxygen, res)
    top.addAtom("HD11", app.element.hydrogen, res)
    for _ in range(2):                                       # OD1, HD11
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    for i in range(n_solvent):
        hoh = top.addResidue("HOH", chain, id=str(i + 2))
        top.addAtom("O", app.element.oxygen, hoh)
        system.addParticle(39.948 * unit.amu)
        nb.addParticle(0.0, 0.34 * unit.nanometer, 0.996 * unit.kilojoule_per_mole)
    system.addForce(nb)

    barostat = mm.MonteCarloBarostat(1.0 * unit.bar, 300 * unit.kelvin, barostat_frequency)
    barostat.setRandomNumberSeed(31)
    system.addForce(barostat)

    site = TitrationSite(
        residueIndex=0, residueName="AS4", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.8, 0.3, 0.5)),
                                    Atom("HD11", 1, NonBondedParams(0.0, 0.3, 0.5))], protonCount=0),
            ProtonationState(atoms=[Atom("OD1", 0, NonBondedParams(-0.5, 0.3, 0.5)),
                                    Atom("HD11", 1, NonBondedParams(0.4, 0.3, 0.5))], protonCount=1),
        ],
    )

    integrator = createCpHMDIntegrator(langevinTemperature=300 * unit.kelvin)
    integrator.getIntegrator(MD_INTEGRATOR_INDEX).setRandomNumberSeed(17)
    sim = CpHSimulation(top, system, integrator, [site],
                        platform=Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0),
                        engine=NCMCEngine(driver=ncmcDriver), seed=seed,
                        referenceEnergies=bundledEnergies())
    sim.pH = pH
    positions = np.empty((system.getNumParticles(), 3))
    positions[0] = [0.0, 0.0, 0.0]
    positions[1] = [0.1, 0.0, 0.0]
    positions[2:] = np.random.default_rng(0).uniform(0.3, box, size=(n_solvent, 3))
    sim.context.setPositions(positions * unit.nanometer)
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, 7)
    return sim, barostat


def test_switch_keeps_volume_fixed_under_barostat():
    # End to end in NPT: the barostat samples the box during the structural MD. Every NCMC switch
    # runs at the volume it started with, and the barostat is left unchanged.
    #
    # The proposals are seeded. A single site with two states may propose no change in every sweep
    # of a short run, which runs no switch and leaves nothing to check.
    driver = _VolumeRecordingDriver(numSegments=4,
                                    propagationKernel=PropagationKernel(stepsPerSegment=10))
    sim, barostat = _npt_as4_sim(ncmcDriver=driver, seed=1234)
    volume_start = _volume(sim.context)

    sim.titrationInterval = 50
    sim.run(200)

    assert driver.volumes                                              # switches really ran
    for before, after in driver.volumes:
        assert after == pytest.approx(before, rel=1e-12)               # the volume is fixed during each switch
    assert _volume(sim.context) != pytest.approx(volume_start, rel=1e-12)   # the barostat acts during MD
    assert barostat.getFrequency() == 25                               # as the user set it


def test_move_statistics_accumulate_during_run():
    sim = _live_as4_sim(pH=7.0, seed=1234)                # fixes the number of attempts
    before = sim.getTitrationStatistics()
    assert before == TitrationStatistics() and math.isnan(before.acceptanceRate)
    sim.titrationInterval = 2
    sim.run(60)

    statistics = sim.getTitrationStatistics()
    assert statistics.numAttempts > 0                      # some moves changed the state
    assert statistics.numAccepted <= statistics.numAttempts == statistics.numSwitches     # without a pre-screen
    assert statistics == TitrationStatistics(sim.titration.numAttempts, sim.titration.numSwitches,
                                             sim.titration.numAccepted)
    assert before == TitrationStatistics()                 # the returned object does not change as the run goes on
    with pytest.raises(dataclasses.FrozenInstanceError):
        statistics.numAttempts = 0                         # writing into it does not reset anything

    sim.resetTitrationStatistics()
    assert sim.getTitrationStatistics() == TitrationStatistics()
    assert statistics.numAttempts > 0


# ---------------------------------------------------------------------------
# The reference energy table and the model pKa values of a simulation
# ---------------------------------------------------------------------------

def _acid_and_histidine(table=None, **settings):
    """Return a simulation with a two-state acid and a three-state histidine, built on six
    particles.

    The acid has the key AS4 and the proton HD11. The histidine has the key HIP and the protons HD1
    and HE2. ``table`` is passed as ``referenceEnergies=``."""
    from protonica.tests.test_restart import _built, _pieces, _sites
    system, topology = _pieces()
    if table is not None:
        settings["referenceEnergies"] = table
    return _built(topology, system, settings.pop("sites", None) or _sites(), **settings)


_TABLE = {"AS4": 1.5, "HIP": {"HD1": -2.0, "HE2": 3.0}}


def test_reference_energies_accept_table_or_file_path(tmp_path):
    table = ReferenceEnergies(_TABLE, forcefield="mine", waterModel="tip3p")
    path = tmp_path / "mine.json"
    table.save(path)
    for given in (table, str(path), path):
        sim = _acid_and_histidine(given)
        assert sim.getReferenceEnergies() == table
        assert isinstance(sim.titration.referenceEnergies, ReferenceEnergies)
        assert sim.getReferenceEnergy("AS4") == 1.5
        assert sim.getReferenceEnergy("HIP", proton="HE2") == 3.0
    # a bundled table is given by its name, as in ReferenceEnergies.load
    bundled = "amber10_tip3p/charge_accumulation.json"
    with pytest.warns(UserWarning, match="whose energies are only valid with a lattice sum"):
        sim = _acid_and_histidine(bundled)
    assert sim.getReferenceEnergies() == ReferenceEnergies.load(bundled)


@pytest.mark.parametrize("given, match", [
    ({"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": 0.0}}},
     r"not a mapping\. Use ReferenceEnergies\.fromDict\(\) for a mapping"),
    ({"AS4": 0.0}, r"ReferenceEnergies\(\{\.\.\.\}\) for a mapping from residues to energies"),
    (1.5, "must be a ReferenceEnergies, the path of a file or None, got float"),
    ([("AS4", 0.0)], "must be a ReferenceEnergies, the path of a file or None, got list"),
])
def test_wrong_type_of_reference_energies_is_refused(given, match):
    from protonica.tests.test_restart import _pieces, _sites
    system, topology = _pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(TypeError, match=match):
        CpHSimulation(topology, system, createCpHMDIntegrator(), _sites(),
                      platform=Platform.getPlatformByName("Reference"), referenceEnergies=given)
    assert mm.XmlSerializer.serialize(system) == untouched


def test_missing_reference_energy_file_is_refused(tmp_path):
    from protonica.tests.test_restart import _pieces, _sites
    system, topology = _pieces()
    untouched = mm.XmlSerializer.serialize(system)
    for given, match in ((tmp_path / "none.json", "none.json"),
                         ("no_such_folder/none.json", r"no file 'no_such_folder/none\.json'")):
        with pytest.raises(FileNotFoundError, match=match):
            CpHSimulation(topology, system, createCpHMDIntegrator(), _sites(),
                          platform=Platform.getPlatformByName("Reference"), referenceEnergies=given)
        assert mm.XmlSerializer.serialize(system) == untouched


def test_reference_energy_file_in_wrong_unit_is_refused(tmp_path):
    # The acceptance adds energies in kJ/mol, so a file that declares another unit is rejected.
    import json
    from protonica.tests.test_restart import _pieces, _sites
    path = tmp_path / "kcal.json"
    path.write_text(json.dumps({"metadata": {"units": "kcal/mol"}, "residues": {"AS4": {"default": 0.4}}}))
    system, topology = _pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(ValueError, match="have the unit 'kcal/mol', but the acceptance needs 'kJ/mol'"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), _sites(),
                      platform=Platform.getPlatformByName("Reference"), referenceEnergies=path)
    assert mm.XmlSerializer.serialize(system) == untouched


# ---------------------------------------------------------------------------
# The table that a simulation finds by itself, and the warnings about a table that is passed to it
# ---------------------------------------------------------------------------

_BUNDLED = "amber10_tip3p/charge_accumulation.json"


def _in_water(res="CYS", **water):
    """Return a model compound of the shipped force field with one water molecule next to it.

    The water is TIP3P unless ``water`` says otherwise. Returns the topology, the System and the
    sites of a simulation."""
    from protonica.tests.test_hybrid import _vacuum_compound
    from protonica.tests._one_water import addOneWater, underALatticeSum
    system, topology, positions, sites = _vacuum_compound(res)
    addOneWater(topology, underALatticeSum(system), positions, **water)
    return topology, system, sites


def _made(topology, system, sites, kelvin=298.15, **settings):
    return CpHSimulation(topology, system, createCpHMDIntegrator(langevinTemperature=kelvin * unit.kelvin), sites,
                         platform=Platform.getPlatformByName("Reference"), **settings)


def test_table_is_found_by_force_field_water_and_engine(recwarn):
    from protonica.hybrid import HybridGBEngine
    sim = _made(*_in_water())
    found = sim.getReferenceEnergies()
    assert found == ReferenceEnergies.load(_BUNDLED)
    assert (found.forcefield, found.waterModel, found.model) == ("amber10", "tip3p", "charge_accumulation")
    assert NCMCEngine().referenceModel == "charge_accumulation" == sim.engine.referenceModel
    # The engine determines the model of the table. The hybrid engine uses another one.
    engine = HybridGBEngine()
    hybrid = _made(*_in_water(), engine=engine).getReferenceEnergies()
    assert engine.referenceModel == "hybrid_obc1"
    assert hybrid == ReferenceEnergies.load("amber10_tip3p/hybrid_obc1.json") and hybrid != found
    # the water is recognized by its structure, not by its residue name
    assert _made(*_in_water(name="WAT")).getReferenceEnergies() == found
    assert not [w for w in recwarn.list if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("kelvin, told", [
    (298.15, False), (300.0, False), (296.2, False), (296.1, True), (300.2, True), (310.0, True)])
def test_found_table_at_other_temperature_warns(kelvin, told, recwarn):
    # The bundled tables were calibrated at 298.15 K, and there is none for other temperatures.
    # Nothing is reported before the simulation titrates, because a script may heat the system
    # first.
    sim = _made(*_in_water(), kelvin=50.0, pH=7.0)
    assert sim.getReferenceEnergies() == ReferenceEnergies.load(_BUNDLED)
    assert sim.temperature == 50
    # (SciPy also warns about an older NumPy when it is imported.)
    def ours():
        return [w for w in recwarn.list if issubclass(w.category, UserWarning) and "SciPy" not in str(w.message)]

    assert not ours()
    sim.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).setTemperature(kelvin * unit.kelvin)
    warnings.simplefilter("always")
    for _ in range(2):                                       # warned only once, although it titrates again
        sim.run(0)
    warned = ours()
    if not told:
        assert not warned
        return
    assert len(warned) == 1 and warned[0].filename == __file__
    assert str(warned[0].message) == (
        f"The reference energies of this simulation were calibrated at 298.15 K, but this simulation is at "
        f"{kelvin:g} K. They depend on the temperature, but they are used without a correction. To get energies for "
        f"another temperature, use protonica.calibration.calibrateReferenceEnergies(temperature=...) and pass the "
        f"result as referenceEnergies=.")


def test_passed_table_temperature_is_checked_if_recorded(recwarn):
    _made(*_in_water(), kelvin=350.0, pH=7.0, referenceEnergies=ReferenceEnergies({"CYS": 4.0})).run(0)
    table = ReferenceEnergies({"CYS": 4.0}, temperature=300.0 * unit.kelvin)
    _made(*_in_water(), kelvin=302.0, pH=7.0, referenceEnergies=table).run(0)
    sim = _made(*_in_water(), kelvin=350.0, pH=7.0, referenceEnergies=table)
    assert not [w for w in recwarn.list if issubclass(w.category, UserWarning)]
    with pytest.warns(UserWarning, match="were calibrated at 300 K, but this simulation is at 350 K"):
        sim.run(0)


@pytest.mark.parametrize("method, refused", [
    ("NoCutoff", "NoCutoff, the default of createSystem(). Create the System with"), ("CutoffPeriodic", "CutoffPeriodic. Create"),
    ("CutoffNonPeriodic", "CutoffNonPeriodic. Create the System with"), ("Ewald", None), ("PME", None), ("LJPME", None)])
def test_bundled_ncmc_table_requires_lattice_sum(method, refused, recwarn):
    # The energies were calibrated with the uniform background that neutralizes a charged box.
    from protonica.hybrid import HybridGBEngine

    def pieces():
        topology, system, sites = _in_water()
        nonbonded = next(force for force in system.getForces() if isinstance(force, mm.NonbondedForce))
        nonbonded.setNonbondedMethod(getattr(mm.NonbondedForce, method))
        return topology, system, sites

    topology, system, sites = pieces()
    if refused is None:
        assert _made(topology, system, sites).getReferenceEnergies() == ReferenceEnergies.load(_BUNDLED)
    else:
        untouched = mm.XmlSerializer.serialize(system)
        with pytest.raises(ValueError) as raised:
            _made(topology, system, sites)
        assert str(raised.value).startswith(f"The nonbonded method of this System is {refused}")
        assert f"energies for this simulation, {_BUNDLED}, were calibrated with a lattice sum" in str(raised.value)
        assert mm.XmlSerializer.serialize(system) == untouched
    # The hybrid engine decides its moves without the periodic box. A table that does not say what
    # it is for is not checked.
    _made(*pieces(), engine=HybridGBEngine())
    _made(*pieces(), referenceEnergies=ReferenceEnergies({"CYS": 4.0}))
    assert not [w for w in recwarn.list if issubclass(w.category, UserWarning)]
    _made(*pieces(), referenceEnergies=ReferenceEnergies.load(_BUNDLED))
    told = [str(w.message) for w in recwarn.list if issubclass(w.category, UserWarning)]
    assert told == ([] if refused is None else [
        "The table passed as referenceEnergies= does not match this simulation, because it is for the model "
        "'charge_accumulation', whose energies are only valid with a lattice sum (nonbondedMethod=PME), but the "
        f"nonbonded method of this System is {method}. It is used anyway."])


def test_engine_reference_model_cannot_be_changed():
    with pytest.raises(AttributeError, match=r"cannot be changed after it was created\. Create a new"):
        NCMCEngine().referenceModel = "charge_neutralization_K+"
    with pytest.raises(TypeError):
        NCMCEngine(referenceModel="charge_neutralization_K+")


def _by_hand():
    from protonica.tests.test_restart import _pieces, _sites
    system, topology = _pieces()
    return topology, system, _sites()


def _with_sources(*sources):
    """Return the compound in water with the sources of its states replaced, in turn, by
    ``sources``."""
    topology, system, sites = _in_water()
    changeStates(sites[0], source=lambda number: sources[number % len(sources)])
    return topology, system, sites


def _without_topology():
    topology, system, sites = _in_water()
    return None, system, sites


def _without_water():
    from protonica.tests.test_hybrid import _vacuum_compound
    system, topology, _positions, sites = _vacuum_compound("CYS")
    return topology, system, sites


def _under_another_key():
    topology, system, sites = _in_water()
    sites[0].family = "NOVEL"                    # a residue of the shipped file that the table lacks
    return topology, system, sites


_WHERE = (r"\. The bundled tables are amber10_tip3p/charge_accumulation\.json, amber10_tip3p/hybrid_obc1\.json, "
          r"ff19sb_opc/charge_accumulation\.json\. The name of a table contains its force field, its water model and the "
          r"model of its engine\. Pass any other table as referenceEnergies=, either as a ReferenceEnergies or as the path "
          r"of its file\.$")


@pytest.mark.parametrize("pieces, match", [
    (_by_hand, r"no table is bundled for the force field of its titration sites \(states without a record of the "
               r"file they were read from \(AS4, HIP\)\)" + _WHERE),
    (lambda: _with_sources("/somewhere/mine.xml"),
     r"of its titration sites \(states read from /somewhere/mine\.xml, which is not a bundled constant-pH force "
     r"field\)" + _WHERE),
    (lambda: _with_sources("<open file mine.xml>"),
     r"of its titration sites \(states read from <open file mine\.xml>, which is not a bundled constant-pH force "
     r"field\)" + _WHERE),
    (lambda: _with_sources("amber10-constph.xml", "ff19SB-constph.xml"),
     r"of its titration sites \(states read from 2 files \(amber10-constph\.xml, ff19SB-constph\.xml\)\)" + _WHERE),
    (lambda: _with_sources("amber10-constph.xml", None),
     r"of its titration sites \(states without a record of the file they were read from \(CYS\)\)" + _WHERE),
    (lambda: _with_sources("amber10-constph.xml (Lennard-Jones parameters of SH from another file)"),
     r"of its titration sites \(states read from amber10-constph\.xml \(Lennard-Jones parameters of SH from "
     r"another file\), which were changed or extended by something else\)" + _WHERE),
    (_without_topology, r"this simulation, because it has no topology, so its water model is not known" + _WHERE),
    (_without_water, r"this simulation, because its water model is not known \(no water \(no residue of a water's name "
                     r"in the topology\)\)" + _WHERE),
    (lambda: _in_water(hydrogenCharge=0.5),
     r"its water model is not known \(a water of 3 particles with hydrogen charges of 0\.5 and 0\.5 e and an "
     r"oxygen of sigma = 0\.3150752 nm and epsilon = 0\.635968 kJ/mol in the NonbondedForce, which is not one of "
     r"tip3p, tip3pfb, spce, opc3, tip4pew, tip4pfb, opc, tip5p\)" + _WHERE),
    (lambda: _in_water(model="spce"),
     r"this simulation, because none is bundled for the force field amber10, the water spce and the model "
     r"charge_accumulation of its engine \(its name would be amber10_spce/charge_accumulation\.json\)" + _WHERE),
    (_under_another_key,
     r"^The bundled table amber10_tip3p/charge_accumulation\.json has no reference energy for NOVEL:HG, which titrate in this simulation\. It has "
     r"values for AS4, CYS, GL4, HIP, LYS, TYR\. Exclude these residues from the titration, or pass a table that contains them as "
     r"referenceEnergies=\.$"),
], ids=["by hand", "another file", "an open file", "two files", "one state by hand", "another file's LJ",
        "no topology", "no water", "another water", "no table for the three", "a proton without a value"])
def test_missing_table_is_refused_and_system_unchanged(pieces, match):
    # There is no fallback table. The shipped table only applies to amber10 in TIP3P with the NCMC
    # engine.
    topology, system, sites = pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(ValueError, match=match) as raised:
        _made(topology, system, sites)
    assert mm.XmlSerializer.serialize(system) == untouched
    if "has no reference energy" not in str(raised.value):
        assert str(raised.value).startswith("No table of reference energies was found for this simulation, because ")
    # the same simulation with its own table is created without warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _made(topology, system, sites, referenceEnergies=ReferenceEnergies())


def test_simulation_without_sites_has_empty_table():
    topology, system, _sites = _by_hand()
    with pytest.warns(UserWarning, match="no titration site"):
        sim = _made(topology, system, [])
    assert sim.getReferenceEnergies() == ReferenceEnergies()


@pytest.mark.parametrize("labels, told", [
    ({}, None),                                                       # a table without any metadata
    ({"forcefield": "amber10", "waterModel": "tip3p", "model": "charge_accumulation"}, None),
    ({"forcefield": "ff19sb"},
     "it is for the force field 'ff19sb', but the titration sites are from 'amber10'"),
    ({"waterModel": "opc"}, "it is for the water model 'opc', but the water of this system is 'tip3p'"),
    ({"model": "hybrid_obc1"},
     "it is for the model 'hybrid_obc1', but the model of the engine is 'charge_accumulation' "
     "(NCMCEngine.referenceModel)"),
    ({"temperature": 350.0}, None),                                   # (compared when the simulation titrates)
    ({"forcefield": "ff19sb", "waterModel": "opc", "model": "charge_neutralization_K+", "temperature": 277.0},
     "it is for the force field 'ff19sb', but the titration sites are from 'amber10', and it is for the water "
     "model 'opc', but the water of this system is 'tip3p', and it is for the model 'charge_neutralization_K+', but "
     "the model of the engine is 'charge_accumulation' (NCMCEngine.referenceModel)"),
], ids=["no label", "the run's labels", "force field", "water", "model", "temperature", "all"])
def test_passed_table_is_used_and_mismatches_warn(labels, told, recwarn):
    table = ReferenceEnergies({"CYS": 4.0}, **labels)
    sim = _made(*_in_water(), referenceEnergies=table)
    assert sim.getReferenceEnergies() == table              # returned unchanged, whatever its metadata say
    warned = [w for w in recwarn.list if issubclass(w.category, UserWarning)]
    if told is None:
        assert not warned
    else:
        assert len(warned) == 1 and warned[0].filename == __file__          # the warning points to the line that created the simulation
        assert str(warned[0].message) == (
            f"The table passed as referenceEnergies= does not match this simulation, because {told}. It is used "
            f"anyway.")


def test_unknown_run_labels_are_not_checked_against_table(recwarn):
    # Sites built by hand have no force field to compare with, and a system without water has no
    # water model. The model is that of the engine, which is always known.
    table = ReferenceEnergies({"AS4": 1.0, "HIP": 2.0}, forcefield="ff19sb", waterModel="opc")
    _made(*_by_hand(), referenceEnergies=table)
    _made(*_without_water(), referenceEnergies=ReferenceEnergies(waterModel="opc"))
    _made(*_without_topology(), referenceEnergies=ReferenceEnergies(waterModel="opc"))
    assert not [w for w in recwarn.list if issubclass(w.category, UserWarning)]
    with pytest.warns(UserWarning, match="it is for the model 'mine', but the model of the engine is 'charge_accumulation'"):
        _made(*_by_hand(), referenceEnergies=ReferenceEnergies(model="mine"))
    # the bundled table by name, for the states of the shipped force field without water
    _made(*_without_water(), referenceEnergies=_BUNDLED)
    with pytest.warns(UserWarning, match="it is for the force field 'amber10', but the titration sites are from 'ff19sb'"):
        _made(*_with_sources("ff19SB-constph.xml"), referenceEnergies=_BUNDLED)


def test_reference_table_is_copied_in_and_out():
    table = ReferenceEnergies(_TABLE)
    sim = _acid_and_histidine(table)
    table.setReferenceEnergy("AS4", 9.9)                     # changes to the caller's table afterwards
    assert sim.getReferenceEnergy("AS4") == 1.5
    handed = sim.getReferenceEnergies()
    assert handed == ReferenceEnergies(_TABLE) and handed is not sim.getReferenceEnergies()
    handed.setReferenceEnergy("AS4", -7.0)                   # the returned copy
    assert sim.getReferenceEnergy("AS4") == 1.5
    assert sim.getReferenceEnergies() == ReferenceEnergies(_TABLE)


def _bias(sim, site, old, new, pH=7.0):
    """Return the bias of a state change of one site, from the manager's table and pKa values."""
    from protonica.moves import Proposal
    from protonica.titration import protonationBias
    manager = sim.titration
    return protonationBias(Proposal(sites=[site], oldStates=[old], newStates=[new]),
                           manager.titrationData.titrationSites, manager.pKaMap,
                           manager.referenceEnergies._residueTable(), pH,
                           sim._RT()).value_in_unit(unit.kilojoule_per_mole)


def test_set_reference_energy_changes_the_value_the_acceptance_reads():
    sim = _acid_and_histidine(ReferenceEnergies(_TABLE))
    before = _bias(sim, 0, 0, 1)                             # the acid gains a proton, so nu = +1
    sim.setReferenceEnergy("AS4", 11.5)
    assert sim.getReferenceEnergy("AS4") == 11.5
    assert _bias(sim, 0, 0, 1) == pytest.approx(before + 10.0)
    sim.setReferenceEnergy("AS4", 1.0 * unit.kilocalorie_per_mole)   # a quantity with its own unit
    assert sim.getReferenceEnergy("AS4") == pytest.approx(4.184)
    sim.setReferenceEnergy("HIP", -5.0, proton="HD1")        # only one of the two protons
    assert sim.getReferenceEnergies() == ReferenceEnergies(
        {"AS4": 4.184, "HIP": {"HD1": -5.0, "HE2": 3.0}})
    # The default is set by its name, as a file writes it. A value for a single proton is kept
    # beside the default.
    sim.setReferenceEnergy("AS4", 2.0, proton="default")
    sim.setReferenceEnergy("AS4", 6.0, proton="HD11")
    assert sim.getReferenceEnergy("AS4") == 2.0 and sim.getReferenceEnergy("AS4", proton="HD11") == 6.0
    assert _bias(sim, 0, 0, 1) == pytest.approx(before + 6.0 - 1.5)   # the proton's own value is used


@pytest.mark.parametrize("arguments, error, match", [
    (("ASP", 1.0), ValueError, r"No titration site of this simulation has the key 'ASP'\. The keys of its sites are AS4, HIP"),
    (("AS4", 1.0, "HD2"), ValueError, r"'HD2' is not a titratable proton of AS4\. Its titratable protons are HD11"),
    (("AS4", 1.0, "OD1"), ValueError, "'OD1' is not a titratable proton of AS4"),
    (("HIP", 1.0), ValueError, r"Every titratable proton of HIP \(HD1, HE2\) has its own reference energy"),
    (("HIP", 1.0, "default"), ValueError, "has its own reference energy"),
    (("AS4", float("nan")), ValueError, "must be finite"),
    (("AS4", "1.0"), TypeError, "energy"),
    (("AS4", 300 * unit.kelvin), TypeError, "energy"),
])
def test_set_reference_energy_refuses_unusable_arguments(arguments, error, match):
    sim = _acid_and_histidine(ReferenceEnergies(_TABLE))
    residue, energy, *proton = arguments
    with pytest.raises(error, match=match):
        sim.setReferenceEnergy(residue, energy, *proton)
    assert sim.getReferenceEnergies() == ReferenceEnergies(_TABLE)      # and nothing was changed


def test_default_is_set_while_a_proton_has_no_value():
    # A calibration starts from an empty table. Setting the histidine default is refused only when
    # both protons already have their own values.
    sim = _acid_and_histidine(ReferenceEnergies({"AS4": 0.0, "HIP": {"HD1": 1.0}}))
    sim.setReferenceEnergy("HIP", 4.0)
    assert sim.getReferenceEnergy("HIP", proton="HE2") == 4.0 and sim.getReferenceEnergy("HIP", proton="HD1") == 1.0
    blank = _acid_and_histidine(ReferenceEnergies())
    blank.setReferenceEnergy("HIP", 2.5)
    assert blank.getReferenceEnergies() == ReferenceEnergies({"HIP": 2.5})


def test_sites_sharing_a_key_may_have_different_protons():
    # A value applies to every site with its key, so the proton of any of these sites can be named.
    from protonica.tests.test_restart import _sites
    sites = _sites()
    for site in sites:
        site.family = "MINE"
    sim = _acid_and_histidine(ReferenceEnergies(), sites=sites)
    for proton, energy in (("HD11", 1.0), ("HD1", 2.0), ("HE2", 3.0)):
        sim.setReferenceEnergy("MINE", energy, proton=proton)
    assert sim.getReferenceEnergies() == ReferenceEnergies({"MINE": {"HD11": 1.0, "HD1": 2.0, "HE2": 3.0}})
    with pytest.raises(ValueError, match=r"Every titratable proton of MINE \(HD1, HD11, HE2\) has its own reference energy"):
        sim.setReferenceEnergy("MINE", 4.0)


def test_reference_pka_getters_match_acceptance():
    sim = _acid_and_histidine(ReferenceEnergies(_TABLE))
    values = sim.getReferencePKas()
    assert values["AS4"] == {"default": 4.0} and values["HIP"] == {"HD1": 6.5, "HE2": 7.1}
    assert set(values) >= {"AS4", "GL4", "HIP", "LYS", "TYR", "CYS", "NTERM", "CTERM"}
    assert sim.getReferencePKa("AS4") == 4.0
    assert sim.getReferencePKa("AS4", proton="HD11") == 4.0          # a proton without its own value uses the default
    assert sim.getReferencePKa("HIP", proton="HE2") == 7.1
    with pytest.raises(KeyError, match="no pKa for residue 'ASP'"):
        sim.getReferencePKa("ASP")
    with pytest.raises(KeyError, match=r"no default pKa \(it has values for HD1, HE2\), so the name of the proton is needed"):
        sim.getReferencePKa("HIP")
    with pytest.raises(KeyError, match="no pKa for proton 'HZ1' and no default"):
        sim.getReferencePKa("HIP", proton="HZ1")
    values["AS4"]["default"] = 12.0                                  # a copy, so the values in the simulation do not change
    del values["HIP"]
    assert sim.getReferencePKa("AS4") == 4.0 and sim.getReferencePKas()["HIP"] == {"HD1": 6.5, "HE2": 7.1}


def test_set_reference_pka_changes_the_value_the_acceptance_reads():
    sim = _acid_and_histidine(ReferenceEnergies(_TABLE))
    rt = sim._RT().value_in_unit(unit.kilojoule_per_mole)
    before = _bias(sim, 0, 0, 1)
    sim.setReferencePKa("AS4", 5.0)                                  # was 4.0: nu ln10 RT (pH - pKa)
    assert sim.getReferencePKa("AS4") == 5.0 and sim.getReferencePKas()["AS4"] == {"default": 5.0}
    assert _bias(sim, 0, 0, 1) == pytest.approx(before - math.log(10) * rt)
    assert sim.titration.pKaMap["residues"]["AS4"] == {"default": 5.0}   # the manager's own dict
    other = _acid_and_histidine(ReferenceEnergies(_TABLE))
    assert other.getReferencePKa("AS4") == 4.0                       # each simulation has its own


def test_new_reference_values_control_later_moves():
    # These are not the values that the simulation was created with. Each value is set so far to one
    # side that moves to one form are never accepted and moves to the other are always accepted.
    sim = _live_as4_sim(pH=7.0, seed=11)
    site, = sim.titrationSites

    def protons():
        for _ in range(40):
            sim.titrate()
        return site.protonationStates[site.currentState].protonCount
    for pKa, held in ((90.0, 1), (-90.0, 0), (90.0, 1)):
        sim.setReferencePKa("AS4", pKa)
        assert protons() == held, pKa
    sim.setReferencePKa("AS4", 7.0)
    for energy, held in ((900.0, 0), (-900.0, 1), (900.0, 0)):       # + nu dG_ref: with a high value the proton is not taken up
        sim.setReferenceEnergy("AS4", energy)
        assert protons() == held, energy


def _macrostates(sim, site):
    return [state.macrostate for state in sim.titrationSites[site].protonationStates]


def test_changing_pka_keeps_grouping_without_warning(recwarn):
    # The histidine values of the guide, where Amber assigns them the other way round, and then two
    # equal values. In both cases the three forms stay separate.
    sim = _acid_and_histidine(ReferenceEnergies(_TABLE))
    grouping = [("HD1", "HE2"), ("HD1",), ("HE2",)]
    assert _macrostates(sim, 1) == grouping
    sim.setReferencePKa("HIP", 7.1, proton="HD1")
    sim.setReferencePKa("HIP", 6.5, proton="HE2")
    assert sim.getReferencePKas()["HIP"] == {"HD1": 7.1, "HE2": 6.5} and _macrostates(sim, 1) == grouping
    sim.setReferencePKa("HIP", 6.5, proton="HD1")
    assert _macrostates(sim, 1) == grouping
    assert not recwarn.list


def test_first_pka_regroups_states_into_channels():
    from protonica.tests.test_restart import _sites
    sites = _sites()
    sites[1].family = "TWO"                                  # a custom residue without a pKa
    sim = _acid_and_histidine(ReferenceEnergies({"AS4": 0.0}), sites=sites)
    assert "TWO" not in sim.getReferencePKas() and _macrostates(sim, 1) == [None, None, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # the first pKa of a residue gives no warning
        sim.setReferencePKa("TWO", 6.0)
    # one channel for both protons: the two singly protonated states are one form
    assert _macrostates(sim, 1) == [("default", "default"), ("default",), ("default",)]
    with pytest.warns(UserWarning, match="proton HD1 of TWO used the default pKa of the residue and now has its own value") as caught:
        sim.setReferencePKa("TWO", 6.5, proton="HD1")
    assert caught[0].filename == __file__                    # the warning points to the caller's line
    assert _macrostates(sim, 1) == [("HD1", "default"), ("HD1",), ("default",)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # changing a value gives no warning
        sim.setReferencePKa("TWO", 6.7, proton="HD1")
        assert _macrostates(sim, 1) == [("HD1", "default"), ("HD1",), ("default",)]
        sim.setReferencePKa("TWO", 7.1, proton="HE2")        # no warning for an entry that does not split a form
    assert _macrostates(sim, 1) == [("HD1", "HE2"), ("HD1",), ("HE2",)]
    assert sim.getReferencePKas()["TWO"] == {"default": 6.0, "HD1": 6.7, "HE2": 7.1}
    assert _macrostates(sim, 0) == [(), ("default",)]         # the other site is unchanged


def _held_at_the_pKa(sim, site=0):
    """Return the fraction of time a residue holds its proton at pH = pKa, if all forms have one
    energy.

    This is the fraction of its forms that carry the proton, with each form weighted equally."""
    from protonica.moves import _macrostate_groups
    states = sim.titrationSites[site].protonationStates
    forms = [states[group[0]].protonCount for group in _macrostate_groups(sim.titrationSites[site]).values()]
    return sum(forms) / len(forms)


def test_own_pka_splits_proton_placements_into_forms():
    # A carboxylic acid of a custom force field, whose pKa is not in the package. The error of the
    # first move explains how to set one. It also warns about setting the value separately for each
    # of the four proton positions. That would create four forms of the acid, and it would then hold
    # its proton 4/5 of the time at pH = pKa.
    topology, system, sites = _in_water("AS4")
    sites[0].family = "MINE"
    sim = _made(topology, system, sites, referenceEnergies=ReferenceEnergies({"MINE": 0.0}))
    protonated = next(k for k, state in enumerate(sites[0].protonationStates) if state.protonCount == 1)
    deprotonated = next(k for k, state in enumerate(sites[0].protonationStates) if state.protonCount == 0)
    with pytest.raises(ValueError, match=r"^There is no pKa for MINE:HD\d\d\. simulation\.setReferencePKa\('MINE', "
                                         r"pKa\) sets the pKa of the residue, which applies to every titratable "
                                         r"proton without its own value\. With proton='HD\d\d', the value applies to "
                                         r"this proton only, and the states that contain it become a separate form\. "
                                         r"This is correct for .* histidine\. It is wrong for the different "
                                         r"positions of one proton, as in a carboxylic acid\.$"):
        _bias(sim, 0, deprotonated, protonated)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim.setReferencePKa("MINE", 4.0)
    _bias(sim, 0, deprotonated, protonated)
    assert _held_at_the_pKa(sim) == 1 / 2
    with pytest.warns(UserWarning, match=r"a separate form with its own weight in.*The titration curve of MINE therefore changes, even if the new "
                                         r"value is equal to the default\. For example, if one of the four proton positions of.*own pKa, the acid "
                                         r"is protonated 2/3 of the time at pH = pKa, and not 1/2\."):
        sim.setReferencePKa("MINE", 4.0, proton="HD21")      # the same value
    assert _held_at_the_pKa(sim) == 2 / 3


def test_pka_for_only_proton_does_not_warn():
    # The residue has two forms before and after, so only the value changes.
    sim = _made(*_in_water("CYS"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim.setReferencePKa("CYS", 8.0, proton="HG")
    assert sim.getReferencePKa("CYS", proton="HG") == 8.0 and _held_at_the_pKa(sim) == 1 / 2


def test_first_pka_without_default_does_not_warn():
    from protonica.tests.test_restart import _sites
    sites = _sites()
    sites[0].family = "MINE"
    sim = _acid_and_histidine(ReferenceEnergies({"HIP": {"HD1": 0.0, "HE2": 0.0}}), sites=sites)
    assert _macrostates(sim, 0) == [None, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # there is no default that it could leave
        sim.setReferencePKa("MINE", 4.2, proton="HD11")
    assert sim.getReferencePKas()["MINE"] == {"HD11": 4.2}
    assert _macrostates(sim, 0) == [(), ("HD11",)]
    # The same holds when the pKa splits one form into two. A residue with two protons gets the pKa
    # of one proton and then that of the other, either by its name or as the default.
    for other, key in (({"proton": "HE2"}, "HE2"), ({}, "default")):
        sites = _sites()
        sites[1].family = "TWO"
        sim = _acid_and_histidine(ReferenceEnergies({"AS4": 0.0}), sites=sites)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sim.setReferencePKa("TWO", 6.5, proton="HD1")
            sim.setReferencePKa("TWO", 7.1, **other)
        assert _macrostates(sim, 1) == [tuple(sorted(("HD1", key))), ("HD1",), (key,)]


@pytest.mark.parametrize("arguments, error, match", [
    (("ASP", 4.0), ValueError, "No titration site of this simulation has the key 'ASP'"),
    (("AS4", 4.0, "HD2"), ValueError, "'HD2' is not a titratable proton of AS4"),
    (("HIP", 6.8), ValueError, r"Every titratable proton of HIP \(HD1, HE2\) has its own"),
    (("AS4", float("inf")), ValueError, "The pKa must be a finite number"),
    (("AS4", "4.0"), TypeError, r"The pKa must be a number, not '4\.0'"),
    (("AS4", True), TypeError, "The pKa must be a number, not True"),
    (("AS4", None), TypeError, "The pKa must be a number, not None"),
])
def test_set_reference_pka_refuses_unusable_arguments(arguments, error, match):
    sim = _acid_and_histidine(ReferenceEnergies(_TABLE))
    before = sim.getReferencePKas()
    residue, pKa, *proton = arguments
    with pytest.raises(error, match=match):
        sim.setReferencePKa(residue, pKa, *proton)
    assert sim.getReferencePKas() == before
    assert _macrostates(sim, 1) == [("HD1", "HE2"), ("HD1",), ("HE2",)]


def test_missing_value_error_names_the_setter():
    from protonica.tests.test_restart import _sites
    sites = _sites()
    sites[0].family = "MINE"
    sim = _acid_and_histidine(ReferenceEnergies({"HIP": {"HD1": 0.0, "HE2": 0.0}}), sites=sites)
    with pytest.raises(ValueError, match=r"no pKa for MINE:HD11\. simulation\.setReferencePKa\('MINE', pKa\) sets the pKa of the residue"):
        _bias(sim, 0, 0, 1)
    sim.setReferencePKa("MINE", 4.2)
    with pytest.raises(ValueError, match=r"^There is no reference energy for MINE:HD11\. Pass a table that contains "
                                         r"it as referenceEnergies=, or set the value with "
                                         r"simulation\.setReferenceEnergy\('MINE', energy\)\. The value applies to "
                                         r"every titratable proton without its own value, or only to this one with "
                                         r"proton='HD11'\.$"):
        _bias(sim, 0, 0, 1)
    sim.setReferenceEnergy("MINE", 3.0)
    rt = sim._RT().value_in_unit(unit.kilojoule_per_mole)
    assert _bias(sim, 0, 0, 1) == pytest.approx(math.log(10) * rt * (7.0 - 4.2) + 3.0)

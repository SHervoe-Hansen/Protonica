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


def test_setProtonationStateVector(dummy_simulation):
    sim = dummy_simulation
    nb, ctx = sim.nonbondedForce, sim.context

    # Construction registers offsets (base := reference state 0) and pushes the current state, so
    # the context starts effectively in state 0: (-0.5, 0.5).
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.5)
    assert _effective_charge(nb, ctx, 1) == pytest.approx(0.5)

    # Switch site 0 to state index 1
    sim.protonation.setStateVector([1])

    assert _effective_charge(nb, ctx, 0) == pytest.approx(0.3)
    assert _effective_charge(nb, ctx, 1) == pytest.approx(-0.3)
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


def test_a_move_set_that_pairs_is_refused_where_nothing_is_held_fixed(dummy_system, dummy_titration_sites):
    # With freeze=None the titrating hydrogens move during the switch, so the MoveSet's
    # neighbor graph -- and with it a transfer's pairing probability -- differs between the
    # forward and reverse moves. The DEFAULT engine holds nothing, so asking for transfers and no more
    # is the easy way to get it wrong, and it must fail at construction, not silently sample the wrong ensemble.
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    for engine in (None, NCMCEngine(), NCMCEngine(freeze=None)):
        with pytest.raises(ValueError, match=r"pairProbability=0\.25.*give an engine with freeze='titratable'"):
            CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform=platform,
                          engine=engine, moveSet=MoveSet(pairProbability=0.25))


def test_freeze_none_allowed_for_a_pure_single_site_titration(dummy_system,
                                                              dummy_titration_sites):
    # With no transfers there is no geometry-dependent proposal left, so nothing is frozen and
    # the whole system relaxes around the changing charges.
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform=platform,
                        engine=NCMCEngine(freeze=None), moveSet=MoveSet(pairProbability=0.0),
                        referenceEnergies=ReferenceEnergies())
    assert sim.engine.freeze is None
    assert not sim.frozenAtoms                            # nothing pinned


def test_freeze_none_rejects_a_transfer_proposed_at_run_time(dummy_system,
                                                             dummy_titration_sites):
    # The build-time check reads only the move set it was handed, so it cannot see a
    # pairProbability raised afterwards, or a move set of the caller's own that pairs by some
    # other rule. The guarantee is on the proposals themselves, every sweep.
    from protonica.moves import Proposal

    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform=platform,
                        engine=NCMCEngine(freeze=None), moveSet=MoveSet(pairProbability=0.0),
                        referenceEnergies=ReferenceEnergies())
    sim.titration.moveSet.pairProbability = 0.25        # the hole a build-time check leaves

    single = Proposal(sites=[0], oldStates=[0], newStates=[0])
    sim.titration._checkProposalsAgainstFreeze([single])   # single-site reads no geometry
    pair = Proposal(sites=[0, 1], oldStates=[0, 0], newStates=[0, 0])
    with pytest.raises(ValueError, match="freeze=None") as refused:
        sim.titration._checkProposalsAgainstFreeze([single, pair])
    # The way out is said for whichever engine the simulation has: both take freeze='titratable'.
    assert "an engine that has freeze='titratable'" in str(refused.value)
    assert "NCMCEngine" not in str(refused.value)


def test_freeze_titratable_still_allows_transfers(dummy_system, dummy_titration_sites):
    # The guard must key on freeze=None alone: 'titratable' pins the residues hosting a site, so
    # the neighbor graph is invariant and pairing stays legal.
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform=platform,
                  engine=NCMCEngine(freeze="titratable"), moveSet=MoveSet(pairProbability=0.25),
                  referenceEnergies=ReferenceEnergies())


def test_invalid_freeze_token_rejected_without_topology(dummy_system, dummy_titration_sites):
    # An unknown freeze token must be rejected the same way with or without a topology; the
    # topology-less path previously accepted anything other than None and silently froze nothing.
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    with pytest.raises(ValueError):
        CpHSimulation(None, dummy_system, integrator, dummy_titration_sites, platform=platform,
                      engine=NCMCEngine(freeze="protein"))


def test_buildLogHeader_metadata_topology_less(dummy_simulation):
    # The header is built from the sites, with a topology-less fallback (empty chain, residue index
    # as resSeq). Pin the metadata and the per-site residue entries.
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
        assert entry["chain"] == ""                          # topology-less fallback
        assert entry["resSeq"] == site.residueIndex
        assert entry["possible_states"] == list(range(site.getNumStates()))


def test_freeze_solute_masks_non_water(dummy_system, dummy_titration_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform=platform, engine=NCMCEngine(freeze="solute"),
                        referenceEnergies=ReferenceEnergies())
    assert sim.frozenAtoms == {0, 1, 2}       # ASP + ALA frozen; water (3) relaxes


def test_freeze_titratable_masks_only_titratable_residue(dummy_system, dummy_titration_sites):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform=platform, engine=NCMCEngine(freeze="titratable"),
                        referenceEnergies=ReferenceEnergies())
    assert sim.frozenAtoms == {0, 1}          # only ASP; ALA (2) and water (3) relax


@pytest.mark.parametrize("engine, held", [({}, set()), ({"engine": NCMCEngine(freeze="solute")}, {0, 1, 2})])
def test_nothing_is_held_fixed_by_default(dummy_system, dummy_titration_sites, engine, held):
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform=platform, referenceEnergies=ReferenceEnergies(), **engine)
    assert sim.engine.freeze == ("solute" if held else None)
    assert set(sim.frozenAtoms or ()) == held


def test_freeze_applies_mask_to_the_ncmc_integrator(dummy_system, dummy_titration_sites):
    # End-to-end: the resolved frozen set is actually written onto NCMC integrator index 1. Read it
    # from the simulation, not from the integrator handed in: the propagator that runs the switch is
    # the one CpHSimulation rebuilt for the protocol.
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(_solute_water_topology(), dummy_system, integrator,
                        dummy_titration_sites, platform=platform, engine=NCMCEngine(freeze="solute"),
                        referenceEnergies=ReferenceEnergies())
    mask = sim.compoundIntegrator.getIntegrator(
        NCMC_INTEGRATOR_INDEX).getPerDofVariableByName("mobile")
    for i in range(dummy_system.getNumParticles()):
        want = 0.0 if i in sim.frozenAtoms else 1.0        # frozen -> (0,0,0), mobile -> (1,1,1)
        assert (mask[i].x, mask[i].y, mask[i].z) == (want, want, want)


# ---------------------------------------------------------------------------
# pH handling + construction error branches
# ---------------------------------------------------------------------------

def test_reading_the_pH_before_it_is_set_raises(dummy_simulation):
    with pytest.raises(AttributeError):
        dummy_simulation.pH


def test_the_pH_is_a_keyword_and_a_property(dummy_system, dummy_titration_sites):
    simulation = CpHSimulation(None, dummy_system, createCpHMDIntegrator(), dummy_titration_sites,
                               platform=Platform.getPlatformByName("Reference"), pH=4,
                               referenceEnergies=ReferenceEnergies())
    assert simulation.pH == 4.0 and isinstance(simulation.pH, float)
    simulation.pH = 6.5
    assert simulation.pH == 6.5
    simulation.pH = None                                   # unset again: a run has nothing to fall back on
    with pytest.raises(AttributeError, match="pH has not been set"):
        simulation.titrate()
    assert not hasattr(simulation, "setpH") and not hasattr(simulation, "getpH")


def test_the_pH_roundtrip_and_RT(dummy_simulation):
    dummy_simulation.pH = 6.5
    assert dummy_simulation.pH == 6.5
    rt = dummy_simulation._RT()
    assert rt.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(8.314462618e-3 * 298.15, rel=1e-3)


def test_missing_nonbonded_force_raises(dummy_titration_sites):
    system = mm.System()
    for _ in range(4):
        system.addParticle(1.0)                             # particles but NO NonbondedForce
    with pytest.raises(ValueError, match="No NonbondedForce found in system"):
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
# A live simulation: dynamics and titration sweeps (the verbs have their own file, test_verbs.py)
# ---------------------------------------------------------------------------

def _live_as4_sim(pH=7.0, seed=None):
    """A minimal runnable CpH sim: one AS4 site (2 states) + a water, real topology, on the
    Reference platform -- enough to actually step MD and run titration sweeps."""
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
# The program unrolls the propagation and gives every switching global its own step, so it can only
# be written once the sites and the protocol are known, and neither can be changed once the Context
# exists. CpHSimulation therefore rebuilds the propagator it is handed, before the Context, and the
# caller never has to ask for the on-device switch or keep an integrator in step with a driver.
# ---------------------------------------------------------------------------

def _as4_pieces():
    """The system, topology and site of ``_live_as4_sim``, before the simulation is built."""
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
    # It would move the atom that is held, by an amount that depends on the way the switch went, and
    # the switch would not run backwards. (AllBonds joins a residue to its neighbors in this way.)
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
    """A force besides the NonbondedForce, over the particles of ``dummy_system``, that holds ``charges``."""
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
        force.addPerParticleParameter("radius")           # which no state changes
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
    # The simulation switches the NonbondedForce alone. The other one would stay in the states that the
    # System was built in, and nothing would tell.
    def build(system):
        return CpHSimulation(None, system, createCpHMDIntegrator(), dummy_titration_sites,
                             platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())

    system = copy.deepcopy(dummy_system)
    system.addForce(_forceOfCharges(kind, [0.0, -0.4, 0.0, 0.0]))       # atom 1 is one of the site
    before = mm.XmlSerializer.serialize(system)
    with pytest.raises(NotImplementedError, match=f"a {'NonbondedForce' if kind == 'wells' else kind} that holds.*{advice}"):
        build(system)
    assert mm.XmlSerializer.serialize(system) == before
    dummy_system.addForce(_forceOfCharges(kind, [0.0, 0.0, 0.3, -0.3]))  # and these are not
    build(dummy_system)


def test_cphsimulation_gives_a_plain_integrator_the_on_device_switch():
    # The default path: nothing is passed to createCpHMDIntegrator, and the switch still runs on
    # the device, unrolled for this simulation's propagation length and able to drive its globals.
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


def test_cphsimulation_refuses_an_odd_propagation_count_under_the_symmetric_order():
    # Half the steps go before the perturbation and half after, so the count must be even; the
    # shortcut argument is checked where the driver is built, before any Context exists.
    system, top, site = _as4_pieces()
    with pytest.raises(ValueError, match="odd"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site],
                      platform=Platform.getPlatformByName("Reference"),
                      engine=NCMCEngine(propagationSteps=5), moveSet=MoveSet(pairProbability=0.0))


def test_cphsimulation_rebuild_preserves_the_integrator_settings():
    # The rebuilt compound is configured from readbacks of the one handed in, so every setting the
    # caller chose survives the substitution.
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


def test_cphsimulation_takes_a_stock_langevin_integrator():
    # The integrator is built as in any OpenMM script; the simulation puts it into a compound with
    # the propagator of the switches, which takes every one of its settings over.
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


def test_a_stock_integrator_runs_what_the_factorys_compound_runs():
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


def test_a_stock_integrator_runs_its_switches_at_its_own_step_and_the_factory_at_vvStepSize():
    # The two routes agree at 2 fs, the factory's default for both steps, and nowhere else unless
    # vvStepSize is passed: a stock integrator has one step, for the dynamics and the switches.
    def steps(integrator):
        system, top, site = _as4_pieces()
        sim = CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName("Reference"),
                            moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
        assert (sim.integrator is sim.compoundIntegrator) == isinstance(integrator, mm.CompoundIntegrator)
        sim.pH = 7.0
        sim.run(0)                                           # (which looks at the integrators again)
        return tuple(sim.compoundIntegrator.getIntegrator(i).getStepSize().value_in_unit(unit.femtosecond)
                     for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX))

    four = 4 * unit.femtosecond
    assert steps(mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, four)) == (4.0, 4.0)
    assert steps(createCpHMDIntegrator(langevinStepSize=four)) == (4.0, 2.0)
    assert steps(createCpHMDIntegrator(langevinStepSize=four, vvStepSize=four)) == (4.0, 4.0)


def test_a_stock_integrator_is_taken_by_keyword_and_by_the_hybrid_engine():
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
    """A simulation of the AS4 pieces, ready to run, on a stock integrator."""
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
def test_what_a_script_sets_on_its_integrator_is_in_force(verb):
    # As in OpenMM: a script heats its system, or raises the step, between two calls or from a reporter.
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
            sim.runForClockTime(1e-9)                        # hours: one block
        expected = [heater.set]
        assert heater.kelvin == 320.0
    assert [tuple(found) for found in seen] == expected
    # It is the integrator that the dynamics run with, and what the log and the seeds are read from.
    kelvin = expected[-1][-1].value_in_unit(unit.kelvin)
    assert compound.getIntegrator(MD_INTEGRATOR_INDEX).getTemperature() == kelvin * unit.kelvin
    assert sim.temperature == kelvin and type(sim.temperature) is float
    assert sim._buildLogHeader("s", 0.0)["temperature_K"] == kelvin
    before = sim.currentStep
    integrator.step(3)
    assert sim.currentStep == before + 3
    with pytest.raises(AttributeError, match=r"changed there: integrator\.setTemperature\(temperature\)"):
        sim.temperature = 300 * unit.kelvin


def test_the_relaxation_of_the_hybrid_engine_follows_the_thermostat():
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
    sim.integrator.setTemperature(302 * unit.kelvin)         # within what counts as the same temperature
    sim.titrate()
    assert thermostat(propagator) == [7.0, kT(302.0)]
    # The screening of the salt is written into the GB model, for the temperature it was made at.
    sim.integrator.setTemperature(302.1 * unit.kelvin)
    with pytest.raises(RuntimeError, match=r"The integrator is at 302\.1 K, and the salt of the hybrid engine's "
                                           r"Generalized Born model screens as at 300 K"):
        sim.titrate()
    sim, propagator = build(salt=0.1, temperature=290 * unit.kelvin)       # the table's temperature is not asked
    with pytest.warns(UserWarning, match="The reference energies of this simulation were"):
        sim.titrate()
    sim, propagator = build(salt=0.0)                        # nothing is written into it without salt
    sim.integrator.setTemperature(350 * unit.kelvin)
    sim.titrate()
    assert thermostat(propagator) == [1.0, kT(350.0)]


def test_changed_force_groups_are_refused_when_the_simulation_titrates():
    # The program of the switch integrates, and measures its work in, the groups it was made for.
    sim = _on_a_stock_integrator()
    sim.integrator.setIntegrationForceGroups({0})
    sim.step(2)                                              # the dynamics run with what is set
    changed = pytest.raises(RuntimeError, match="The force groups of the integrator were changed after")
    with changed:
        sim.titrate()
    sim.compoundIntegrator.setIntegrationForceGroups(1)      # of both integrators
    with changed:
        sim.titrate()
    sim.integrator.setIntegrationForceGroups(-1)             # every group, as it was: the switches' are not yet
    with changed:
        sim.titrate()
    sim.compoundIntegrator.setIntegrationForceGroups(-1)
    for _ in range(8):
        sim.titrate()
    assert sim.titration.numAttempts > 0                     # and so after moves were made
    sim.integrator.setIntegrationForceGroups({0})
    with changed:
        sim.titrate()


def test_an_integrator_serves_one_simulation():
    import copy
    import gc
    refused = r"The integrator is that of another simulation, or of one that is gone or could not be made"
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)

    def refuses(integrator):
        with pytest.raises(ValueError, match=f"{refused}: .* Make a new {type(integrator).__name__} for this one"):
            CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName("Reference"),
                          referenceEnergies=ReferenceEnergies())
        assert mm.XmlSerializer.serialize(system) == untouched

    first = _on_a_stock_integrator()
    integrator = first.integrator
    refuses(integrator)
    copied = copy.deepcopy(integrator)                       # a copy is an integrator of its own
    del first
    gc.collect()
    refuses(integrator)                                      # whether or not the simulation is still there
    assert _on_a_stock_integrator(integrator=copied).integrator is copied
    # One that a plain Simulation has, one that a compound has, and one whose simulation could not be made.
    plain = app.Simulation(top, system, mm.LangevinMiddleIntegrator(300, 1, 0.002), Platform.getPlatformByName("Reference"))
    refuses(plain.integrator)
    compound = mm.CompoundIntegrator()
    compound.addIntegrator(mm.LangevinMiddleIntegrator(300, 1, 0.002))
    refuses(compound.getIntegrator(0))
    # A compound that the caller assembled is used itself; of one that this package made, a new one is made.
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
    # What is refused before there is a Context of the System leaves the integrator as it was, a wrong property too.
    integrator = mm.LangevinMiddleIntegrator(300, 1, 0.002)
    with pytest.raises(mm.OpenMMException, match="(?i)property"):
        _on_a_stock_integrator(integrator=integrator, platformProperties={"NoSuchProperty": "1"})
    assert _on_a_stock_integrator(integrator=integrator).integrator is integrator
    # One whose plain Simulation is gone looks free, until OpenMM is to make the Context. (OpenMM knows the old one by
    # its place in memory, and takes a new one in the same place for it. So another is put there.)
    used, place = plain.integrator, int(plain.context.this)
    del plain
    gc.collect()
    particle, contexts = mm.System(), []
    particle.addParticle(1.0)
    while place not in [int(context.this) for context in contexts] and len(contexts) < 100:
        contexts.append(mm.Context(particle, mm.VerletIntegrator(0.001), Platform.getPlatformByName("Reference")))
    with pytest.raises(ValueError, match=r"The integrator was that of a simulation that is gone, .* anew, the integrator and the System"):
        _on_a_stock_integrator(integrator=used)


def test_the_scripts_integrator_outlives_its_simulation():
    # OpenMM gives an integrator over to the compound that it is put into, and deletes the two together.
    import gc
    import weakref
    integrator = mm.LangevinMiddleIntegrator(310 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond)
    sim = _on_a_stock_integrator(integrator=integrator)
    sim.run(2)
    compound = weakref.ref(sim.compoundIntegrator)
    del sim
    gc.collect()
    assert compound() is not None                            # kept for the integrator
    assert integrator.getTemperature() == 310 * unit.kelvin
    integrator.setTemperature(320 * unit.kelvin)
    with pytest.raises(mm.OpenMMException, match="not bound to a context"):
        integrator.step(1)
    del integrator
    gc.collect()
    assert compound() is None                                # and gone with it


def test_the_scripts_integrator_is_there_after_a_reload_and_in_an_exit_function():
    # In a process of its own whose freed memory is overwritten (MALLOC_PERTURB_, with glibc): an integrator
    # that is gone reads as nonsense there, and not as the numbers that it had.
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


def test_a_copy_of_an_integrator_does_not_hand_the_seed_of_its_run_on():
    # A seed that was derived is told from one that the script set: two runs from one seed of the
    # dynamics would add the same noise.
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
    # One that the script set is the script's to repeat, whatever its sign.
    for seed in (5, -5, -2**30):
        integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond)
        integrator.setRandomNumberSeed(seed)
        assert seeds(_on_a_stock_integrator(integrator=copy.deepcopy(integrator))) == [seed, seed]
    # So for a thermostat and a barostat that were in a run, and for those that a script set a seed on.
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


def test_titration_sites_serve_one_simulation():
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
    refused = (r"The titration site AS4 \(residue index 0\) is one of a simulation that was made before, whose moves change "
               r"its state\. Every simulation takes sites of its own: modeller\.getTitrationSites\(\) makes new ones")
    with pytest.raises(Exception, match="(?i)property"):     # a simulation that is not made takes none
        build([site], platformProperties={"NoSuchProperty": "1"})
    first = build([site])
    with pytest.raises(ValueError, match=refused):
        build([site])
    # A copy is a site of its own, a shallow one as well: its states are the same, and no simulation changes them.
    states, twin = list(site.protonationStates), copy.copy(site)
    second = build([twin])
    second.setProtonationState(twin, 1)
    assert site.currentState == 0 and all(a is b for a, b in zip(site.protonationStates, states))
    build(copy.deepcopy([site]))
    del first, second, twin
    gc.collect()
    with pytest.raises(ValueError, match=refused):           # in the states that the one before left them in
        build([site])
    del site
    gc.collect()
    assert len(_TAKEN) == there                              # nothing is kept of sites that are gone


def test_a_simulation_without_a_titration_site_says_so():
    topology, system, _sites = _by_hand()
    with pytest.warns(UserWarning, match="is given no titration site, so its sweeps change nothing") as warned:
        sim = _made(topology, system, [], pH=7.0, titrationInterval=1)
    assert len(warned) == 1 and warned[0].filename == __file__
    sim.context.setPositions([mm.Vec3(0.3 * i, 0, 0) for i in range(system.getNumParticles())])
    sim.run(2)
    assert sim.getProtonationStates() == [] and sim.currentStep == 2


def test_a_simulation_on_a_stock_integrator_saves_and_loads_like_any_other(tmp_path):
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
def test_a_ph_that_is_not_a_number_is_refused_before_the_system_is_touched(pH):
    # float() alone would take "7" and True, and let through a pH that is not a number at all,
    # under which a run accepts nothing and says nothing.
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises((TypeError, ValueError), match="pH has to be a (finite )?number"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                      moveSet=MoveSet(pairProbability=0.0), pH=pH)
    assert mm.XmlSerializer.serialize(system) == untouched
    # ... so the same pieces still build, and the same refusal meets an assignment.
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0), pH=7, referenceEnergies=ReferenceEnergies())
    with pytest.raises((TypeError, ValueError), match="pH has to be a (finite )?number"):
        sim.pH = pH
    assert sim.pH == 7.0
    sim.pH = np.float64(3.5)                               # what is a number is taken
    assert sim.pH == 3.5 and type(sim.pH) is float


def test_the_seed_and_the_generator_cannot_be_assigned():
    # The moves hold the generator: another one assigned to the simulation would decide the
    # acceptance while the old one went on seeding the velocity redraws. And a seed assigned
    # afterwards would seed nothing.
    sim = _seeded_as4_sim({}, seed=4, engine=NCMCEngine(rejectionVelocities="reinitialize"))
    generator = sim.random
    for name, value in (("random", random.Random(1)), ("seed", 5)):
        with pytest.raises(AttributeError):
            setattr(sim, name, value)
    assert sim.random is generator is sim.titration.ncmcMove.rng and sim.seed == 4
    sim.random.seed(9)                                     # which is how its sequence is started anew
    assert sim.random.random() == random.Random(9).random()


def test_what_a_seed_leads_to_does_not_change_from_one_version_to_the_next():
    # A seed written down with a result has to mean the same run later: the generator's numbers
    # and the dynamics' seed derived from it are pinned here, for a small seed and a very large one.
    from protonica.cphsimulation import _seedStreams
    for seed, first, second, dynamics in ((0, 0.34677533022523543, 89564001, -1746970544),
                                          (12345, 0.4975890142922851, 1669557520, -1457248424),
                                          (2**200, 0.2119904277509731, 1217564949, -1195789694)):
        generator, dynamicsSeed = _seedStreams(seed)
        assert (generator.random(), generator.randrange(1, 2**31), dynamicsSeed) == (first, second, dynamics)


def test_a_subclass_may_give_a_spelling_of_ph_a_meaning_of_its_own():
    class Lower(CpHSimulation):
        ph = property(lambda self: self.pH, lambda self, value: setattr(self, "pH", value))

    system, top, site = _as4_pieces()
    sim = Lower(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    sim.ph = 5.0
    assert sim.pH == 5.0 and sim.ph == 5.0
    with pytest.raises(AttributeError, match="assigned as simulation.pH"):
        sim.PH = 4.0


@pytest.mark.parametrize("name", ["ph", "PH", "Ph"])
def test_a_ph_assigned_under_a_misspelt_name_is_refused(name):
    # With a setter method a typo raised; with a property it would create an attribute nobody
    # reads, and the run would go on at the pH it had.
    sim = _live_as4_sim(pH=7.0)
    with pytest.raises(AttributeError, match="assigned as simulation.pH"):
        setattr(sim, name, 4.0)
    assert sim.pH == 7.0 and not hasattr(sim, name)
    sim.pH = 4.0
    assert sim.pH == 4.0


@pytest.mark.parametrize("name, value, advice", [
    ("referenceEnergies", ReferenceEnergies({"AS4": 0.0}), r"setReferenceEnergy\(\)"),
    ("moveSet", MoveSet(pairProbability=0.0), "made with"), ("prescreen", None, "as the simulation was made"),
    ("platform", None, "where it was made"), ("platformProperties", {}, "as it was made"),
    ("state", "run.xml", r"loadState\(\)")])
def test_what_is_given_to_the_constructor_alone_is_not_taken_by_assignment(name, value, advice):
    # The attribute would be made, nothing would read it, and the run would go on as before.
    sim = _live_as4_sim()
    with pytest.raises(AttributeError, match=f"^{name} is given to the constructor, {name}=, and assigning "
                                             f"simulation.{name} would change nothing\\. .*{advice}.*\\(A subclass that has "
                                             "an attribute of this name for itself declares it in its class\\.\\)$"):
        setattr(sim, name, value)
    assert not hasattr(sim, name)

    class Own(CpHSimulation):
        pass

    setattr(Own, name, None)                               # a subclass may have a use for the name
    system, top, site = _as4_pieces()
    own = Own(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
              moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    setattr(own, name, 3)
    assert getattr(own, name) == 3


@pytest.mark.parametrize("virtual, most", [(False, 1), (True, 50)])
def test_a_switch_is_asked_for_in_small_calls(monkeypatch, virtual, most):
    # Python answers Ctrl-C between two calls of OpenMM only, and a switch of 40 ps in one call is minutes on a CPU.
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


def test_a_simulation_that_nothing_refers_to_is_gone_at_once():
    # With its Context, and the memory of the GPU: a script that makes one simulation after another would
    # hold them all until Python looks for objects that refer to each other.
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
    # What is kept of it says so, where it would have asked None for its Context.
    with pytest.raises(ReferenceError, match="^The simulation that this TitrationManager belongs to is gone\\. Keep a "):
        titration.runNCMCStage()


@pytest.mark.parametrize("place, value, message", [
    (3, Platform.getPlatformByName("Reference"), "fourth argument of a CpHSimulation is the titration sites.*platform="),
    (1, "system.xml", r"system has to be an openmm\.System, not 'system\.xml'\. XmlSerializer\.deserialize"),
    (1, None, r"system has to be an openmm\.System, not None\.$"),
    ("platform", "CPU", r"platform has to be an openmm\.Platform, not 'CPU'\. Platform\.getPlatformByName\('CPU'\)"),
    ("platform", 3, r"platform has to be an openmm\.Platform, not 3\.$")])
def test_an_argument_of_another_kind_is_told_for_what_it_is(place, value, message):
    # What a script for OpenMM's Simulation may have there: the platform in the fourth place, a file's name.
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


def test_a_simulation_that_cannot_take_its_state_over_leaves_the_sites_free(tmp_path, monkeypatch):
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
    with pytest.raises(ValueError, match="is one of a simulation that was made before"):
        build()
    assert sim.titrationSites == [site]


def test_everything_after_the_titration_sites_is_passed_by_keyword():
    # Four things have a place: the topology, the System, the integrator and the sites. The rest
    # is named, so that a platform cannot be taken for a pH or a move set, and so that the order of
    # the keywords can still change before the release.
    import inspect
    parameters = list(inspect.signature(CpHSimulation.__init__).parameters.values())[1:]
    assert [p.name for p in parameters[:4]] == ["topology", "system", "integrator", "titrationSites"]
    assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in parameters[:4])
    assert parameters[4:] and all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters[4:])
    # In the order agreed for them: what a run is about first, the machine it runs on last.
    assert [p.name for p in parameters[4:]] == [
        "pH", "titrationInterval", "engine", "moveSet", "prescreen", "referenceEnergies", "seed", "platform",
        "platformProperties", "state"]
    # And each is described, in the order it is taken.
    import re
    section = inspect.getdoc(CpHSimulation.__init__).split("Parameters\n")[1].split("Raises\n")[0]
    assert re.findall(r"^(\w+) : ", section, flags=re.M) == [p.name for p in parameters]
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(TypeError, match="positional"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], Platform.getPlatformByName("Reference"))
    assert mm.XmlSerializer.serialize(system) == untouched


def test_cphsimulation_refuses_another_kind_of_integrator_before_touching_the_system():
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    # (Not LangevinIntegrator: from OpenMM 8.5 on it is a LangevinMiddleIntegrator.)
    for other in (mm.VerletIntegrator(1 * unit.femtosecond),
                  mm.BrownianIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond)):
        with pytest.raises(TypeError, match="LangevinMiddleIntegrator"):
            CpHSimulation(top, system, other, [site], platform=Platform.getPlatformByName("Reference"))
    assert mm.XmlSerializer.serialize(system) == untouched


# ---------------------------------------------------------------------------
# The sites have to be those of the topology
#
# A site holds the indices that its atoms had in the structure it was built for. Sites taken before
# the structure was last changed name other atoms than their own, and the simulation would switch
# the charges of those without a word. The states of a site name every atom of its residue, so a
# residue that holds more is not the site's either: the same residue at a chain end, say, whose
# further atom would keep the charge of another residue template.
# ---------------------------------------------------------------------------

def _built(system, top, sites):
    return CpHSimulation(top, system, createCpHMDIntegrator(), sites, platform=Platform.getPlatformByName("Reference"),
                         moveSet=MoveSet(pairProbability=0.0))


def _move_atoms(site, by):
    changeAtoms(site, lambda _state, _place, atom: dataclasses.replace(atom, index=atom.index + by))


def _with_another_atom(top, name):
    """``top`` with one more oxygen at the end of its first residue, the atoms before it where they were."""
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
    # an atom came in before the site's: every index is one too low for the topology
    (lambda top, site: _move_atoms(site, by=1),
     r"The titration site AS4 of the residue with index 0 does not fit the topology: its atom 'OD1' has the "
     r"index 1, and that residue of the topology \(AS4 1\) holds that atom at index 0\. "),
    # a residue came in before the site's: its index names another residue
    (lambda top, site: setattr(site, "residueIndex", 1),
     r"The titration site AS4 of the residue with index 1 does not fit the topology: its atom 'OD1' has the "
     r"index 0, and that residue of the topology \(HOH 2\) holds no atom of that name\. "),
    # the residue of the site is gone
    (lambda top, site: setattr(site, "residueIndex", 2),
     r"The titration site AS4 is of the residue with index 2, and the topology has 2 residues\. "),
    (lambda top, site: setattr(site, "residueIndex", -1),             # not the last residue
     r"is of the residue with index -1, and the topology has 2 residues"),
    (lambda top, site: setattr(site, "residueIndex", 0.0), r"is of the residue with index 0\.0"),
    (lambda top, site: setattr(site, "residueIndex", None), r"is of the residue with index None"),
    (lambda top, site: setattr(site, "residueIndex", True),           # not the residue with index 1
     r"is of the residue with index True, and the topology has 2 residues"),
    # one atom of one state is enough, and it need not be of the first state
    (lambda top, site: setIndex(site, 1, 1, 2),
     r"its atom 'HD11' has the index 2, and that residue of the topology \(AS4 1\) holds that atom at index 1"),
    (lambda top, site: setIndex(site, 1, 0, None),
     r"its atom 'OD1' has no index, and that residue of the topology \(AS4 1\) holds that atom at index 0"),
    # the atom at the index has another name in the topology
    (lambda top, site: setattr(list(top.atoms())[1], "name", "HD2"),
     r"its atom 'HD11' has the index 1, and that residue of the topology \(AS4 1\) holds no atom of that name"),
    # ... also where the site's atom has no index either: nothing is not the same as nothing
    (lambda top, site: [setattr(list(top.atoms())[1], "name", "HD2"), setIndex(site, 0, 1, None)],
     r"its atom 'HD11' has no index, and that residue of the topology \(AS4 1\) holds no atom of that name\. "),
    # an index is a whole number: 1.0 and True are equal to 1 and are not it
    (lambda top, site: setIndex(site, 1, 1, 1.0),
     r"its atom 'HD11' has the index 1\.0, and that residue of the topology \(AS4 1\) holds that atom at index 1"),
    (lambda top, site: setIndex(site, 0, 1, True),
     r"its atom 'HD11' has the index True, and that residue of the topology \(AS4 1\) holds that atom at index 1"),
    # the residue holds an atom that no state names: it is another residue than the site's, which
    # fits it atom for atom (the same residue at the end of its chain, with the second oxygen)
    (lambda top, site: _with_another_atom(top, "OXT"),
     r"The titration site AS4 of the residue with index 0 does not fit the topology: that residue of the "
     r"topology \(AS4 1\) holds the atoms \['OXT'\], which the states of the site do not name, and the states "
     r"of a site name every atom of its residue, also those that are the same in each\. "),
    # a name that the residue holds twice says nothing of which atom is the site's
    (lambda top, site: _with_another_atom(top, "OD1"),
     r"The titration site AS4 of the residue with index 0 does not fit the topology: that residue of the "
     r"topology \(AS4 1\) holds two atoms named 'OD1', and a site finds its atoms by their names\.$"),
    # a state that names an atom twice gives it two charges, of which the second would be written
    (lambda top, site: changeStates(site, atoms=lambda number: site.protonationStates[number].atoms
                                    + site.protonationStates[number].atoms[:number]),
     r"The titration site AS4 of the residue with index 0 names the atoms \['OD1'\] more than once in its "
     r"state 1\. A state gives each atom of its residue one charge; of two entries for one atom the second "
     r"would be written\.$"),
], ids=["atoms moved", "another residue", "no such residue", "a negative index", "no whole number", "no index",
        "a truth value", "a later state", "an atom without an index", "another name", "another name and no index",
        "an index that is no whole number", "an index that is a truth value", "an atom no state names",
        "a name twice", "an atom twice in a state"])
def test_sites_that_are_not_those_of_the_topology_are_refused_before_the_system_is_touched(change, message):
    def build(system, top, site):
        changed = change(top, site)
        return _built(system, changed if isinstance(changed, app.Topology) else top, [site])
    _refused(build, message + r"(.*\. )?A site holds the indices that its atoms had when it was built: take the sites "
                              r"after the last change to the structure \(modeller\.getTitrationSites\(\)\) and give the "
                              r"simulation the topology of the same moment \(modeller\.topology\)\.$"
             if message.endswith(r"\. ") else message)


def test_the_sites_are_compared_with_a_topology_only_and_a_whole_number_of_numpy_is_one():
    from protonica.cphsimulation import _checkSitesAgainstTopology
    system, top, site = _as4_pieces()
    _move_atoms(site, by=1)
    # without a topology there is nothing to compare the sites with
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    assert [a.index for a in sim.titration.titrationData.titrationSites[0].protonationStates[0].atoms] == [1, 2]
    # the sites that fit are taken, also when a number of theirs is numpy's
    system, top, site = _as4_pieces()
    site.residueIndex = np.int64(0)
    changeAtoms(site, lambda _state, _place, atom: dataclasses.replace(atom, index=np.int64(atom.index)))
    _checkSitesAgainstTopology(top, [site])
    _checkSitesAgainstTopology(top, [])
    # the second site is compared as the first is
    system, top, site = _as4_pieces()
    other = _as4_pieces()[2]
    other.residueIndex = 1
    with pytest.raises(ValueError, match=r"index 1 does not fit the topology"):
        _checkSitesAgainstTopology(top, [site, other])


def _seeded_as4_sim(seeds, platform="Reference", thermostat_seed=None, seed=None, **kwargs):
    """
    The AS4 pieces under a compound integrator whose integrators carry ``seeds`` ({index: seed}),
    with an Andersen thermostat in the System if ``thermostat_seed`` is given, built with the
    simulation's own ``seed``. The CPU platform runs on one thread, which is what makes its
    arithmetic repeat.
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
def test_cphsimulation_rebuild_carries_the_seed_onto_both_integrators(index):
    # A seed set on the integrator is a request for a reproducible run, and the rebuild used to
    # drop it. The two integrators cannot be seeded one by one (on the Reference platform the last
    # one initialized seeds the generator both draw from; the GPU platforms refuse two different
    # seeds), so the seed belongs on the structural integrator and on the propagator alike.
    sim = _seeded_as4_sim({index: 12345})
    assert [sim.compoundIntegrator.getIntegrator(i).getRandomNumberSeed()
            for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)] == [12345, 12345]


@pytest.mark.parametrize("platform", ["Reference", "CPU"])
@pytest.mark.parametrize("seeded", ["structural", "propagator", "thermostat"])
def test_a_run_is_reproducible_from_one_seed_wherever_it_is_set(platform, seeded):
    # The getters cannot tell a seed that is used from one that is only stored, so run it: the
    # same seed gives the same trajectory, bit for bit, and another seed another one, whether it
    # was set on the structural integrator, on the propagator or on an Andersen thermostat.
    # (Each simulation is built and run before the next is built: on the Reference platform a
    # Context seeds the one generator all Contexts share when it is created.)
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
    """Give a System a box and a periodic cutoff, which a barostat needs."""
    system.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
            force.setCutoffDistance(1.0 * unit.nanometer)
    return system


def _protocol(seed, platform="Reference", scramble=None, **kwargs):
    """Twelve sweeps with dynamics between them, from the simulation's ``seed`` alone: the states
    after each sweep, the final positions and the number of switches run. ``scramble`` seeds
    Python's module-level generator first, which must not matter."""
    if scramble is not None:
        random.seed(scramble)
    pH = kwargs.pop("pH", 7.0)
    sim = _seeded_as4_sim({}, platform, seed=seed, **kwargs)
    sim.pH = pH
    sim.setReferenceEnergy("AS4", 0.0)
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.4, 0, 0), mm.Vec3(0.8, 0, 0)] * unit.nanometer)
    # The starting velocities are the script's to draw; from the simulation's generator they repeat.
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
def test_a_whole_protocol_repeats_from_the_simulations_seed(platform, rejectionVelocities):
    # Dynamics, switches, Monte Carlo decisions and the velocities redrawn after a rejection,
    # together: seed= alone fixes a run of sweeps on a platform whose arithmetic repeats, whatever
    # Python's own generator holds.
    first = _protocol(12345, platform, scramble=1, engine=NCMCEngine(rejectionVelocities=rejectionVelocities))
    again = _protocol(12345, platform, scramble=2, engine=NCMCEngine(rejectionVelocities=rejectionVelocities))
    other = _protocol(54321, platform, engine=NCMCEngine(rejectionVelocities=rejectionVelocities))
    assert first == again
    assert first[2] > 0                                    # switches were run, not only dynamics
    assert first[1] != other[1]


def test_a_run_repeats_in_a_process_with_another_hash_seed(tmp_path):
    # In which order a set hands out its strings changes from one process to the next, with the hash seed, and nothing that
    # is computed may hang on it. Four processes prepare one structure, build its System and run it, from the same seeds:
    # they have to agree to the last bit, in the log of the states too. (With ff19SB, whose states differ in bonded terms.)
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


def test_the_seed_is_kept_and_a_fresh_one_is_drawn_when_none_is_given():
    assert _seeded_as4_sim({}, seed=42).seed == 42
    assert _seeded_as4_sim({}, seed=np.int64(42)).seed == 42          # any whole number
    assert _seeded_as4_sim({}, seed=0).seed == 0                       # zero is a seed like any other
    simulations = []
    for _ in range(2):
        random.seed(0)                                     # Python's own generator has no part in it
        simulations.append(_seeded_as4_sim({}))
    first, second = simulations
    assert first.seed != second.seed and 0 <= first.seed < 2**48
    assert first.random.random() != second.random.random()
    # The seed a simulation drew is all it takes to have its random numbers again.
    again = _seeded_as4_sim({}, seed=second.seed)
    assert again.random.getstate() != second.random.getstate()        # second has drawn one number
    again.random.random()
    assert again.random.getstate() == second.random.getstate()
    assert (again.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).getRandomNumberSeed()
            == second.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).getRandomNumberSeed() != 0)


@pytest.mark.parametrize("seed, error", [(-1, ValueError), (1.5, TypeError), ("7", TypeError),
                                         (True, TypeError), (7.0, TypeError)])
def test_a_seed_that_is_not_a_whole_number_is_refused_before_the_system_is_touched(seed, error):
    system, top, site = _as4_pieces()
    before = mm.XmlSerializer.serialize(system)
    with pytest.raises(error, match="seed has to be"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=Platform.getPlatformByName("Reference"),
                      moveSet=MoveSet(pairProbability=0.0), seed=seed)
    assert mm.XmlSerializer.serialize(system) == before


def test_the_simulations_seed_reaches_the_integrators_a_thermostat_and_a_barostat():
    # Nothing was seeded by the caller: one random number seed, derived from the simulation's, goes
    # on both integrators, on the Andersen thermostat (the GPU platforms refuse to differ) and on
    # the barostat (whose box moves would otherwise come from a fresh seed where nothing reseeds
    # the generator it draws from).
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
    assert len(set(first)) == 1 and -2**31 < first[0] < 0           # (negative: one that nobody set)
    assert first == again and first != other


def test_a_seed_the_caller_set_is_kept_beside_the_simulations():
    # The integrator's own seed decides the dynamics, and goes on a barostat that has none; a seed
    # set on the barostat stays. The simulation's seed is then that of the Monte Carlo side.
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


def test_the_velocities_redrawn_after_a_rejection_differ_from_one_redraw_to_the_next():
    # One seed for every redraw would hand out the same velocities after each rejection, and a
    # test that two seeded runs agree would still pass.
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
    # A pre-screen that stops some moves at its first stage, which is a draw of its own.
    {"prescreen": InherentPKaPrescreen(leniencyKT=0.5), "pH": 5.0}])
def test_pythons_own_generator_is_neither_read_nor_moved_by_a_run(settings):
    random.seed(99)
    expected = random.random()
    random.seed(99)
    states, _positions, switches = _protocol(12345, **settings)
    assert random.random() == expected
    assert switches > 0


def test_a_seed_goes_onto_an_andersen_thermostat_too():
    # The GPU platforms refuse to create a Context whose thermostat and integrators ask for
    # different seeds, and a thermostat left at 0 asks for another one than a seeded integrator.
    for seeds, thermostat_seed in (({MD_INTEGRATOR_INDEX: 12345}, 0), ({}, 12345),
                                   ({NCMC_INTEGRATOR_INDEX: 12345}, 12345)):
        sim = _seeded_as4_sim(seeds, thermostat_seed=thermostat_seed)
        thermostat = next(force for force in sim.system.getForces()
                          if isinstance(force, mm.AndersenThermostat))
        assert [thermostat.getRandomNumberSeed()] + [
            sim.compoundIntegrator.getIntegrator(i).getRandomNumberSeed()
            for i in (MD_INTEGRATOR_INDEX, NCMC_INTEGRATOR_INDEX)] == [12345] * 3
    # Without a seed set on any of them, the one derived from the simulation's goes on all three.
    sim = _seeded_as4_sim({}, thermostat_seed=0, seed=3)
    derived = sim.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).getRandomNumberSeed()
    assert derived != 0
    assert [force.getRandomNumberSeed() for force in sim.system.getForces()
            if isinstance(force, mm.AndersenThermostat)] == [derived]
    assert sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX).getRandomNumberSeed() == derived


def test_cphsimulation_puts_the_structural_force_groups_on_the_propagator():
    # The propagator's force groups are the forces a switch moves the atoms under and the ones whose
    # energy the on-device program counts as work, so they have to be the dynamics' own.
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
    """``build(system, top, site)`` must raise before it has touched the System ``prepare`` set up."""
    system, top, site = _as4_pieces()
    prepare(system)
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(ValueError, match=match):
        build(system, top, site)
    assert mm.XmlSerializer.serialize(system) == untouched


def test_cphsimulation_refuses_other_force_groups_on_the_propagator_before_touching_the_system():
    def build(system, top, site):
        integrator = createCpHMDIntegrator()
        integrator.getIntegrator(MD_INTEGRATOR_INDEX).setIntegrationForceGroups({0, 3})
        integrator.getIntegrator(NCMC_INTEGRATOR_INDEX).setIntegrationForceGroups({0, 2})
        CpHSimulation(top, system, integrator, [site], platform=Platform.getPlatformByName("Reference"))

    _refused(build, r"force groups \{0, 3\} and the switching propagator \{0, 2\}")


def test_cphsimulation_refuses_two_different_seeds_before_touching_the_system():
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


def test_a_caller_assembled_compound_keeps_its_seeds_and_force_groups(dummy_system,
                                                                      dummy_titration_sites):
    # The rules above are for the compound this package builds and rebuilds. One a caller assembled
    # is used as it is: its seeds are OpenMM's to interpret, and two different ones are a
    # configuration that runs, and repeats, on the Reference and CPU platforms.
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
    assert barostat.getRandomNumberSeed() == 0             # the simulation's seed is not put on it
    assert sim.seed == 7                                   # which still decides the Monte Carlo side
    assert compound.getIntegrator(MD_INTEGRATOR_INDEX).getIntegrationForceGroups() == 0b01
    assert compound.getIntegrator(NCMC_INTEGRATOR_INDEX).getIntegrationForceGroups() == 0b11


def test_the_rebuild_carries_every_setting_of_the_two_integrators():
    # The rebuild copies settings one by one, and it lost the seed and the force groups because
    # nobody had listed them. So list them, set every one, and read each back from the compound the
    # simulation runs: every setter OpenMM gives the two classes is either carried over by
    # rebuildWithNCMCSwitch or belongs to the program, which is written anew for the protocol. A
    # setter that a later OpenMM adds fails here until someone decides which it is.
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


def test_cphsimulation_rebuilds_a_propagator_built_for_another_protocol():
    # The propagation is written into the program, so an integrator built for another
    # stepsPerSegment cannot run this driver's switch. It is rebuilt for the driver rather than
    # rejected: the driver states the protocol, and the integrator argument no longer votes.
    system, top, site = _as4_pieces()
    sim = CpHSimulation(top, system,
                        createCpHMDIntegrator(titrationSites=[site], stepsPerSegment=4),
                        [site], platform=Platform.getPlatformByName("Reference"),
                        engine=NCMCEngine(propagationSteps=8), referenceEnergies=ReferenceEnergies())
    assert ncmcOnDeviceSwitch(
        sim.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)).stepsPerSegment == 8


def test_cphsimulation_rebuilds_a_propagator_built_from_other_sites():
    # The program gets one addComputeGlobal per switching global, so an integrator built before a
    # third protonation state was added cannot drive that state's global, and the switch would
    # silently never reach it. The rebuild takes the sites from the simulation, so it always can.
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
    assert len(sim._lambdas.names()) == 2               # the three-state site, not the two-state one


def test_cphsimulation_leaves_a_caller_assembled_compound_alone(dummy_system,
                                                                dummy_titration_sites):
    # Nothing can be read back off an arbitrary compound to reproduce it, so it is used as it is
    # and its switches are driven from Python. (No topology, since a propagator without the freeze
    # mask cannot carry one.)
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
    """A propagator with a variable for each atom that is not the mask of the atoms held fixed."""
    propagator = mm.CustomIntegrator(0.001)
    propagator.addPerDofVariable("x1", 0.0)
    propagator.addComputePerDof("x", "x+dt*v")
    return propagator


def _masked_leapfrog():
    """A propagator of the caller's own that can hold atoms fixed, and counts its steps."""
    propagator = mm.CustomIntegrator(0.001)
    propagator.addPerDofVariable("mobile", 1.0)
    propagator.addGlobalVariable("steps", 0.0)
    propagator.addComputeGlobal("steps", "steps + 1")
    propagator.addComputePerDof("v", "v + mobile*dt*f/m")
    propagator.addComputePerDof("x", "x + mobile*dt*v")
    return propagator


def test_a_callers_propagator_that_can_hold_atoms_fixed_is_used_as_it_is(tmp_path):
    # It has the variable that the package's own propagator has, as the refusal of one without it asks for. It
    # was taken for the package's by that, and velocity Verlet ran in its place.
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
    while sim.titration.numAttempts < 3:                     # (a sweep may leave the site as it is)
        sim.titrate()
    after = places()
    steps = propagator.getGlobalVariableByName("steps")
    assert steps == 4 * sim.titration.numAttempts            # two segments of two steps each
    assert (after[:2] == before[:2]).all() and (after[2] != before[2]).any()

    # A load gives it its own variables back, and leaves the atoms held fixed that this simulation holds.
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
def test_the_packages_propagator_is_told_by_its_program(settings, own):
    # With the sites it carries the switch, with a friction the thermostat, and otherwise nothing but its steps.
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
    (lambda: _compound_of(), "holds 0 integrators, and CpHSimulation takes one that holds two"),
    (lambda: _compound_of(_langevin()), "holds 1 integrator, and CpHSimulation"),
    (lambda: _compound_of(_langevin(), _langevin(), _langevin()), "holds 3 integrators, and CpHSimulation"),
    (lambda: _compound_of(_langevin(), mm.VerletIntegrator(0.001)), r"a VerletIntegrator\) cannot hold atoms fixed"),
    (lambda: _compound_of(_langevin(), _another_propagator()), r"a CustomIntegrator\) cannot hold atoms fixed")])
def test_a_compound_that_cannot_run_is_refused_before_the_system_is_touched(make, reason):
    system, topology, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)

    def simulation(integrator):
        return CpHSimulation(topology, system, integrator, [site], pH=7.0, engine=NCMCEngine(freeze="solute"),
                             platform=Platform.getPlatformByName("Reference"),
                             referenceEnergies=ReferenceEnergies({"AS4": 0.0}))

    with pytest.raises(ValueError, match=reason):
        simulation(make())
    assert mm.XmlSerializer.serialize(system) == untouched
    simulation(_langevin())                                  # so the call can be made again


def test_a_callers_propagator_runs_where_nothing_is_held_fixed():
    # freeze=None asks for no mask, with a topology too.
    sim = _on_a_stock_integrator(
        integrator=_compound_of(_langevin(), mm.VerletIntegrator(0.001)),
        engine=NCMCEngine(perturbationSteps=2, propagationSteps=2, freeze=None, rejectionVelocities="reinitialize"))
    for _ in range(8):                                       # (a sweep may leave the site as it is)
        sim.titrate()
    assert sim.frozenAtoms == set() and sim.titration.numAttempts > 0


def test_run_syncs_current_state_into_context(dummy_simulation):
    # run() asserts currentState into the Context before running, so dynamics use the real
    # charges even if a prior half-finished switch left a global off its committed value.
    sim = dummy_simulation
    sim.pH = 7.0
    nb, ctx = sim.nonbondedForce, sim.context
    # Desync: move site 0's state-1 global on without advancing bookkeeping (currentState stays 0).
    ctx.setParameter(sim._lambdas.globalName(0, 1), 1.0)
    assert _effective_charge(nb, ctx, 0) == pytest.approx(0.3)       # context effectively in state 1
    # The Context now sits on a state the simulation did not put there, which is also what a state
    # loaded straight into it looks like: the bookkeeping still wins, and says so.
    with pytest.warns(UserWarning, match="did not put there"):
        sim.run(0)                                                   # sync only: no step, no sweep
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.5)      # state 0 re-asserted into Context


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
    # The sync also covers a non-zero starting state: bookkeeping in state 1 with the Context
    # still in state 0 must be reconciled before dynamics.
    sim = dummy_simulation
    sim.pH = 7.0
    nb, ctx = sim.nonbondedForce, sim.context
    sim.titrationSites[0].currentState = 1                        # desync: bookkeeping only
    assert _effective_charge(nb, ctx, 0) == pytest.approx(-0.5)    # Context still in state 0
    sim.run(0)
    assert _effective_charge(nb, ctx, 0) == pytest.approx(0.3)     # state 1 pushed into Context


def test_run_fires_md_reporters_on_the_clean_clock():
    # A standard OpenMM reporter attached to self.reporters fires during the dynamics between
    # the sweeps, at the clean (NCMC-restored) step count -- proving the documented
    # integration and that NCMC does not perturb what reporters see.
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
    """An NCMCDriver that records the box volume before and after every switch it runs."""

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
    The live AS4 site above, made periodic and coupled to a MonteCarloBarostat.

    The solvent is a dilute Lennard-Jones gas of one-site HOH residues, far enough from its
    equilibrium density that the barostat readily expands the box during the MD portion of a run
    (which is what makes "the volume never moved during a switch" a meaningful statement).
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


def test_a_run_under_a_barostat_switches_at_fixed_volume():
    # End to end in NPT: the barostat samples the box during the structural MD, but every NCMC
    # switch runs at the volume it started from, and the barostat is handed back untouched.
    #
    # The proposals are seeded because a single two-state site can propose "stay" in every sweep
    # of a short run (a null proposal runs no switch), which would leave nothing to assert on.
    driver = _VolumeRecordingDriver(numSegments=4,
                                    propagationKernel=PropagationKernel(stepsPerSegment=10))
    sim, barostat = _npt_as4_sim(ncmcDriver=driver, seed=1234)
    volume_start = _volume(sim.context)

    sim.titrationInterval = 50
    sim.run(200)

    assert driver.volumes                                              # switches really ran
    for before, after in driver.volumes:
        assert after == pytest.approx(before, rel=1e-12)               # fixed volume per switch
    assert _volume(sim.context) != pytest.approx(volume_start, rel=1e-12)   # MD is barostatted
    assert barostat.getFrequency() == 25                               # left as the caller set it


def test_the_statistics_of_the_moves_are_those_of_the_run_so_far():
    sim = _live_as4_sim(pH=7.0, seed=1234)                # deterministic attempt count
    before = sim.getTitrationStatistics()
    assert before == TitrationStatistics() and math.isnan(before.acceptanceRate)
    sim.titrationInterval = 2
    sim.run(60)

    statistics = sim.getTitrationStatistics()
    assert statistics.numAttempts > 0                      # non-null moves did occur
    assert statistics.numAccepted <= statistics.numAttempts == statistics.numSwitches     # (no pre-screen)
    assert statistics == TitrationStatistics(sim.titration.numAttempts, sim.titration.numSwitches,
                                             sim.titration.numAccepted)
    assert before == TitrationStatistics()                 # what was returned does not follow the run
    with pytest.raises(dataclasses.FrozenInstanceError):
        statistics.numAttempts = 0                         # ... and nothing is reset by writing into it

    sim.resetTitrationStatistics()
    assert sim.getTitrationStatistics() == TitrationStatistics()
    assert statistics.numAttempts > 0


# ---------------------------------------------------------------------------
# The table of reference energies and the model pKa values of a simulation
# ---------------------------------------------------------------------------

def _acid_and_histidine(table=None, **settings):
    """A two-state acid (key AS4, proton HD11) and a three-state histidine (key HIP, protons HD1
    and HE2) on six particles, built by hand; ``table`` is its ``referenceEnergies=``."""
    from protonica.tests.test_restart import _built, _pieces, _sites
    system, topology = _pieces()
    if table is not None:
        settings["referenceEnergies"] = table
    return _built(topology, system, settings.pop("sites", None) or _sites(), **settings)


_TABLE = {"AS4": 1.5, "HIP": {"HD1": -2.0, "HE2": 3.0}}


def test_reference_energies_are_given_as_a_table_or_as_the_path_of_its_file(tmp_path):
    table = ReferenceEnergies(_TABLE, forcefield="mine", waterModel="tip3p")
    path = tmp_path / "mine.json"
    table.save(path)
    for given in (table, str(path), path):
        sim = _acid_and_histidine(given)
        assert sim.getReferenceEnergies() == table
        assert isinstance(sim.titration.referenceEnergies, ReferenceEnergies)
        assert sim.getReferenceEnergy("AS4") == 1.5
        assert sim.getReferenceEnergy("HIP", proton="HE2") == 3.0
    # a bundled table goes by its name, as ReferenceEnergies.load takes it
    bundled = "amber10_tip3p/charge_accumulation.json"
    with pytest.warns(UserWarning, match="whose energies hold for a lattice sum"):
        sim = _acid_and_histidine(bundled)
    assert sim.getReferenceEnergies() == ReferenceEnergies.load(bundled)


@pytest.mark.parametrize("given, match", [
    ({"metadata": {"units": "kJ/mol"}, "residues": {"AS4": {"default": 0.0}}},
     r"not a mapping: ReferenceEnergies\.fromDict\(\) makes a table of a mapping"),
    ({"AS4": 0.0}, r"ReferenceEnergies\(\{\.\.\.\}\) one of energies by residue"),
    (1.5, "must be a ReferenceEnergies, the path of a file or None, got float"),
    ([("AS4", 0.0)], "must be a ReferenceEnergies, the path of a file or None, got list"),
])
def test_reference_energies_in_another_form_are_refused_before_the_system_is_touched(given, match):
    from protonica.tests.test_restart import _pieces, _sites
    system, topology = _pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(TypeError, match=match):
        CpHSimulation(topology, system, createCpHMDIntegrator(), _sites(),
                      platform=Platform.getPlatformByName("Reference"), referenceEnergies=given)
    assert mm.XmlSerializer.serialize(system) == untouched


def test_a_path_that_names_no_table_is_refused_before_the_system_is_touched(tmp_path):
    from protonica.tests.test_restart import _pieces, _sites
    system, topology = _pieces()
    untouched = mm.XmlSerializer.serialize(system)
    for given, match in ((tmp_path / "none.json", "none.json"),
                         ("no_such_folder/none.json", "No reference-energy file 'no_such_folder/none.json'")):
        with pytest.raises(FileNotFoundError, match=match):
            CpHSimulation(topology, system, createCpHMDIntegrator(), _sites(),
                          platform=Platform.getPlatformByName("Reference"), referenceEnergies=given)
        assert mm.XmlSerializer.serialize(system) == untouched


def test_a_file_in_another_unit_is_refused_before_the_system_is_touched(tmp_path):
    # The acceptance adds the energies in kJ/mol; a file that declares another unit is not a table.
    import json
    from protonica.tests.test_restart import _pieces, _sites
    path = tmp_path / "kcal.json"
    path.write_text(json.dumps({"metadata": {"units": "kcal/mol"}, "residues": {"AS4": {"default": 0.4}}}))
    system, topology = _pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(ValueError, match="declared in 'kcal/mol'; the acceptance expects 'kJ/mol'"):
        CpHSimulation(topology, system, createCpHMDIntegrator(), _sites(),
                      platform=Platform.getPlatformByName("Reference"), referenceEnergies=path)
    assert mm.XmlSerializer.serialize(system) == untouched


# ---------------------------------------------------------------------------
# The table a simulation finds for itself, and what it tells of one it is given
# ---------------------------------------------------------------------------

_BUNDLED = "amber10_tip3p/charge_accumulation.json"


def _in_water(res="CYS", **water):
    """A model compound of the shipped force field beside one water molecule (TIP3P unless
    ``water`` says otherwise): the topology, the System and the sites of a simulation."""
    from protonica.tests.test_hybrid import _vacuum_compound
    from protonica.tests._one_water import addOneWater, underALatticeSum
    system, topology, positions, sites = _vacuum_compound(res)
    addOneWater(topology, underALatticeSum(system), positions, **water)
    return topology, system, sites


def _made(topology, system, sites, kelvin=298.15, **settings):
    return CpHSimulation(topology, system, createCpHMDIntegrator(langevinTemperature=kelvin * unit.kelvin), sites,
                         platform=Platform.getPlatformByName("Reference"), **settings)


def test_a_simulation_finds_the_table_of_its_force_field_its_water_and_its_engine(recwarn):
    from protonica.hybrid import HybridGBEngine
    sim = _made(*_in_water())
    found = sim.getReferenceEnergies()
    assert found == ReferenceEnergies.load(_BUNDLED)
    assert (found.forcefield, found.waterModel, found.model) == ("amber10", "tip3p", "charge_accumulation")
    assert NCMCEngine().referenceModel == "charge_accumulation" == sim.engine.referenceModel
    # the engine names the model of its table: the hybrid engine's is another
    engine = HybridGBEngine()
    hybrid = _made(*_in_water(), engine=engine).getReferenceEnergies()
    assert engine.referenceModel == "hybrid_obc1"
    assert hybrid == ReferenceEnergies.load("amber10_tip3p/hybrid_obc1.json") and hybrid != found
    # the water goes by what it is, not by what its residue is called
    assert _made(*_in_water(name="WAT")).getReferenceEnergies() == found
    assert not [w for w in recwarn.list if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("kelvin, told", [
    (298.15, False), (300.0, False), (296.2, False), (296.1, True), (300.2, True), (310.0, True)])
def test_a_table_that_is_found_is_used_at_another_temperature_and_the_simulation_says_so(kelvin, told, recwarn):
    # The bundled tables were calibrated at 298.15 K, and there is none for another temperature.
    # Nothing is said before the simulation titrates: a script may heat it first.
    sim = _made(*_in_water(), kelvin=50.0, pH=7.0)
    assert sim.getReferenceEnergies() == ReferenceEnergies.load(_BUNDLED)
    assert sim.temperature == 50
    # (SciPy warns too, of an older NumPy, when it is imported.)
    def ours():
        return [w for w in recwarn.list if issubclass(w.category, UserWarning) and "SciPy" not in str(w.message)]

    assert not ours()
    sim.compoundIntegrator.getIntegrator(MD_INTEGRATOR_INDEX).setTemperature(kelvin * unit.kelvin)
    warnings.simplefilter("always")
    for _ in range(2):                                       # said once, though it titrates again
        sim.run(0)
    warned = ours()
    if not told:
        assert not warned
        return
    assert len(warned) == 1 and warned[0].filename == __file__
    assert str(warned[0].message) == (
        f"The reference energies of this simulation were calibrated at 298.15 K, and this simulation is at "
        f"{kelvin:g} K. They depend on the temperature, and are used as they are. Those for another temperature "
        f"come of protonica.calibration.calibrateReferenceEnergies(temperature=) and are passed as "
        f"referenceEnergies=.")


def test_the_temperature_of_a_table_that_is_passed_is_compared_and_none_where_there_is_none(recwarn):
    _made(*_in_water(), kelvin=350.0, pH=7.0, referenceEnergies=ReferenceEnergies({"CYS": 4.0})).run(0)
    table = ReferenceEnergies({"CYS": 4.0}, temperature=300.0 * unit.kelvin)
    _made(*_in_water(), kelvin=302.0, pH=7.0, referenceEnergies=table).run(0)
    sim = _made(*_in_water(), kelvin=350.0, pH=7.0, referenceEnergies=table)
    assert not [w for w in recwarn.list if issubclass(w.category, UserWarning)]
    with pytest.warns(UserWarning, match="were calibrated at 300 K, and this simulation is at 350 K"):
        sim.run(0)


@pytest.mark.parametrize("method, refused", [
    ("NoCutoff", "NoCutoff, the default of createSystem(): build it with"), ("CutoffPeriodic", "CutoffPeriodic: build"),
    ("CutoffNonPeriodic", "CutoffNonPeriodic: build it with"), ("Ewald", None), ("PME", None), ("LJPME", None)])
def test_the_bundled_table_of_the_ncmc_engine_is_for_a_lattice_sum(method, refused, recwarn):
    # Its energies were calibrated with the uniform background that neutralizes a charged box.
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
        assert f"energies of this simulation, {_BUNDLED}, were calibrated with a lattice sum" in str(raised.value)
        assert mm.XmlSerializer.serialize(system) == untouched
    # The hybrid engine decides its moves without the box, and a table that does not say what it is for is
    # not asked.
    _made(*pieces(), engine=HybridGBEngine())
    _made(*pieces(), referenceEnergies=ReferenceEnergies({"CYS": 4.0}))
    assert not [w for w in recwarn.list if issubclass(w.category, UserWarning)]
    _made(*pieces(), referenceEnergies=ReferenceEnergies.load(_BUNDLED))
    told = [str(w.message) for w in recwarn.list if issubclass(w.category, UserWarning)]
    assert told == ([] if refused is None else [
        "The table passed as referenceEnergies= says of itself what this simulation does not bear out: it is of the "
        "model 'charge_accumulation', whose energies hold for a lattice sum (nonbondedMethod=PME), and the nonbonded "
        f"method of this System is {method}. It is used as it is."])


def test_the_engine_cannot_be_given_another_model():
    with pytest.raises(AttributeError, match="cannot be changed once it is built"):
        NCMCEngine().referenceModel = "charge_neutralization_K+"
    with pytest.raises(TypeError):
        NCMCEngine(referenceModel="charge_neutralization_K+")


def _by_hand():
    from protonica.tests.test_restart import _pieces, _sites
    system, topology = _pieces()
    return topology, system, _sites()


def _with_sources(*sources):
    """The compound in water with its states' sources replaced, in turn, by ``sources``."""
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
          r"ff19sb_opc/charge_accumulation\.json, each for the force field, the water and the engine's model that its "
          r"name holds\. Any other table is passed as referenceEnergies=, a ReferenceEnergies or the path of its file\.$")


@pytest.mark.parametrize("pieces, match", [
    (_by_hand, r"the force field of its titration sites is not one that a table is bundled for \(states made by "
               r"hand, which record no file they were read from \(those of AS4, HIP\)\)" + _WHERE),
    (lambda: _with_sources("/somewhere/mine.xml"),
     r"is bundled for \(states read from /somewhere/mine\.xml, which is not a bundled constant-pH force "
     r"field\)" + _WHERE),
    (lambda: _with_sources("<open file mine.xml>"),
     r"is bundled for \(states read from <open file mine\.xml>, which is not a bundled constant-pH force "
     r"field\)" + _WHERE),
    (lambda: _with_sources("amber10-constph.xml", "ff19SB-constph.xml"),
     r"is bundled for \(states read from 2 files \(amber10-constph\.xml, ff19SB-constph\.xml\)\)" + _WHERE),
    (lambda: _with_sources("amber10-constph.xml", None),
     r"is bundled for \(states made by hand, which record no file they were read from \(those of CYS\)\)"
     + _WHERE),
    (lambda: _with_sources("amber10-constph.xml (Lennard-Jones parameters of SH from another file)"),
     r"is bundled for \(states read from amber10-constph\.xml \(Lennard-Jones parameters of SH from another "
     r"file\), which are not the states of that file alone\)" + _WHERE),
    (_without_topology, r"this simulation: it has no topology, so its water model is not known" + _WHERE),
    (_without_water, r"this simulation: its water model is not known \(no water \(no residue of a water's name "
                     r"in the topology\)\)" + _WHERE),
    (lambda: _in_water(hydrogenCharge=0.5),
     r"its water model is not known \(a water of 3 particles with hydrogen charges of 0\.5 and 0\.5 e and an "
     r"oxygen of sigma = 0\.3150752 nm and epsilon = 0\.635968 kJ/mol in the NonbondedForce, which is none of "
     r"tip3p, tip3pfb, spce, opc3, tip4pew, tip4pfb, opc, tip5p\)" + _WHERE),
    (lambda: _in_water(model="spce"),
     r"this simulation: none is bundled for the force field amber10, the water spce and the model "
     r"charge_accumulation of its engine \(it would be amber10_spce/charge_accumulation\.json\)" + _WHERE),
    (_under_another_key,
     r"^The bundled table amber10_tip3p/charge_accumulation\.json holds no reference energy for NOVEL:HG, which "
     r"titrate in this simulation \(the table holds AS4, CYS, GL4, HIP, LYS, TYR\)\. Leave their residues out "
     r"of the titration, or pass a table that holds them as referenceEnergies=\.$"),
], ids=["by hand", "another file", "an open file", "two files", "one state by hand", "another file's LJ",
        "no topology", "no water", "another water", "no table for the three", "a proton without a value"])
def test_a_simulation_whose_table_is_not_found_is_not_made_and_its_system_not_touched(pieces, match):
    # There is no table to fall back on: the shipped one is the table of amber10 in TIP3P under
    # the NCMC engine, and of nothing else.
    topology, system, sites = pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(ValueError, match=match) as raised:
        _made(topology, system, sites)
    assert mm.XmlSerializer.serialize(system) == untouched
    if "holds no reference energy" not in str(raised.value):
        assert str(raised.value).startswith("No table of reference energies was found for this simulation: ")
    # the same simulation with a table of its own is made, and is told nothing
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _made(topology, system, sites, referenceEnergies=ReferenceEnergies())


def test_a_simulation_without_sites_has_an_empty_table():
    topology, system, _sites = _by_hand()
    with pytest.warns(UserWarning, match="no titration site"):
        sim = _made(topology, system, [])
    assert sim.getReferenceEnergies() == ReferenceEnergies()


@pytest.mark.parametrize("labels, told", [
    ({}, None),                                                       # a table that names nothing
    ({"forcefield": "amber10", "waterModel": "tip3p", "model": "charge_accumulation"}, None),
    ({"forcefield": "ff19sb"},
     "it is for the force field 'ff19sb', and the titration sites are those of 'amber10'"),
    ({"waterModel": "opc"}, "it is for the water model 'opc', and the water of this system is 'tip3p'"),
    ({"model": "hybrid_obc1"},
     "it is of the model 'hybrid_obc1', and the engine's is 'charge_accumulation' (NCMCEngine.referenceModel)"),
    ({"temperature": 350.0}, None),                                   # (compared when the simulation titrates)
    ({"forcefield": "ff19sb", "waterModel": "opc", "model": "charge_neutralization_K+", "temperature": 277.0},
     "it is for the force field 'ff19sb', and the titration sites are those of 'amber10'; it is for the water "
     "model 'opc', and the water of this system is 'tip3p'; it is of the model 'charge_neutralization_K+', and "
     "the engine's is 'charge_accumulation' (NCMCEngine.referenceModel)"),
], ids=["no label", "the run's labels", "force field", "water", "model", "temperature", "all"])
def test_a_table_that_is_passed_is_used_and_told_where_the_run_differs(labels, told, recwarn):
    table = ReferenceEnergies({"CYS": 4.0}, **labels)
    sim = _made(*_in_water(), referenceEnergies=table)
    assert sim.getReferenceEnergies() == table              # as it is, whatever it says of itself
    warned = [w for w in recwarn.list if issubclass(w.category, UserWarning)]
    if told is None:
        assert not warned
    else:
        assert len(warned) == 1 and warned[0].filename == __file__          # the line that made the simulation
        assert str(warned[0].message) == (
            f"The table passed as referenceEnergies= says of itself what this simulation does not bear out: "
            f"{told}. It is used as it is.")


def test_a_question_the_data_cannot_answer_is_not_asked_of_a_table(recwarn):
    # Sites made by hand have no force field to compare with, a system without water no water
    # model; the model is the engine's, which is always known.
    table = ReferenceEnergies({"AS4": 1.0, "HIP": 2.0}, forcefield="ff19sb", waterModel="opc")
    _made(*_by_hand(), referenceEnergies=table)
    _made(*_without_water(), referenceEnergies=ReferenceEnergies(waterModel="opc"))
    _made(*_without_topology(), referenceEnergies=ReferenceEnergies(waterModel="opc"))
    assert not [w for w in recwarn.list if issubclass(w.category, UserWarning)]
    with pytest.warns(UserWarning, match="it is of the model 'mine', and the engine's is 'charge_accumulation'"):
        _made(*_by_hand(), referenceEnergies=ReferenceEnergies(model="mine"))
    # the bundled table by its name, for the shipped force field's states without water
    _made(*_without_water(), referenceEnergies=_BUNDLED)
    with pytest.warns(UserWarning, match="it is for the force field 'amber10', and the titration sites are "
                                         "those of 'ff19sb'"):
        _made(*_with_sources("ff19SB-constph.xml"), referenceEnergies=_BUNDLED)


def test_the_simulation_keeps_a_copy_of_its_table_and_hands_out_copies():
    table = ReferenceEnergies(_TABLE)
    sim = _acid_and_histidine(table)
    table.setReferenceEnergy("AS4", 9.9)                     # the caller's table, afterwards
    assert sim.getReferenceEnergy("AS4") == 1.5
    handed = sim.getReferenceEnergies()
    assert handed == ReferenceEnergies(_TABLE) and handed is not sim.getReferenceEnergies()
    handed.setReferenceEnergy("AS4", -7.0)                   # the copy handed out
    assert sim.getReferenceEnergy("AS4") == 1.5
    assert sim.getReferenceEnergies() == ReferenceEnergies(_TABLE)


def _bias(sim, site, old, new, pH=7.0):
    """The bias of one site's change of state as the manager's own table and pKa values give it."""
    from protonica.moves import Proposal
    from protonica.titration import protonationBias
    manager = sim.titration
    return protonationBias(Proposal(sites=[site], oldStates=[old], newStates=[new]),
                           manager.titrationData.titrationSites, manager.pKaMap,
                           manager.referenceEnergies._residueTable(), pH,
                           sim._RT()).value_in_unit(unit.kilojoule_per_mole)


def test_set_reference_energy_changes_the_value_the_acceptance_reads():
    sim = _acid_and_histidine(ReferenceEnergies(_TABLE))
    before = _bias(sim, 0, 0, 1)                             # the acid takes its proton: nu = +1
    sim.setReferenceEnergy("AS4", 11.5)
    assert sim.getReferenceEnergy("AS4") == 11.5
    assert _bias(sim, 0, 0, 1) == pytest.approx(before + 10.0)
    sim.setReferenceEnergy("AS4", 1.0 * unit.kilocalorie_per_mole)   # a quantity, in its own unit
    assert sim.getReferenceEnergy("AS4") == pytest.approx(4.184)
    sim.setReferenceEnergy("HIP", -5.0, proton="HD1")        # one proton of two
    assert sim.getReferenceEnergies() == ReferenceEnergies(
        {"AS4": 4.184, "HIP": {"HD1": -5.0, "HE2": 3.0}})
    # the default by its name, as a file spells it, and a proton's own value beside the default
    sim.setReferenceEnergy("AS4", 2.0, proton="default")
    sim.setReferenceEnergy("AS4", 6.0, proton="HD11")
    assert sim.getReferenceEnergy("AS4") == 2.0 and sim.getReferenceEnergy("AS4", proton="HD11") == 6.0
    assert _bias(sim, 0, 0, 1) == pytest.approx(before + 6.0 - 1.5)   # the proton's own is read


@pytest.mark.parametrize("arguments, error, match", [
    (("ASP", 1.0), ValueError, "No titration site of this simulation goes by 'ASP'; its sites go by AS4, HIP"),
    (("AS4", 1.0, "HD2"), ValueError, "'HD2' is no titratable proton of AS4; its titratable protons are HD11"),
    (("AS4", 1.0, "OD1"), ValueError, "'OD1' is no titratable proton of AS4"),
    (("HIP", 1.0), ValueError, r"Every titratable proton of HIP \(HD1, HE2\) has a reference energy of its own"),
    (("HIP", 1.0, "default"), ValueError, "has a reference energy of its own"),
    (("AS4", float("nan")), ValueError, "must be finite"),
    (("AS4", "1.0"), TypeError, "energy"),
    (("AS4", 300 * unit.kelvin), TypeError, "energy"),
])
def test_set_reference_energy_refuses_what_no_move_would_read(arguments, error, match):
    sim = _acid_and_histidine(ReferenceEnergies(_TABLE))
    residue, energy, *proton = arguments
    with pytest.raises(error, match=match):
        sim.setReferenceEnergy(residue, energy, *proton)
    assert sim.getReferenceEnergies() == ReferenceEnergies(_TABLE)      # and nothing was changed


def test_a_default_is_set_while_a_proton_of_the_residue_is_still_without_a_value():
    # A calibration starts from a blank table: histidine's default is refused only once each of
    # its protons has a value of its own.
    sim = _acid_and_histidine(ReferenceEnergies({"AS4": 0.0, "HIP": {"HD1": 1.0}}))
    sim.setReferenceEnergy("HIP", 4.0)
    assert sim.getReferenceEnergy("HIP", proton="HE2") == 4.0 and sim.getReferenceEnergy("HIP", proton="HD1") == 1.0
    blank = _acid_and_histidine(ReferenceEnergies())
    blank.setReferenceEnergy("HIP", 2.5)
    assert blank.getReferenceEnergies() == ReferenceEnergies({"HIP": 2.5})


def test_sites_that_go_by_one_key_may_titrate_different_protons():
    # A value serves every site of its key, so the proton of any of them can be named.
    from protonica.tests.test_restart import _sites
    sites = _sites()
    for site in sites:
        site.family = "MINE"
    sim = _acid_and_histidine(ReferenceEnergies(), sites=sites)
    for proton, energy in (("HD11", 1.0), ("HD1", 2.0), ("HE2", 3.0)):
        sim.setReferenceEnergy("MINE", energy, proton=proton)
    assert sim.getReferenceEnergies() == ReferenceEnergies({"MINE": {"HD11": 1.0, "HD1": 2.0, "HE2": 3.0}})
    with pytest.raises(ValueError, match=r"Every titratable proton of MINE \(HD1, HD11, HE2\) has a reference energy"):
        sim.setReferenceEnergy("MINE", 4.0)


def test_the_model_pka_values_are_read_as_the_acceptance_reads_them():
    sim = _acid_and_histidine(ReferenceEnergies(_TABLE))
    values = sim.getReferencePKas()
    assert values["AS4"] == {"default": 4.0} and values["HIP"] == {"HD1": 6.5, "HE2": 7.1}
    assert set(values) >= {"AS4", "GL4", "HIP", "LYS", "TYR", "CYS", "NTERM", "CTERM"}
    assert sim.getReferencePKa("AS4") == 4.0
    assert sim.getReferencePKa("AS4", proton="HD11") == 4.0          # a proton without one: the default
    assert sim.getReferencePKa("HIP", proton="HE2") == 7.1
    with pytest.raises(KeyError, match="no pKa for residue 'ASP'"):
        sim.getReferencePKa("ASP")
    with pytest.raises(KeyError, match="no default pKa, only one for each of HD1, HE2: name the proton"):
        sim.getReferencePKa("HIP")
    with pytest.raises(KeyError, match="no pKa for proton 'HZ1' and no default"):
        sim.getReferencePKa("HIP", proton="HZ1")
    values["AS4"]["default"] = 12.0                                  # a copy: the simulation's stay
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


def test_what_is_set_decides_the_moves_from_then_on():
    # Not the values that the simulation was made with. Each of the two is set so far to one side
    # that a move to the other form is never accepted and one to this form always is.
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
    for energy, held in ((900.0, 0), (-900.0, 1), (900.0, 0)):       # + nu dG_ref: a high value costs the proton
        sim.setReferenceEnergy("AS4", energy)
        assert protons() == held, energy


def _macrostates(sim, site):
    return [state.macrostate for state in sim.titrationSites[site].protonationStates]


def test_changing_a_pka_leaves_the_grouping_and_says_nothing(recwarn):
    # The histidine exchange of the guide (Amber has the two values the other way round), and the
    # two made equal: the three forms stay three.
    sim = _acid_and_histidine(ReferenceEnergies(_TABLE))
    grouping = [("HD1", "HE2"), ("HD1",), ("HE2",)]
    assert _macrostates(sim, 1) == grouping
    sim.setReferencePKa("HIP", 7.1, proton="HD1")
    sim.setReferencePKa("HIP", 6.5, proton="HE2")
    assert sim.getReferencePKas()["HIP"] == {"HD1": 7.1, "HE2": 6.5} and _macrostates(sim, 1) == grouping
    sim.setReferencePKa("HIP", 6.5, proton="HD1")
    assert _macrostates(sim, 1) == grouping
    assert not recwarn.list


def test_a_first_pka_makes_a_channel_and_the_states_are_grouped_again():
    from protonica.tests.test_restart import _sites
    sites = _sites()
    sites[1].family = "TWO"                                  # a residue of one's own: no pKa for it
    sim = _acid_and_histidine(ReferenceEnergies({"AS4": 0.0}), sites=sites)
    assert "TWO" not in sim.getReferencePKas() and _macrostates(sim, 1) == [None, None, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # a residue's first pKa is silent
        sim.setReferencePKa("TWO", 6.0)
    # one channel for both protons: the two singly protonated states are one form
    assert _macrostates(sim, 1) == [("default", "default"), ("default",), ("default",)]
    with pytest.warns(UserWarning, match="proton HD1 of TWO had the pKa of the residue's default "
                                         "and has one of its own now") as caught:
        sim.setReferencePKa("TWO", 6.5, proton="HD1")
    assert caught[0].filename == __file__                    # the warning is the caller's line
    assert _macrostates(sim, 1) == [("HD1", "default"), ("HD1",), ("default",)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # a value changed: nothing to say
        sim.setReferencePKa("TWO", 6.7, proton="HD1")
        assert _macrostates(sim, 1) == [("HD1", "default"), ("HD1",), ("default",)]
        sim.setReferencePKa("TWO", 7.1, proton="HE2")        # nor of an entry that parts no form in two
    assert _macrostates(sim, 1) == [("HD1", "HE2"), ("HD1",), ("HE2",)]
    assert sim.getReferencePKas()["TWO"] == {"default": 6.0, "HD1": 6.7, "HE2": 7.1}
    assert _macrostates(sim, 0) == [(), ("default",)]         # the other site's is as it was


def _held_at_the_pKa(sim, site=0):
    """How often a residue whose forms all have one energy at pH = pKa holds its proton: the share of
    its forms that do, each being weighed by itself."""
    from protonica.moves import _macrostate_groups
    states = sim.titrationSites[site].protonationStates
    forms = [states[group[0]].protonCount for group in _macrostate_groups(sim.titrationSites[site]).values()]
    return sum(forms) / len(forms)


def test_the_places_of_one_proton_are_one_form_until_one_of_them_is_given_a_pka_of_its_own():
    # A carboxylic acid of a force field of one's own, whose pKa is not in the package. The error of
    # its first move says how it is given one, and followed for each of the four placements that
    # advice used to make four forms of the acid, which held the proton 4/5 of the time at pH = pKa.
    topology, system, sites = _in_water("AS4")
    sites[0].family = "MINE"
    sim = _made(topology, system, sites, referenceEnergies=ReferenceEnergies({"MINE": 0.0}))
    protonated = next(k for k, state in enumerate(sites[0].protonationStates) if state.protonCount == 1)
    deprotonated = next(k for k, state in enumerate(sites[0].protonationStates) if state.protonCount == 0)
    with pytest.raises(ValueError, match=r"^No pKa defined for MINE:HD\d\d\. simulation\.setReferencePKa\('MINE', "
                                         r"pKa\) gives the residue one, for every titratable proton without a pKa "
                                         r"of its own\. \(With proton='HD\d\d' it is this proton's alone, and the "
                                         r"states that carry it are a form of their own: right for .* histidine's "
                                         r"two do, and wrong for the places of one proton, as on a carboxylic "
                                         r"acid\.\)$"):
        _bias(sim, 0, deprotonated, protonated)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim.setReferencePKa("MINE", 4.0)
    _bias(sim, 0, deprotonated, protonated)
    assert _held_at_the_pKa(sim) == 1 / 2
    with pytest.warns(UserWarning, match=r"a form of their own from here on, .* So the titration curve of MINE "
                                         r"changes even where the value is that of the default .* holds its proton "
                                         r"2/3 of the time at pH = pKa, not 1/2\)\."):
        sim.setReferencePKa("MINE", 4.0, proton="HD21")      # the same value
    assert _held_at_the_pKa(sim) == 2 / 3


def test_a_pka_of_its_own_for_the_one_proton_of_a_residue_is_silent():
    # It has two forms before and after, so nothing changes but the value.
    sim = _made(*_in_water("CYS"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim.setReferencePKa("CYS", 8.0, proton="HG")
    assert sim.getReferencePKa("CYS", proton="HG") == 8.0 and _held_at_the_pKa(sim) == 1 / 2


def test_a_first_pka_of_a_proton_without_a_default_is_silent():
    from protonica.tests.test_restart import _sites
    sites = _sites()
    sites[0].family = "MINE"
    sim = _acid_and_histidine(ReferenceEnergies({"HIP": {"HD1": 0.0, "HE2": 0.0}}), sites=sites)
    assert _macrostates(sim, 0) == [None, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # no default that it could leave
        sim.setReferencePKa("MINE", 4.2, proton="HD11")
    assert sim.getReferencePKas()["MINE"] == {"HD11": 4.2}
    assert _macrostates(sim, 0) == [(), ("HD11",)]
    # ... also where it makes two forms of one: a residue with two protons gets the pKa of one, and then that of the other, by its name or as the default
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
    (("ASP", 4.0), ValueError, "No titration site of this simulation goes by 'ASP'"),
    (("AS4", 4.0, "HD2"), ValueError, "'HD2' is no titratable proton of AS4"),
    (("HIP", 6.8), ValueError, r"Every titratable proton of HIP \(HD1, HE2\) has a pKa of its own"),
    (("AS4", float("inf")), ValueError, "The pKa has to be a finite number"),
    (("AS4", "4.0"), TypeError, "The pKa has to be a number, not '4.0'"),
    (("AS4", True), TypeError, "The pKa has to be a number, not True"),
    (("AS4", None), TypeError, "The pKa has to be a number, not None"),
])
def test_set_reference_pka_refuses_what_no_move_would_read(arguments, error, match):
    sim = _acid_and_histidine(ReferenceEnergies(_TABLE))
    before = sim.getReferencePKas()
    residue, pKa, *proton = arguments
    with pytest.raises(error, match=match):
        sim.setReferencePKa(residue, pKa, *proton)
    assert sim.getReferencePKas() == before
    assert _macrostates(sim, 1) == [("HD1", "HE2"), ("HD1",), ("HE2",)]


def test_a_missing_value_names_the_call_that_gives_it():
    from protonica.tests.test_restart import _sites
    sites = _sites()
    sites[0].family = "MINE"
    sim = _acid_and_histidine(ReferenceEnergies({"HIP": {"HD1": 0.0, "HE2": 0.0}}), sites=sites)
    with pytest.raises(ValueError, match=r"No pKa defined for MINE:HD11\. simulation\.setReferencePKa\('MINE', "
                                         r"pKa\) gives the residue one"):
        _bias(sim, 0, 0, 1)
    sim.setReferencePKa("MINE", 4.2)
    with pytest.raises(ValueError, match=r"^No reference energy defined for MINE:HD11\. A table that holds one is "
                                         r"passed as referenceEnergies=, or the value is set with "
                                         r"simulation\.setReferenceEnergy\('MINE', energy\), for every titratable "
                                         r"proton without one of its own, or with proton='HD11' for this one\.$"):
        _bias(sim, 0, 0, 1)
    sim.setReferenceEnergy("MINE", 3.0)
    rt = sim._RT().value_in_unit(unit.kilojoule_per_mole)
    assert _bias(sim, 0, 0, 1) == pytest.approx(math.log(10) * rt * (7.0 - 4.2) + 3.0)

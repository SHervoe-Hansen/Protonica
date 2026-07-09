"""
Unit tests for OpenCpH.titration.TitrationManager (the MC driver / integration layer).

Focus: the null-move guard and the sweep structure. SingleSiteMove can return a null
"stay" (Proposal.is_null) when it lands on the current microstate; ``_run_proposal``
must treat that as a no-op stay rather than feeding it to NCMC + the acceptance test,
which would raise (no charge-toggling proton to identify). ``run_ncmc_stage`` sweeps
every site once and returns the full state vector. The full accept/reject cycle over
live NCMC is covered as the NCMC layer is validated (Week 29).
"""
import pytest
import openmm as mm
from openmm import Platform
from openmm import unit as u

from OpenCpH.cphsimulation import CpHSimulation
from OpenCpH.integrator import createCpHMDIntegrator
from OpenCpH.titration_data import ProtonationState, TitrationSite, Atom, NonBondedParams
from OpenCpH.moves import Proposal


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
        residue_index=0,
        residue_name="ASP",
        protonation_states=[
            ProtonationState(
                atoms=[Atom("N", 0, NonBondedParams(-0.5, 1.0, 0.0)),
                       Atom("CA", 1, NonBondedParams(0.5, 1.0, 0.0))],
                proton_count=0,
            ),
            ProtonationState(
                atoms=[Atom("N", 0, NonBondedParams(0.3, 1.0, 0.0)),
                       Atom("CA", 1, NonBondedParams(-0.3, 1.0, 0.0))],
                proton_count=1,
            ),
        ],
        current_state=0,
    )
    integrator = createCpHMDIntegrator()
    platform = Platform.getPlatformByName("Reference")
    sim = CpHSimulation(None, system, integrator, [site], platform)
    # run_ncmc_stage reads positions from the context (for geometry-based pairing), so the
    # context needs coordinates even though this fixture's default sweep ignores them.
    sim.context.setPositions([mm.Vec3(0.0, 0.0, 0.0), mm.Vec3(0.1, 0.0, 0.0),
                              mm.Vec3(0.2, 0.0, 0.0), mm.Vec3(0.3, 0.0, 0.0)] * u.nanometer)
    return sim


def test_run_proposal_treats_null_as_stay(dummy_simulation):
    sim = dummy_simulation
    tm = sim.titration

    # A null "stay" proposal (new == old). Without the guard this reaches _acceptMove,
    # which raises ValueError (no charge-toggling proton to identify).
    before = sim.protonation.getStateVector()
    assert tm._run_proposal(Proposal(sites=[0], old_states=[0], new_states=[0])) is False
    assert sim.protonation.getStateVector() == before


def test_run_ncmc_stage_sweeps_every_site_and_returns_vector(dummy_simulation, monkeypatch):
    sim = dummy_simulation
    tm = sim.titration

    # Stub the per-proposal runner so the sweep structure is tested without live NCMC.
    ran = []
    monkeypatch.setattr(tm, "_run_proposal", lambda proposal: ran.append(proposal.sites[0]))

    vector = tm.run_ncmc_stage()

    assert sorted(ran) == [0]                       # the one site swept exactly once
    assert vector == sim.protonation.getStateVector()

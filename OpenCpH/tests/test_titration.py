"""
Unit tests for OpenCpH.titration.TitrationManager (the MC driver / integration layer).

Currently focused on the null-move guard: SingleSiteMove can return a null "stay"
proposal (new == old) when it lands on the current microstate. ``attemptMove`` must
treat that as a no-op step rather than feeding it to NCMC + the acceptance test,
which would raise (there is no charge-toggling proton to identify). The full
accept/reject cycle is covered as the NCMC layer is validated (Week 29).
"""
import pytest
import openmm as mm
from openmm import Platform

from OpenCpH.cphsimulation import CpHSimulation
from OpenCpH.integrator import createCpHMDIntegrator
from OpenCpH.titration_data import ProtonationState, TitrationSite, Atom, NonBondedParams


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
    return CpHSimulation(None, system, integrator, [site], platform)


class _StubMove:
    """A move-kernel stand-in that returns a fixed proposal."""

    def __init__(self, proposal):
        self._proposal = proposal

    def propose(self, titration_data, simulation):
        return self._proposal


def test_attemptMove_treats_null_proposal_as_stay(dummy_simulation):
    sim = dummy_simulation
    tm = sim.titration

    # A null "stay" proposal (new == old). Without the guard this reaches
    # _acceptMove, which raises ValueError (no charge-toggling proton to identify).
    tm.move = _StubMove({
        "sites": [0], "old_states": [0], "new_states": [0],
        "log_q_fwd": 0.0, "log_q_rev": 0.0,
    })

    before = sim.protonation.getStateVector()
    assert tm.attemptMove() is False          # counted as a step, state unchanged
    assert sim.protonation.getStateVector() == before

"""
The verbs of a constant-pH simulation: ``step()`` is dynamics, ``titrate()`` is one sweep, and
``run()`` alternates them, a sweep whenever the step count reaches a multiple of
``titrationInterval``.
"""
import numpy as np
import pytest
import openmm as mm
from openmm import Platform, unit

from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.moves import MoveSet
from protonica.ncmc import NCMCEngine
from protonica.tests.test_cphsimulation import _LINE, _as4_pieces

REFERENCE = Platform.getPlatformByName("Reference")


def _simulation(titrationInterval=5, pH=7.0, seed=21, **settings):
    """The three-particle AS4 simulation (the site's two atoms and a water) with a short switch,
    single-site moves and a seed, positioned and given velocities."""
    system, top, site = _as4_pieces()
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0), pH=pH, seed=seed,
                        engine=NCMCEngine(perturbationSteps=2, propagationSteps=2),
                        titrationInterval=titrationInterval, **settings)
    sim.titration.grefMap["residues"]["AS4"] = {"default": 0.0}
    sim.context.setPositions(_LINE)
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, sim.random.randrange(1, 2**31))
    return sim


def _sweepSteps(sim):
    """Record, from now on, the step count at which every sweep of ``sim`` is made."""
    steps, sweep = [], sim.titration.runNCMCStage

    def recording(*args, **kwargs):
        steps.append(sim.currentStep)
        return sweep(*args, **kwargs)

    sim.titration.runNCMCStage = recording
    return steps


def _positions(sim):
    return sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer).tobytes()


# ---------------------------------------------------------------------------
# run()
# ---------------------------------------------------------------------------

def test_run_makes_a_sweep_at_every_multiple_of_the_interval_and_none_at_the_start():
    sim = _simulation(titrationInterval=5)
    sweeps = _sweepSteps(sim)
    sim.run(15)
    assert sweeps == [5, 10, 15] and sim.currentStep == 15
    # A second call goes on in the same cadence, without a second sweep at step 15.
    sim.run(10)
    assert sweeps == [5, 10, 15, 20, 25] and sim.currentStep == 25


def test_the_cadence_is_the_step_counts_and_not_the_calls():
    sim = _simulation(titrationInterval=5)
    sweeps = _sweepSteps(sim)
    sim.run(12)                                   # stops between two multiples
    assert sweeps == [5, 10] and sim.currentStep == 12
    sim.run(4)                                    # reaches 15 on the way to 16
    assert sweeps == [5, 10, 15] and sim.currentStep == 16
    sim.step(3)                                   # dynamics alone: no sweep, whatever step it reaches
    assert sweeps == [5, 10, 15] and sim.currentStep == 19
    sim.run(1)                                    # ends on a multiple: the sweep of step 20
    assert sweeps == [5, 10, 15, 20]
    sim.run(0)
    assert sweeps == [5, 10, 15, 20] and sim.currentStep == 20
    # Another interval, from where the count stands.
    sim.titrationInterval = 3
    sim.run(5)
    assert sweeps == [5, 10, 15, 20, 21, 24] and sim.currentStep == 25


def test_run_is_the_dynamics_and_the_sweeps_of_the_loop_it_replaces():
    # runCpHMD(a, b) is run(a * b) at an interval of b: the same dynamics, the same sweeps, in the
    # same order. One simulation is built and run before the next is built (on the Reference
    # platform every Context seeds, when it is created, the one generator all of them draw from).
    old = _simulation(titrationInterval=5)
    states_old = []
    for _ in range(6):
        old.runCpHMD(1, 5)
        states_old.append(old.protonation.getStateVector()[0])
    result_old = (_positions(old), old.currentStep, old.titration.numAttempts, old.titration.numSwitches)

    new = _simulation(titrationInterval=5)
    states_new = []
    for _ in range(6):
        new.run(5)
        states_new.append(new.protonation.getStateVector()[0])
    assert states_new == states_old
    assert (_positions(new), new.currentStep, new.titration.numAttempts, new.titration.numSwitches) == result_old
    assert result_old[3] > 0                               # switches were run

    # ... and in one call as in six.
    once = _simulation(titrationInterval=5)
    once.run(30)
    assert (_positions(once), once.currentStep, once.titration.numAttempts, once.titration.numSwitches) == result_old


def test_reporters_write_before_the_sweep_of_their_step():
    class Recorder:
        """Notes, at every step it is due at, the step and the states it finds."""

        def __init__(self, interval):
            self.interval, self.seen = interval, []

        def describeNextReport(self, simulation):
            return (self.interval - simulation.currentStep % self.interval, False, False, False, False, None)

        def report(self, simulation, state):
            self.seen.append((simulation.currentStep, simulation.protonation.getStateVector()[0]))

    sim = _simulation(titrationInterval=5)
    recorder = Recorder(5)
    sim.reporters.append(recorder)
    after = []
    for _ in range(12):
        sim.run(5)
        after.append(sim.protonation.getStateVector()[0])
    # The record of a step holds the states the dynamics up to that step ran in: those the sweep of
    # the step before left, and for the first one the states the run started from.
    assert [step for step, _ in recorder.seen] == list(range(5, 65, 5))
    assert [state for _, state in recorder.seen] == [0] + after[:-1]
    assert len(set(after)) == 2                            # the site did change state on the way


@pytest.mark.parametrize("steps, error", [(-1, ValueError), (2.5, TypeError), ("10", TypeError),
                                          (True, TypeError), (None, TypeError)])
def test_run_refuses_what_is_not_a_number_of_steps(steps, error):
    sim = _simulation()
    with pytest.raises(error, match="steps"):
        sim.run(steps)
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0
    sim.run(np.int64(5))                                   # any whole number is taken
    assert sim.currentStep == 5


# ---------------------------------------------------------------------------
# titrate()
# ---------------------------------------------------------------------------

def test_titrate_is_one_sweep_and_leaves_the_clock_where_it_was():
    sim = _simulation()
    sim.step(7)
    sweeps = _sweepSteps(sim)
    time = sim.context.getState().getTime()
    assert sim.titrate() is None
    assert sweeps == [7] and sim.currentStep == 7 and sim.context.getState().getTime() == time
    # Sweeps with no dynamics between them: a single two-state site attempts at most once in each.
    for _ in range(40):
        sim.titrate()
    assert len(sweeps) == 41 and sim.currentStep == 7
    assert 0 < sim.titration.numAttempts <= 41 and sim.titration.numSwitches == sim.titration.numAttempts


def test_step_alone_never_titrates():
    sim = _simulation(titrationInterval=5)
    sweeps = _sweepSteps(sim)
    sim.step(20)
    assert sweeps == [] and sim.titration.numAttempts == 0 and sim.currentStep == 20


@pytest.mark.parametrize("verb", ["titrate", "run"])
def test_the_verbs_that_titrate_need_the_ph(verb):
    sim = _simulation(pH=None)
    with pytest.raises(AttributeError, match="pH has not been set"):
        sim.titrate() if verb == "titrate" else sim.run(10)
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0     # nothing ran
    sim.pH = 7.0
    sim.titrate() if verb == "titrate" else sim.run(10)


# ---------------------------------------------------------------------------
# titrationInterval
# ---------------------------------------------------------------------------

def test_the_interval_is_five_hundred_steps_unless_given():
    system, top, site = _as4_pieces()
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0))
    assert sim.titrationInterval == 500
    assert _simulation(titrationInterval=np.int64(250)).titrationInterval == 250


@pytest.mark.parametrize("interval, error", [(0, ValueError), (-5, ValueError), (2.5, TypeError),
                                             (500.0, TypeError), ("500", TypeError), (True, TypeError),
                                             (None, TypeError)])
def test_an_interval_that_is_no_number_of_steps_is_refused_before_the_system_is_touched(interval, error):
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    with pytest.raises(error, match="titrationInterval has to be"):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=REFERENCE,
                      moveSet=MoveSet(pairProbability=0.0), titrationInterval=interval)
    assert mm.XmlSerializer.serialize(system) == untouched
    # Assigned, it is checked the same way, and what stood stays.
    sim = _simulation(titrationInterval=5)
    with pytest.raises(error, match="titrationInterval has to be"):
        sim.titrationInterval = interval
    assert sim.titrationInterval == 5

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


def test_run_is_the_loop_of_step_and_titrate_written_out():
    # run(a * b) at an interval of b is step(b) and titrate(), a times: the same dynamics, the same
    # sweeps, in the same order. One simulation is built and run before the next is built (on the
    # Reference platform every Context seeds, when it is created, the one generator all of them
    # draw from).
    loop = _simulation(titrationInterval=5)
    states_loop = []
    for _ in range(6):
        loop.step(5)
        loop.titrate()
        states_loop.append(loop.protonation.getStateVector()[0])
    result_loop = (_positions(loop), loop.currentStep, loop.titration.numAttempts, loop.titration.numSwitches)

    new = _simulation(titrationInterval=5)
    states_new = []
    for _ in range(6):
        new.run(5)
        states_new.append(new.protonation.getStateVector()[0])
    assert states_new == states_loop
    assert (_positions(new), new.currentStep, new.titration.numAttempts, new.titration.numSwitches) == result_loop
    assert result_loop[3] > 0                              # switches were run

    # ... and in one call as in six.
    once = _simulation(titrationInterval=5)
    once.run(30)
    assert (_positions(once), once.currentStep, once.titration.numAttempts, once.titration.numSwitches) == result_loop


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
    assert len(sweeps) == 41 and sim.currentStep == 7 and sim.context.getState().getTime() == time
    assert 0 < sim.titration.numAttempts <= 41 and sim.titration.numSwitches == sim.titration.numAttempts


def test_step_alone_never_titrates():
    sim = _simulation(titrationInterval=5)
    sweeps = _sweepSteps(sim)
    sim.step(20)
    assert sweeps == [] and sim.titration.numAttempts == 0 and sim.currentStep == 20


@pytest.mark.parametrize("verb", ["titrate", "run", "runForClockTime"])
def test_the_verbs_that_titrate_need_the_ph(verb, monkeypatch):
    _tickingClock(monkeypatch)
    call = {"titrate": lambda sim: sim.titrate(), "run": lambda sim: sim.run(10),
            "runForClockTime": lambda sim: sim.runForClockTime(1.5 * unit.second)}[verb]
    sim = _simulation(pH=None)
    with pytest.raises(AttributeError, match="pH has not been set"):
        call(sim)
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0     # nothing ran
    sim.pH = 7.0
    sweeps = _sweepSteps(sim)
    call(sim)
    assert sweeps == {"titrate": [0], "run": [5, 10], "runForClockTime": [5, 10]}[verb]


# ---------------------------------------------------------------------------
# runForClockTime()
# ---------------------------------------------------------------------------

def _tickingClock(monkeypatch, tick=1.0):
    """Replace the clock runForClockTime reads by one that is a ``tick`` of seconds later at every
    reading (0, 1, 2, ...): a run of so many seconds is then a run of so many readings."""
    from protonica import cphsimulation
    readings = []

    def clock():
        readings.append(tick * len(readings))
        return readings[-1]

    monkeypatch.setattr(cphsimulation, "_monotonic", clock)
    return readings


def test_run_for_clock_time_runs_whole_blocks_each_with_its_sweep_until_the_time_is_up(monkeypatch):
    readings = _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    sweeps = _sweepSteps(sim)
    # The clock is read once before the first block and once after every sweep: with a second
    # between two readings, 3.5 seconds are over at the fourth reading after the start.
    sim.runForClockTime(3.5 * unit.second)
    assert sweeps == [5, 10, 15, 20] and sim.currentStep == 20
    assert readings == [0.0, 1.0, 2.0, 3.0, 4.0]
    # A bare number is in hours, as in OpenMM; the cadence goes on from where the count stands.
    sim.runForClockTime(1.5 / 3600)
    assert sweeps == [5, 10, 15, 20, 25, 30] and sim.currentStep == 30
    # From a step between two multiples it goes to the next one first, and it ends on one.
    sim.step(2)
    sim.runForClockTime(0.5 * unit.second)
    assert sweeps[-1] == 35 and sim.currentStep == 35
    # No time to run for: nothing runs.
    sim.runForClockTime(0)
    sim.runForClockTime(0 * unit.minute)
    assert sweeps[-1] == 35 and sim.currentStep == 35


def test_run_for_clock_time_is_run_stopped_by_the_clock(monkeypatch):
    # The same dynamics and the same sweeps as run() over the steps it came to. One simulation is
    # built and run before the next is built (see above).
    _tickingClock(monkeypatch)
    timed = _simulation(titrationInterval=5)
    timed.runForClockTime(5.5 * unit.second)
    result = (_positions(timed), timed.currentStep, timed.protonation.getStateVector(),
              timed.titration.numAttempts, timed.titration.numSwitches)
    assert timed.currentStep == 30 and timed.titration.numSwitches > 0
    counted = _simulation(titrationInterval=5)
    counted.run(30)
    assert (_positions(counted), counted.currentStep, counted.protonation.getStateVector(),
            counted.titration.numAttempts, counted.titration.numSwitches) == result


def test_run_for_clock_time_leaves_files_to_continue_from(monkeypatch, tmp_path):
    _tickingClock(monkeypatch)
    checkpoint, state = tmp_path / "run.chk", tmp_path / "run.xml"
    sim = _simulation(titrationInterval=5)
    written = []
    save = sim.saveCheckpoint
    sim.saveCheckpoint = lambda file: (written.append(sim.currentStep), save(file))[1]
    # Without an interval the files are written once, when the run ends: after its last sweep.
    sim.runForClockTime(2.5 * unit.second, str(checkpoint), str(state))
    assert written == [15] and checkpoint.exists() and state.exists()
    final = (sim.currentStep, sim.protonation.getStateVector(), _positions(sim))

    # A new simulation takes up the checkpoint: the step count, the states and the positions.
    other = _simulation(titrationInterval=5, seed=22)
    other.loadCheckpoint(str(checkpoint))
    assert (other.currentStep, other.protonation.getStateVector(), _positions(other)) == final
    sweeps = _sweepSteps(other)
    other.run(10)
    assert sweeps == [20, 25]                              # the cadence of the run it continues
    # ... and so does one that loads the state file (which holds no step count).
    third = _simulation(titrationInterval=5, seed=23)
    third.loadState(str(state))
    assert (third.protonation.getStateVector(), _positions(third)) == final[1:]

    # With an interval they are also written on the way, after a sweep, whenever that much time
    # has passed since the last writing, and once more at the end if a block ran since.
    del written[:]
    sim.runForClockTime(6.5 * unit.second, checkpointFile=str(checkpoint), checkpointInterval=2 * unit.second)
    assert written == [25, 35, 45, 50] and sim.currentStep == 50
    # The run that ends as an interval is up writes its files once, not twice.
    del written[:]
    sim.runForClockTime(4 * unit.second, checkpointFile=str(checkpoint), checkpointInterval=2 * unit.second)
    assert written == [60, 70] and sim.currentStep == 70
    # No file named, none written; no time, none written either.
    del written[:]
    sim.runForClockTime(1.5 * unit.second, checkpointInterval=1 * unit.second)
    sim.runForClockTime(0, checkpointFile=str(checkpoint))
    assert written == [] and sim.currentStep == 80


@pytest.mark.parametrize("arguments, error", [
    ({"time": -1.0}, ValueError), ({"time": float("nan")}, ValueError), ({"time": "1"}, TypeError),
    ({"time": 5 * unit.nanometer}, TypeError), ({"time": None}, TypeError), ({"time": True}, TypeError),
    ({"time": 1.0, "checkpointInterval": 0}, ValueError),
    ({"time": 1.0, "checkpointInterval": -2 * unit.minute}, ValueError),
    ({"time": 1.0, "checkpointInterval": "0.5"}, TypeError),
    ({"time": 1.0, "checkpointInterval": 3 * unit.kelvin}, TypeError)])
def test_run_for_clock_time_refuses_what_is_not_a_time(monkeypatch, arguments, error):
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    with pytest.raises(error, match="checkpointInterval" if "checkpointInterval" in arguments else "time"):
        sim.runForClockTime(**arguments)
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0


def test_run_for_clock_time_reads_the_clock_of_the_machine():
    # Unpatched: a run of a twentieth of a second ends, on a multiple of the interval, after its sweep.
    import time
    sim = _simulation(titrationInterval=5)
    sweeps = _sweepSteps(sim)
    started = time.monotonic()
    sim.runForClockTime(0.05 * unit.second)
    assert time.monotonic() - started >= 0.05
    assert sim.currentStep > 0 and sim.currentStep % 5 == 0 and sweeps[-1] == sim.currentStep
    assert sweeps == list(range(5, sim.currentStep + 1, 5))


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
